"""영상 업로드 → YOLO 추론 → 후처리 → 대시보드 갱신 로컬 서버.

사용법
  python scripts/dashboard_server.py                      # 기본 가중치, GPU 0 이 있으면 GPU
  python scripts/dashboard_server.py --device cpu --port 8000 --weights models/marine_waste_full_final.pt
"""

import argparse
import json
import shutil
import tempfile
import threading
import traceback
import uuid
import warnings
from datetime import date, time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

warnings.filterwarnings('ignore', message="'cgi' is deprecated", category=DeprecationWarning)
try:
    import cgi  # Python 3.13+ 에서는 표준 라이브러리에서 제거됨 → legacy-cgi 패키지가 같은 모듈을 제공
except ModuleNotFoundError as exc:
    raise SystemExit('Python 3.13 이상에서는 `pip install legacy-cgi` 가 필요합니다 (requirements.txt 참고).') from exc

from build_dashboard import KO, build, reset_dashboard
from predict_to_schema import DEFAULT_WEIGHTS, load_model, model_version_of, predict_images, resolve_device

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / 'dashboard'
TMP = ROOT / 'tmp'
UPLOAD_PREDICTIONS = DASH / 'predictions' / 'uploads'
PREVIEWS = DASH / 'previews'
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
ALLOWED_EXTENSIONS = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_FRAMES = 300
MAX_FILES = 20
MAX_PREVIEWS = 20
PROCESS_LOCK = threading.Lock()  # ponytail: 단일 GPU/CPU 직렬 처리, 동시 업로드가 필요하면 작업 큐로 교체.
# 실행 인자로 덮어쓴다 (__main__). 모델은 predict_to_schema.load_model 이 가중치별로 한 번만 읽는다.
SETTINGS = argparse.Namespace(weights=DEFAULT_WEIGHTS, imgsz=960, device='cpu',
                              model_version=model_version_of(DEFAULT_WEIGHTS))


def metadata_from_form(form):
    capture_date = (form.getfirst('capture_date') or date.today().isoformat()).strip()
    capture_time = (form.getfirst('capture_time') or '').strip()
    try:
        date.fromisoformat(capture_date)
        if capture_time:
            time.fromisoformat(capture_time)
    except ValueError as exc:
        raise ValueError('촬영일시 형식이 올바르지 않습니다.') from exc

    def optional_number(name, label):
        value = (form.getfirst(name) or '').strip()
        if not value:
            return None
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f'{label} 값이 숫자가 아닙니다.') from exc

    altitude = optional_number('altitude', '촬영 고도')
    lat, lon = optional_number('lat', '위도'), optional_number('lon', '경도')
    if (lat is None) != (lon is None):
        raise ValueError('위도와 경도는 함께 입력하거나 둘 다 비워야 합니다.')
    if lat is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError('위도는 -90~90, 경도는 -180~180 범위여야 합니다.')
    if altitude is not None and not 0 <= altitude <= 1000:
        raise ValueError('촬영 고도는 0~1000m 범위여야 합니다.')

    metadata = {
        'capture_date': capture_date,
        'capture_time': capture_time or None,
        'device': (form.getfirst('device') or '사용자 업로드').strip(),
        'camera': (form.getfirst('camera') or '').strip() or None,
        'altitude': altitude,   # 미입력은 None (0m 로 집계하지 않음)
        'lat': lat,
        'lon': lon,
        'site_name': (form.getfirst('site_name') or '').strip() or None,
    }
    if not metadata['device']:
        raise ValueError('촬영 장비를 입력하세요.')
    if any(len(str(value)) > 100 for value in (metadata['device'], metadata['camera'], metadata['site_name']) if value):
        raise ValueError('현장명·촬영 장비·카메라는 100자 이하로 입력하세요.')
    return metadata


def extract_frames(video_path, frame_dir, interval_seconds):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError('영상을 열 수 없습니다. 지원되는 코덱인지 확인하세요.')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    step = max(1, round(fps * interval_seconds))
    images = []
    frame_index = 0
    try:
        while len(images) < MAX_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % step == 0:
                target = frame_dir / f'frame_{frame_index:08d}.jpg'
                if not cv2.imwrite(str(target), frame):
                    raise ValueError('영상 프레임을 저장하지 못했습니다.')
                images.append(target)
            frame_index += 1
    finally:
        cap.release()
    if not images:
        raise ValueError('영상에서 프레임을 추출하지 못했습니다.')
    return images, fps, frame_index


def preview_detections(doc):
    rows = []
    for detection in doc['detections']:
        (x1, y1), (x2, y2) = detection['points']
        rows.append({
            'label': KO.get(detection['label'], detection['label']),
            'confidence': detection['confidence'],
            'x': round(min(x1, x2) / doc['imageWidth'] * 100, 3),
            'y': round(min(y1, y2) / doc['imageHeight'] * 100, 3),
            'w': round(abs(x2 - x1) / doc['imageWidth'] * 100, 3),
            'h': round(abs(y2 - y1) / doc['imageHeight'] * 100, 3),
        })
    return rows


def make_previews(images, docs, original_name, batch_token, file_index, limit):
    # ponytail: 생성 미리보기는 유지한다. 장기·다중 사용자 운영 시 배치 만료 정리를 추가.
    target_dir = PREVIEWS / batch_token
    target_dir.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(docs)), key=lambda i: (not docs[i]['detections'], i))[:min(3, limit)]
    previews = []
    for frame_index in order:
        frame = cv2.imread(str(images[frame_index]))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        scale = min(1, 960 / width)
        if scale < 1:
            frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        name = f'{file_index:02d}_{frame_index:04d}.jpg'
        if not cv2.imwrite(str(target_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 84]):
            continue
        doc = docs[frame_index]
        previews.append({
            'file': original_name,
            'frame': frame_index + 1,
            'src': f'/previews/{batch_token}/{name}',
            'width': frame.shape[1],
            'height': frame.shape[0],
            'detections': preview_detections(doc),
        })
    return previews


def analyze_media(media_path, original_name, confidence, interval, dataset, metadata,
                  batch_token, index, work, preview_limit):
    suffix = media_path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        if cv2.imread(str(media_path)) is None:
            raise ValueError(f'이미지를 열 수 없습니다: {original_name}')
        images, fps, decoded, kind = [media_path], None, 1, 'image'
    else:
        frame_dir = Path(work) / f'frames_{index:02d}'
        frame_dir.mkdir()
        images, fps, decoded = extract_frames(media_path, frame_dir, interval)
        kind = 'video'
    part_file = Path(work) / f'part_{index:02d}.json'
    predict_images(
        SETTINGS.weights, images, part_file, confidence, SETTINGS.imgsz, SETTINGS.model_version,
        site_id=f'upload-{batch_token}', dataset=dataset,
        capture_date=metadata['capture_date'], capture_time=metadata['capture_time'],
        device=metadata['device'], camera=metadata['camera'], altitude=metadata['altitude'],
        lat=metadata['lat'], lon=metadata['lon'], site_name=metadata['site_name'],
        gtype=f'{kind}-{dataset}', infer_device=SETTINGS.device,
    )
    docs = json.loads(part_file.read_text(encoding='utf-8'))
    for doc, image in zip(docs, images):   # 임시 파일명(input_00.jpg·frame_*.jpg) 대신 원본 파일명
        frame = int(image.stem.removeprefix('frame_')) if kind == 'video' else None
        doc['imagePath'] = original_name if frame is None else f'{original_name}#frame={frame}'
    previews = make_previews(images, docs, original_name, batch_token, index, preview_limit)
    return docs, {
        'file': original_name,
        'kind': kind,
        'frames': len(images),
        'decoded_frames': decoded,
        'fps': round(fps, 2) if fps else None,
        'detections': sum(len(doc['detections']) for doc in docs),
        'previews': previews,
    }


def process_batch(media_files, confidence, interval, dataset, metadata):
    batch_token = uuid.uuid4().hex[:12]
    all_docs, details = [], []
    previews_per_file = max(1, min(3, MAX_PREVIEWS // len(media_files)))
    with tempfile.TemporaryDirectory(dir=TMP, prefix='marine-batch-') as work:
        for index, (media_path, original_name) in enumerate(media_files):
            preview_count = sum(len(detail['previews']) for detail in details)
            docs, detail = analyze_media(
                media_path, original_name, confidence, interval, dataset, metadata,
                batch_token, index, work, min(previews_per_file, MAX_PREVIEWS - preview_count),
            )
            all_docs.extend(docs)
            details.append(detail)

    prediction_file = UPLOAD_PREDICTIONS / f'{batch_token}_predictions.json'
    prediction_file.parent.mkdir(parents=True, exist_ok=True)
    prediction_file.write_text(json.dumps(all_docs, ensure_ascii=False, indent=1), encoding='utf-8')
    detections = sum(detail['detections'] for detail in details)
    if detections:
        build('predictions', prediction_file, confidence, upload=True)
    else:
        reset_dashboard(len(all_docs), True, f'{SETTINGS.model_version} 모델 출력 · 탐지 0건', confidence)
    return {
        'files': len(details),
        'file_names': [detail['file'] for detail in details],
        'frames': len(all_docs),
        'detections': detections,
        'details': details,
        'metadata': metadata,
        'prediction_file': prediction_file.relative_to(ROOT).as_posix(),
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DASH), **kwargs)

    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/api/health':
            self.send_json(200, {'ok': True, 'max_files': MAX_FILES, 'max_bytes': MAX_UPLOAD_BYTES,
                                 'model': SETTINGS.model_version, 'device': SETTINGS.device})
            return
        if path == '/':
            self.send_response(302)
            self.send_header('Location', '/upload.html')
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != '/api/analyze':
            self.send_json(404, {'error': '지원하지 않는 경로입니다.'})
            return
        length = self.headers.get('Content-Length', '')
        length = int(length) if length.isdigit() else 0
        if length > MAX_UPLOAD_BYTES:
            self.send_json(413, {'error': '파일은 500MB 이하만 업로드할 수 있습니다.'})
            return
        try:
            content_type = self.headers.get('Content-Type', '')
            if not length or not content_type.startswith('multipart/form-data'):
                raise ValueError('업로드할 파일이 없습니다. multipart/form-data 의 media 필드로 이미지나 영상을 보내세요.')
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={'REQUEST_METHOD': 'POST', 'CONTENT_TYPE': content_type},
            )
            if 'media' not in form:
                raise ValueError('업로드할 파일이 없습니다. media 필드로 이미지나 영상을 보내세요.')
            uploads = form['media']
            uploads = uploads if isinstance(uploads, list) else [uploads]
            if not 1 <= len(uploads) <= MAX_FILES:
                raise ValueError(f'파일은 한 번에 최대 {MAX_FILES}개까지 선택할 수 있습니다.')
            try:
                confidence = float(form.getfirst('confidence', '25'))
                interval = float(form.getfirst('interval', '1'))
            except ValueError as exc:
                raise ValueError('신뢰도와 프레임 간격은 숫자로 입력하세요.') from exc
            dataset = form.getfirst('dataset', 'coast')
            if not 1 <= confidence <= 100 or not 0.25 <= interval <= 10:
                raise ValueError('신뢰도 또는 프레임 간격 값이 범위를 벗어났습니다.')
            if dataset not in {'coast', 'float'}:
                raise ValueError('촬영 환경 값이 올바르지 않습니다.')
            metadata = metadata_from_form(form)

            TMP.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=TMP, prefix='marine-upload-') as work:
                media_files = []
                for index, upload in enumerate(uploads):
                    filename = Path(upload.filename or '').name
                    suffix = Path(filename).suffix.lower()
                    if suffix not in ALLOWED_EXTENSIONS or not upload.file:
                        raise ValueError(f'지원되지 않는 파일입니다: {filename or "이름 없음"}')
                    media_path = Path(work) / f'input_{index:02d}{suffix}'
                    with media_path.open('wb') as target:
                        shutil.copyfileobj(upload.file, target)
                    media_files.append((media_path, filename))
                with PROCESS_LOCK:
                    result = process_batch(media_files, confidence, interval, dataset, metadata)
            self.send_json(200, result)
        except ValueError as exc:
            self.send_json(400, {'error': str(exc)})
        except Exception as exc:
            traceback.print_exc()   # stderr
            detail = f'{type(exc).__name__}: {exc}'[:200]
            self.send_json(500, {'error': f'파일 처리 중 오류가 발생했습니다 ({detail}). 서버 로그를 확인하세요.'})


def self_test():
    assert Path('x.MP4').suffix.lower() in ALLOWED_EXTENSIONS
    assert Path('x.JPEG').suffix.lower() in ALLOWED_EXTENSIONS
    assert MAX_FRAMES == 300 and MAX_FILES == 20 and MAX_UPLOAD_BYTES == 500 * 1024 * 1024
    preview = preview_detections({
        'imageWidth': 200, 'imageHeight': 100,
        'detections': [{'label': 'PET_Bottle', 'confidence': 91.2, 'points': [[150, 80], [50, 20]]}],
    })[0]
    assert preview == {'label': 'PET병', 'confidence': 91.2, 'x': 25.0, 'y': 20.0, 'w': 50.0, 'h': 60.0}
    class Form:
        values = {'capture_date': '2026-07-31', 'capture_time': '09:30', 'device': 'Mavic 3',
                  'altitude': '12.5', 'lat': '34.31', 'lon': '126.75', 'site_name': '완도 시험지'}

        def getfirst(self, key, default=None):
            return self.values.get(key, default)

    metadata = metadata_from_form(Form())
    assert metadata['altitude'] == 12.5 and metadata['lat'] == 34.31 and metadata['site_name'] == '완도 시험지'
    Form.values = {'capture_date': '2026-07-31', 'device': 'Mavic 3'}
    assert metadata_from_form(Form())['altitude'] is None                  # 고도 미입력은 0m 가 아님
    Form.values = {'capture_date': '2026-07-31', 'device': 'Mavic 3', 'lat': '34.31'}
    try:
        metadata_from_form(Form())
        raise AssertionError('경도 없는 위도를 허용함')
    except ValueError as exc:
        assert '함께 입력' in str(exc)
    print('self-test OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--weights', default=str(DEFAULT_WEIGHTS))
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--device', default=None, help="'0'·'cpu' (기본: GPU 0 이 있으면 GPU, 없으면 cpu)")
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        SETTINGS.weights, SETTINGS.imgsz = Path(args.weights), args.imgsz
        SETTINGS.device, SETTINGS.model_version = resolve_device(args.device), model_version_of(args.weights)
        if not SETTINGS.weights.is_file():
            raise SystemExit(f'가중치 파일이 없습니다: {SETTINGS.weights}')
        # 시작할 때 한 번 읽고 예열해 첫 업로드가 느리지 않게 한다
        load_model(SETTINGS.weights).predict(np.zeros((64, 64, 3), np.uint8), imgsz=SETTINGS.imgsz, device=SETTINGS.device,
                                             quantize=16 if SETTINGS.device != 'cpu' else None, rect=False, verbose=False)
        print(f'모델 {SETTINGS.model_version} · device={SETTINGS.device} · imgsz={SETTINGS.imgsz}')
        reset_dashboard()
        print(f'대시보드: http://{args.host}:{args.port}')
        ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
