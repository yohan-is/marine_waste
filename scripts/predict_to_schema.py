"""학습된 YOLO 가중치 → schema A 추론 JSON (dashboard/schema/model_output_schema.md).

build_dashboard.py --source predictions 의 입력을 만든다.
촬영 메타데이터(date·device·altitude·gtype)는 모델이 알 수 없으므로 원본 AI Hub
라벨 JSON에서 가져온다. 본선 LX 데이터에서는 드론 비행 로그가 이 자리를 대신한다.
클래스 이름은 항상 가중치의 model.names 를 쓴다 (체크포인트마다 인덱스 순서가 다를 수 있음).

사용법
  python scripts/predict_to_schema.py                                   # aihub_full_grouped test 전체
  python scripts/predict_to_schema.py --sample 300 --weights models/marine_waste_full_final.pt
  python scripts/predict_to_schema.py --data data/processed/aihub_full_grouped --split test --sample 20 --device cpu
  python scripts/predict_to_schema.py --self-test
"""

import argparse
import csv
import json
import os
import random
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'dashboard' / 'predictions'
V3_WEIGHTS = ROOT / 'models' / 'marine_waste_v3_fold1_best.pt'
FINAL_WEIGHTS = ROOT / 'models' / 'marine_waste_full_final.pt'   # YOLO26 전체 데이터 최종본. 있으면 기본값
DEFAULT_WEIGHTS = FINAL_WEIGHTS if FINAL_WEIGHTS.is_file() else V3_WEIGHTS
MODEL_VERSIONS = {V3_WEIGHTS.name: 'MarineWaste-V3-Fold1-Preliminary',
                  FINAL_WEIGHTS.name: 'MarineWaste-YOLO26-Full'}
DEFAULT_DATA = ROOT / 'data' / 'processed' / 'aihub_full_grouped'   # images/{split}, groups.csv (prepare_aihub_full.py)
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
SEED = 2026
# 번들 파일명(coastal_CD_1.jpg) → 원본 라벨 JSON 을 찾을 디렉터리
META_DIRS = [ROOT / 'data' / 'coastal_waste' / 'TL1', ROOT / 'data' / 'floating_waste' / 'labels_bbox']
EXTRACTED = ROOT / 'data' / 'aihub' / 'extracted'   # AI Hub 전체 라벨: ?L_*(Bbox)/<하위폴더>/<stem>.json
META_FIELDS = ['imageWidth', 'imageHeight', 'date', 'time', 'device', 'camera', 'altitude',
               'lat', 'lon', 'gtype', 'site_name']

_MODELS = {}
_MODEL_LOCK = threading.Lock()


def model_version_of(weights):
    """가중치 경로 → model_version. runs/<이름>/weights/best.pt 는 <이름>, 그 밖에는 파일 이름."""
    weights = Path(weights)
    if weights.name in MODEL_VERSIONS:
        return MODEL_VERSIONS[weights.name]
    run_weights = weights.stem in ('best', 'last') and weights.parent.name == 'weights'
    return weights.parents[1].name if run_weights else weights.stem


MODEL_VERSION = model_version_of(DEFAULT_WEIGHTS)


def resolve_device(device=None):
    """None/'auto' → GPU 0 이 보이면 '0', 아니면 'cpu'. GPU 를 골랐는데 없으면 경고 후 cpu."""
    import torch
    device = str(device).strip() if device is not None else 'auto'
    if device in ('', 'auto'):
        return '0' if torch.cuda.is_available() else 'cpu'
    if device != 'cpu' and not torch.cuda.is_available():
        print(f'경고: CUDA 를 쓸 수 없어 --device {device} 대신 cpu 로 추론합니다.')
        return 'cpu'
    return device


def load_model(weights):
    """가중치 경로별로 한 번만 읽는다. ThreadingHTTPServer 에서 동시에 불려도 한 번만 로드."""
    weights = Path(weights).resolve()
    with _MODEL_LOCK:
        if weights not in _MODELS:
            assert weights.is_file(), f'가중치 없음: {weights}'
            config_dir = ROOT / '.ultralytics'
            config_dir.mkdir(exist_ok=True)
            os.environ.setdefault('YOLO_CONFIG_DIR', str(config_dir))
            from ultralytics import YOLO
            from build_dashboard import KO
            model = YOLO(str(weights))
            unknown = sorted(set(model.names.values()) - set(KO))
            if unknown:   # 대시보드는 11종 이름으로 집계하므로 모르는 이름은 조용히 빠진다
                print(f'경고: 대시보드가 모르는 클래스 이름 {unknown} 은 집계에서 제외됩니다.')
            print(f'모델 로드: {weights} ({len(model.names)}종)')
            _MODELS[weights] = model
        return _MODELS[weights]


def meta_finder():
    """stem → 원본 라벨 JSON 경로(없으면 None). 옛 부분 데이터는 미리 색인, AI Hub 전체(36만 개)는 폴더별로 바로 찾는다."""
    index = {}
    for base in META_DIRS:
        for path in base.rglob('*.json'):
            index.setdefault(path.stem, path)
    label_dirs = sorted(path for path in EXTRACTED.glob('?L_*(Bbox)/*') if path.is_dir())
    assert index or label_dirs, f'원본 라벨 JSON을 찾지 못함: {META_DIRS + [EXTRACTED]}'

    def find(stem):
        if stem in index:
            return index[stem]
        return next((path for path in (d / f'{stem}.json' for d in label_dirs) if path.is_file()), None)
    return find


def read_meta(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):   # 깨진 라벨 JSON(report.json parse_errors)은 메타 결측으로 둔다
        return None


def source_stem(image_path):
    """coastal_CD_1.jpg / floating_FD_10043.jpg → CD_1 / FD_10043"""
    stem = image_path.stem
    for prefix in ('coastal_', 'floating_', 'clean_'):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def predict_images(weights, images, out, conf, imgsz, model_version,
                   site_id=None, dataset='coast', capture_date=None, capture_time=None,
                   device=None, camera=None, altitude=None, lat=None, lon=None, site_name=None,
                   gtype=None, infer_device=None):
    """site_id 가 있으면 업로드(메타는 인자로), 없으면 데이터셋 이미지(메타는 원본 라벨 JSON).
    device 는 촬영 장비, infer_device 는 추론 장치('0'·'cpu', None=자동)."""
    images = [Path(path) for path in images]
    assert images, '추론할 이미지가 없음'
    find_meta = (lambda stem: None) if site_id else meta_finder()
    model = load_model(weights)
    infer_device = resolve_device(infer_device)
    analyzed_at = datetime.now(timezone.utc).isoformat()

    docs = []
    missing = 0
    for image_path in images:
        result = model.predict(str(image_path), conf=conf / 100, imgsz=imgsz, device=infer_device,
                               quantize=16 if infer_device != 'cpu' else None, rect=False, verbose=False)[0]   # GPU 는 FP16
        height, width = result.orig_shape
        meta_path = find_meta(source_stem(image_path))
        meta = read_meta(meta_path) if meta_path else None
        if meta is None:
            missing += not site_id
            meta = {
                'date': capture_date,
                'time': capture_time,
                'device': device,
                'camera': camera,
                'altitude': altitude,
                'lat': lat,
                'lon': lon,
                'gtype': gtype,
                'site_name': site_name,
            }
        doc = {k: meta.get(k) for k in META_FIELDS}
        doc.update({
            'imagePath': image_path.name,
            'imageWidth': meta.get('imageWidth') or width,
            'imageHeight': meta.get('imageHeight') or height,
            'dataset': dataset if site_id else ('float' if meta.get('gtype') in ('Blue', 'Brown') else 'coast'),
            'site_id': site_id,
            'model_version': model_version,
            'analyzed_at': analyzed_at,
            'detections': [{
                'label': result.names[int(box.cls)],
                'points': [[round(v, 1) for v in box.xyxy[0].tolist()[:2]],
                           [round(v, 1) for v in box.xyxy[0].tolist()[2:]]],
                'shape_type': 'rectangle',
                'confidence': round(float(box.conf) * 100, 1),   # schema A 는 0~100 스케일
            } for box in result.boxes],
        })
        docs.append(doc)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'{len(docs)} images -> {os.path.relpath(out, ROOT)} '
          f'(detections {sum(len(d["detections"]) for d in docs)}, 메타 결측 {missing}, {infer_device})')
    return out


def read_groups(data, split):
    """groups.csv(bundled_name,split,group) → {파일명: 촬영 그룹}. 없으면 빈 dict (전체가 한 그룹)."""
    path = Path(data) / 'groups.csv'
    if not path.is_file():
        return {}
    with path.open(encoding='utf-8', newline='') as file:
        return {row['bundled_name']: row['group'] for row in csv.DictReader(file) if row['split'] == split}


def sample_images(images, n, groups, seed=SEED):
    """촬영 그룹마다 섞어 두고 돌아가며 한 장씩 → n 장. 작은 그룹이 바닥나면 남은 그룹이 채운다 (seed 고정 시 결정적)."""
    rng = random.Random(seed)
    by_group = defaultdict(list)
    for path in sorted(images):
        by_group[groups.get(path.name, '')].append(path)
    queues = [rng.sample(by_group[key], len(by_group[key])) for key in sorted(by_group)]
    rng.shuffle(queues)
    picked = []
    while len(picked) < n and any(queues):
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop())
    return sorted(picked)


def main(weights, data, split, conf, imgsz, limit, model_version, sample=0, seed=SEED, infer_device=None, out=None):
    image_dir = Path(data) / 'images' / split
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES) \
        if image_dir.is_dir() else []
    assert images, f'{image_dir} 에 이미지가 없음'
    if sample:
        groups = read_groups(data, split)
        images = sample_images(images, sample, groups, seed)
        print(f'{split} {len(images)}장 표본 (촬영 그룹 {len({groups.get(p.name, "") for p in images})}개, seed {seed})')
    elif limit:
        images = images[:limit]
    return predict_images(weights, images, out or OUT_DIR / f'{split}_predictions.json',
                          conf, imgsz, model_version or model_version_of(weights), infer_device=infer_device)


def self_test():
    images = [Path(f'{g}_{i}.jpg') for g in 'abc' for i in range(10 if g == 'a' else 2)]
    groups = {path.name: path.name[0] for path in images}
    picked = sample_images(images, 6, groups)
    assert picked == sample_images(images, 6, groups) and len(set(picked)) == 6          # 결정적·중복 없음
    assert sorted(sum(p.name[0] == g for p in picked) for g in 'abc') == [2, 2, 2]      # 그룹마다 고르게
    assert len(sample_images(images, 100, groups)) == len(images)                        # n 이 크면 전체
    assert sum(p.name[0] == 'a' for p in sample_images(images, 8, groups)) == 4          # 작은 그룹 몫은 큰 그룹이
    assert model_version_of(V3_WEIGHTS) == 'MarineWaste-V3-Fold1-Preliminary'
    assert model_version_of(ROOT / 'runs' / 'cmp_m960' / 'weights' / 'best.pt') == 'cmp_m960'
    assert model_version_of('/tmp/weights/cmp_best.pt') == 'cmp_best'
    assert source_stem(Path('floating_FD_10043.jpg')) == 'FD_10043'
    print('self-test OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--weights', default=str(DEFAULT_WEIGHTS))
    parser.add_argument('--model-version', default=None, help='기본: 가중치 경로에서 결정')
    parser.add_argument('--data', default=str(DEFAULT_DATA), help='YOLO 데이터셋 루트 (images/{split}, groups.csv)')
    parser.add_argument('--split', default='test')
    parser.add_argument('--sample', type=int, default=0, help='촬영 그룹에 고르게 N장 표본 (0=전체)')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--limit', type=int, default=0, help='정렬 순 앞 N장 (--sample 이 없을 때)')
    parser.add_argument('--conf', type=float, default=25.0, help='0~100 스케일')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--device', default=None, help="'0'·'cpu' (기본: GPU 0 이 있으면 GPU)")
    parser.add_argument('--out', default=None, help='기본: dashboard/predictions/{split}_predictions.json')
    parser.add_argument('--no-dashboard', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        raise SystemExit
    prediction_file = main(args.weights, args.data, args.split, args.conf, args.imgsz, args.limit,
                           args.model_version, args.sample, args.seed, args.device, args.out)
    if not args.no_dashboard:
        from build_dashboard import build
        build('predictions', prediction_file, args.conf)
