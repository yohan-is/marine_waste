"""학습된 YOLO 가중치 → schema A 추론 JSON (dashboard/schema/model_output_schema.md).

build_dashboard.py --source predictions 의 입력을 만든다.
촬영 메타데이터(date·device·altitude·gtype)는 모델이 알 수 없으므로 원본 AI Hub
라벨 JSON에서 가져온다. 본선 LX 데이터에서는 드론 비행 로그가 이 자리를 대신한다.

사용법
  python scripts/predict_to_schema.py
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'dashboard' / 'predictions'
DEFAULT_WEIGHTS = ROOT / 'models' / 'marine_waste_v3_fold1_best.pt'
MODEL_VERSION = 'MarineWaste-V3-Fold1-Preliminary'
IMAGE_ROOT = ROOT / 'data' / 'processed' / 'colab_detection' / 'images'
# 번들 파일명(coastal_CD_1.jpg) → 원본 라벨 JSON 을 찾을 디렉터리
META_DIRS = [ROOT / 'data' / 'coastal_waste' / 'TL1', ROOT / 'data' / 'floating_waste' / 'labels_bbox']
META_FIELDS = ['imageWidth', 'imageHeight', 'date', 'time', 'device', 'camera', 'altitude',
               'lat', 'lon', 'gtype', 'site_name']


def meta_index():
    index = {}
    for base in META_DIRS:
        for path in base.rglob('*.json'):
            index.setdefault(path.stem, path)
    assert index, f'원본 라벨 JSON을 찾지 못함: {META_DIRS}'
    return index


def source_stem(image_path):
    """coastal_CD_1.jpg / floating_FD_10043.jpg → CD_1 / FD_10043"""
    stem = image_path.stem
    for prefix in ('coastal_', 'floating_', 'clean_'):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def predict_images(weights, images, out, conf, imgsz, model_version,
                   site_id=None, dataset='coast', capture_date=None, capture_time=None,
                   device=None, camera=None, altitude=None, lat=None, lon=None, site_name=None):
    config_dir = ROOT / '.ultralytics'
    config_dir.mkdir(exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(config_dir))
    from ultralytics import YOLO

    weights = Path(weights)
    assert weights.is_file(), f'가중치 없음: {weights}'
    images = [Path(path) for path in images]
    assert images, '추론할 이미지가 없음'
    index = {} if site_id else meta_index()
    model = YOLO(str(weights))
    analyzed_at = datetime.now(timezone.utc).isoformat()

    docs = []
    missing = 0
    for image_path in images:
        result = model.predict(str(image_path), conf=conf / 100, imgsz=imgsz, verbose=False)[0]
        height, width = result.orig_shape
        meta_path = index.get(source_stem(image_path))
        meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path else {
            'date': capture_date,
            'time': capture_time,
            'device': device,
            'camera': camera,
            'altitude': altitude,
            'lat': lat,
            'lon': lon,
            'gtype': f'video-{dataset}' if site_id else None,
            'site_name': site_name,
        }
        if not meta_path and not site_id:
            missing += 1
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
    print(f'{len(docs)} images -> {out.relative_to(ROOT)} '
          f'(detections {sum(len(d["detections"]) for d in docs)}, 메타 결측 {missing})')
    return out


def main(weights, split, conf, imgsz, limit, model_version):
    images = sorted((IMAGE_ROOT / split).glob('*.jpg'))
    assert images, f'{IMAGE_ROOT / split} 에 이미지가 없음'
    if limit:
        images = images[:limit]
    return predict_images(weights, images, OUT_DIR / f'{split}_predictions.json',
                          conf, imgsz, model_version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--weights', default=str(DEFAULT_WEIGHTS))
    parser.add_argument('--model-version', default=MODEL_VERSION)
    parser.add_argument('--split', default='test')
    parser.add_argument('--conf', type=float, default=25.0, help='0~100 스케일')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--no-dashboard', action='store_true')
    args = parser.parse_args()
    prediction_file = main(args.weights, args.split, args.conf, args.imgsz, args.limit,
                           args.model_version)
    if not args.no_dashboard:
        from build_dashboard import build
        build('predictions', prediction_file, args.conf)
