"""대체 모델 val 평가 → runs/alt_metrics.json (현재 모델과 같은 기준: P, R, mAP50, mAP50-95, 클래스별). test 는 쓰지 않는다.

1) grouped val 전체 (train_local.py 가 만든 runs/marine_waste_<name>_splits/single.yaml 의 val)
2) 고정 2,000장 val 표본 (data/processed/alt_val2000 — 진단 때 쓴 표본과 같은 이미지, 현재 모델 0.751 / 0.583)
현재 모델 기준값은 runs/marine_waste_ft1_single/results.csv 와 runs/marine_waste_full_single/results.csv 의 최고 epoch.

사용법
  .venv/bin/python scripts/alt_metrics.py --name alt_l960                      # best.pt, GPU
  .venv/bin/python scripts/alt_metrics.py --name alt_l960 --device cpu --sample-only --limit 20   # 경로 점검용
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'
SAMPLE = ROOT / 'data' / 'processed' / 'alt_val2000'
# 진단(2,000장 표본, CPU, imgsz 960)에서 잰 현재 최고 가중치 (models/marine_waste_full_ep1_best.pt)
BASELINE_SAMPLE = {'weights': 'models/marine_waste_full_ep1_best.pt', 'P': 0.7456, 'R': 0.7018, 'mAP50': 0.7510,
                   'mAP50-95': 0.5833}


def best_row(results_csv):
    if not results_csv.is_file():
        return None
    with results_csv.open(encoding='utf-8', newline='') as file:
        rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(file)]
    if not rows:
        return None
    row = max(rows, key=lambda r: float(r['metrics/mAP50-95(B)']))
    return {'epoch': int(float(row['epoch'])), 'epochs_done': len(rows),
            **{k: round(float(row[f'metrics/{m}(B)']), 5) for k, m in
               (('P', 'precision'), ('R', 'recall'), ('mAP50', 'mAP50'), ('mAP50-95', 'mAP50-95'))}}


def evaluate(model_path, data, device, run_name, batch):
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    r = model.val(data=str(data), split='val', imgsz=960, device=device, batch=batch, workers=4 if device != 'cpu' else 2,
                  plots=False, project=str(RUNS / 'alt_eval'), name=run_name, exist_ok=True, verbose=False)
    p, rec, m50, m = (float(x) for x in r.mean_results())
    per_class = {model.names[c]: dict(zip(('P', 'R', 'AP50', 'AP50-95'), (round(float(x), 5) for x in r.class_result(i))))
                 for i, c in enumerate(r.ap_class_index)}
    return {'P': round(p, 5), 'R': round(rec, 5), 'mAP50': round(m50, 5), 'mAP50-95': round(m, 5),
            'per_class': per_class}


def sample_yaml(limit):
    """2,000장 표본 yaml. --limit 이면 앞 N장만 (점검용 별도 목록)."""
    base = SAMPLE / 'val_sample2000.txt'
    assert base.is_file(), f'{base} 없음 — python3 scripts/make_alt_dataset.py 를 먼저 실행'
    listing = base
    if limit:
        listing = SAMPLE / f'val_sample_first{limit}.txt'
        listing.write_text(''.join(base.read_text(encoding='utf-8').splitlines(True)[:limit]), encoding='utf-8')
    names = (SAMPLE / 'dataset.yaml').read_text(encoding='utf-8').split('names:', 1)[1]
    q = lambda p: json.dumps(Path(p).as_posix(), ensure_ascii=False)
    yaml = SAMPLE / ('d.yaml' if not limit else f'd_first{limit}.yaml')
    yaml.write_text(f'path: {q(SAMPLE)}\ntrain: {q(listing)}\nval: {q(listing)}\nnames:{names}', encoding='utf-8')
    return yaml


def main(args):
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
    prefix = f'marine_waste_{args.name}'
    run_dir = RUNS / f'{prefix}_single'
    weights = Path(args.weights) if args.weights else run_dir / 'weights' / 'best.pt'
    assert weights.is_file(), f'가중치 없음: {weights}'
    out = {'created_at': datetime.now().astimezone().isoformat(timespec='seconds'), 'name': args.name,
           'weights': os.path.relpath(weights, ROOT), 'imgsz': 960, 'split_policy': 'val only (test 미평가)',
           'train_best_epoch': best_row(run_dir / 'results.csv')}
    report = ROOT / 'data' / 'processed' / 'alt_dedup' / 'report.json'
    if report.is_file():
        data = json.loads(report.read_text(encoding='utf-8'))
        out['train_list'] = {k: data.get(k) for k in ('train_images_before', 'train_images_after', 'kept_ratio')}
    if not args.sample_only:
        yaml = RUNS / f'{prefix}_splits' / 'single.yaml'
        assert yaml.is_file(), yaml
        out['val_full'] = evaluate(weights, yaml, args.device, f'{prefix}_valfull', args.batch)
        print('val_full', json.dumps({k: v for k, v in out['val_full'].items() if k != 'per_class'}))
    out['val_sample2000' if not args.limit else f'val_sample_first{args.limit}'] = evaluate(
        weights, sample_yaml(args.limit), args.device, f'{prefix}_valsample', args.batch)
    out['baseline'] = {
        'val_full_ft1_best_epoch (YOLO26m, 미세조정)': best_row(RUNS / 'marine_waste_ft1_single' / 'results.csv'),
        'val_full_full_best_epoch (YOLO26m, 1 epoch)': best_row(RUNS / 'marine_waste_full_single' / 'results.csv'),
        'val_sample2000 (YOLO26m ep1_best)': BASELINE_SAMPLE,
    }
    base = out['baseline']['val_full_ft1_best_epoch (YOLO26m, 미세조정)']
    if 'val_full' in out and base:
        out['delta_vs_ft1_val_full'] = {k: round(out['val_full'][k] - base[k], 5) for k in ('mAP50', 'mAP50-95')}
    if 'val_sample2000' in out:
        out['delta_vs_baseline_sample2000'] = {k: round(out['val_sample2000'][k] - BASELINE_SAMPLE[k], 5)
                                               for k in ('mAP50', 'mAP50-95')}
    target = Path(args.out) if args.out else RUNS / 'alt_metrics.json'
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('WROTE', target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--name', default='alt_l960')
    parser.add_argument('--weights', help='기본: runs/marine_waste_<name>_single/weights/best.pt')
    parser.add_argument('--device', default='0')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--sample-only', action='store_true', help='2,000장 표본만 (grouped val 전체 생략)')
    parser.add_argument('--limit', type=int, default=0, help='표본 앞 N장만 (경로 점검용)')
    parser.add_argument('--out', help='기본: runs/alt_metrics.json')
    sys.exit(main(parser.parse_args()))
