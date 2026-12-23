"""로컬 GPU 학습: 그룹 K-fold CV(train_colab_v3.ipynb 방식) 또는 단일 학습 → test 1회 평가.

--folds K (≥2, 기본 3): train+val 을 촬영 그룹 단위 multi-label stratified K-fold 로 교차검증하고, val mAP50-95 가
  가장 높은 fold 의 best.pt 를 train+val 전체에서 한 번 더 미세조정한다 (노트북 방식).
--folds 1: train 으로 한 번 학습하며 매 epoch val 로 검증하고 best.pt 를 최종 모델로 쓴다 (AI Hub 전체처럼 큰 데이터용).
어느 쪽이든 원본 test split 은 마지막에 한 번만 평가한다. 중단되면 같은 명령으로 다시 실행한다
(DONE 표식은 건너뛰고, last.pt 는 이어서 학습).

사용법
  python scripts/prepare_detection.py --colab-bundle
  python scripts/train_local.py --name v4                                  # colab_detection, 3-fold
  python scripts/train_local.py --folds 1 --data-root data/processed/aihub_full_grouped --name aihub_g1 --epochs 30
  python scripts/train_local.py --self-test        # GPU·데이터·ultralytics 없이 순수 로직 점검
"""

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / 'data' / 'processed' / 'colab_detection'
RUNS = ROOT / 'runs'
MODELS = ROOT / 'models'
DEFAULT_MODEL = 'yolo26m.pt'
NAMES = ['Plastic_Buoy', 'Rope', 'PET_Bottle', 'Net', 'Metal', 'Styrofoam_Piece', 'Glass', 'Plastic_ETC',
         'Styrofoam_Buoy', 'Plastic_Buoy_China', 'Styrofoam_Box']
NC = len(NAMES)
SPLITS = ('train', 'val', 'test')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
METRICS = ('precision', 'recall', 'mAP50', 'mAP50-95')
OVERSAMPLE_CAP = 3
SEED = 2026  # fold k 의 seed 는 SEED + k
OPTIMIZERS = ('AdamW', 'auto', 'MuSGD', 'SGD')
# 노트북 셀 3·4 의 하이퍼파라미터 그대로. imgsz·batch·device·workers·cache·optimizer 는 CLI/모드에서 정한다.
# copy_paste 는 세그먼트 라벨에만 적용되므로 Bbox 데이터에서는 효과가 없다 (노트북 값 유지).
CV_ARGS = dict(
    optimizer='AdamW', lr0=0.001, lrf=0.01, cos_lr=True, weight_decay=0.0005, warmup_epochs=3, patience=10,
    cache='disk', amp=True, deterministic=True,
    degrees=10.0, translate=0.1, scale=0.5, fliplr=0.5, flipud=0.5, mosaic=1.0, mixup=0.1, copy_paste=0.1,
    close_mosaic=10, plots=True,
)
FINAL_ARGS = dict(
    val=False, optimizer='AdamW', lr0=0.00025, lrf=0.01, cos_lr=True, weight_decay=0.0005, warmup_epochs=1,
    cache='disk', amp=True, deterministic=True, seed=2030,
    degrees=10.0, translate=0.1, scale=0.4, fliplr=0.5, flipud=0.5, mosaic=0.7, mixup=0.05, copy_paste=0.05,
    close_mosaic=5, plots=True,
)
EVAL_LABELS = {'test': '표준 (NMS, predict 기본 경로)', 'test_e2e': 'end-to-end (NMS-free 헤드, nms=False)',
               'test_tta': 'TTA (NMS 경로, 3배율·좌우반전)'}


def rel(path):
    """저장소 안 경로는 루트 기준 상대 경로로 (보고서용)."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


# ---------------------------------------------------------------- 데이터·분할 (순수 Python)

def find_group_csv(data_root, explicit=None):
    """--groups → <data-root>/groups.csv → data/processed/marine_waste_v3_groups.csv → 저장소 루트 순.

    노트북은 <data>/groups.csv 다음에 MyDrive/marine_waste_v3_groups.csv 를 찾았다.
    """
    candidates = [Path(explicit)] if explicit else [
        data_root / 'groups.csv',
        ROOT / 'data' / 'processed' / 'marine_waste_v3_groups.csv',
        ROOT / 'marine_waste_v3_groups.csv',
    ]
    found = next((path for path in candidates if path.is_file()), None)
    assert found, f'그룹 CSV 없음: {[str(path) for path in candidates]} — prepare_detection.py --colab-bundle 로 생성'
    return found.resolve()


def load_records(data_root, group_csv):
    """그룹 CSV(bundled_name, split, group) → 이미지·라벨 경로와 클래스. 번들 이미지는 빠짐없이 CSV 에 있어야 한다."""
    data_yaml = data_root / 'dataset.yaml'
    assert data_yaml.is_file(), f'{data_yaml} 없음 — python scripts/prepare_detection.py --colab-bundle'
    found = re.findall(r'^\s+(\d+):\s*(\S+)\s*$', data_yaml.read_text(encoding='utf-8'), re.M)
    names = [name for _, name in sorted(found, key=lambda item: int(item[0]))]
    assert names == NAMES, f'{data_yaml} 의 클래스가 NAMES 와 다름: {names}'

    records = []
    with group_csv.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        missing = {'bundled_name', 'split', 'group'} - set(reader.fieldnames or ())
        assert not missing, f'{group_csv} 에 열 없음: {sorted(missing)}'
        for row in reader:
            assert row['split'] in SPLITS, f'알 수 없는 split: {row}'
            image = data_root / 'images' / row['split'] / row['bundled_name']
            label = data_root / 'labels' / row['split'] / f'{image.stem}.txt'
            assert image.is_file(), image
            assert label.is_file(), label
            boxes = [int(line.split()[0]) for line in label.read_text(encoding='utf-8').splitlines() if line.strip()]
            assert all(0 <= class_id < NC for class_id in boxes), f'클래스 id 범위 밖: {label}'
            records.append({**row, 'image_path': image, 'label_path': label,
                            'boxes': boxes, 'classes': sorted(set(boxes))})

    listed = {row['image_path'] for row in records}
    assert len(listed) == len(records), f'{group_csv} 에 중복 행 있음'
    # 노트북의 고정 장수 assert(2659/444/2215) 대신: 데이터를 다시 만들면 groups.csv 도 같이 바뀌어야 한다.
    extra = sorted(path for path in (data_root / 'images').rglob('*') if path.suffix.lower() in IMAGE_SUFFIXES
                   and path not in listed)
    assert not extra, f'그룹 CSV 에 없는 이미지 {len(extra)}장 (예: {extra[0]}) — 오래된 groups.csv 인지 확인'
    return records


def split_counts(records):
    """split 별 이미지·양성·음성(빈 라벨)·그룹·클래스별 객체 수."""
    counts = {}
    for split in SPLITS:
        rows = [row for row in records if row['split'] == split]
        instances = Counter(class_id for row in rows for class_id in row['boxes'])
        counts[split] = {
            'images': len(rows),
            'positives': sum(bool(row['boxes']) for row in rows),
            'negatives': sum(not row['boxes'] for row in rows),
            'groups': len({row['group'] for row in rows}),
            'objects': sum(instances.values()),
            'instances': {name: instances[index] for index, name in enumerate(NAMES)},
        }
    return counts


def group_overlap(records):
    """val 중 train 그룹, test 중 train·val 그룹에 속한 이미지 수 (같은 촬영을 split 끼리 나눠 가지면 > 0 = 누수)."""
    groups = {split: {row['group'] for row in records if row['split'] == split} for split in SPLITS}
    seen = groups['train'] | groups['val']
    return {'val_in_train_groups': sum(row['group'] in groups['train'] for row in records if row['split'] == 'val'),
            'test_in_train_val_groups': sum(row['group'] in seen for row in records if row['split'] == 'test')}


def _pstd(values):
    """모집단 표준편차 (np.std, ddof=0). fsum 이라 fold 순서와 무관 → 동률은 노트북 의도대로 크기·번호 순."""
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / len(values))


def assign_folds(pool, k):
    """탐욕적 multi-label stratified group K-fold (노트북 셀 2 와 같은 규칙).

    그룹마다 클래스별 이미지 수 벡터(마지막 칸 = 빈 라벨 hard negative)를 만들고, 전체 대비 비중이 가장 큰
    그룹부터 '클래스 비중의 fold 간 표준편차 평균 + 0.15 × 크기 비중 표준편차' 가 가장 작은 fold 에 넣는다.
    """
    groups = {}
    for row in pool:
        groups.setdefault(row['group'], []).append(row)
    vectors = {}
    for group, rows in groups.items():
        vector = [0] * (NC + 1)
        for row in rows:
            for class_id in row['classes'] or [NC]:
                vector[class_id] += 1
        vectors[group] = vector
    total = [max(sum(column), 1) for column in zip(*vectors.values())]
    ordered = sorted(groups, key=lambda group: (-max(v / t for v, t in zip(vectors[group], total)),
                                                -len(groups[group]), group))

    fold_groups = [set() for _ in range(k)]
    counts = [[0] * (NC + 1) for _ in range(k)]
    sizes = [0] * k
    for group in ordered:
        vector, size = vectors[group], len(groups[group])
        choices = []
        for fold in range(k):
            candidate = [[c + v for c, v in zip(counts[f], vector)] if f == fold else counts[f] for f in range(k)]
            class_error = math.fsum(_pstd([candidate[f][j] / total[j] for f in range(k)])
                                    for j in range(NC + 1)) / (NC + 1)
            size_error = _pstd([(s + size if f == fold else s) / len(pool) for f, s in enumerate(sizes)])
            choices.append((class_error + 0.15 * size_error, sizes[fold], fold))
        fold = min(choices)[2]
        fold_groups[fold].add(group)
        counts[fold] = [c + v for c, v in zip(counts[fold], vector)]
        sizes[fold] += size

    assert sum(map(len, fold_groups)) == len(groups) and set().union(*fold_groups) == set(groups), '그룹 누락/중복'
    missing = [(fold, NAMES[c]) for fold in range(k) for c in range(NC) if counts[fold][c] == 0]
    assert not missing, f'검증 fold 에 없는 클래스 (그룹 수가 {k}개 미만?): {missing}'
    return fold_groups


def oversampled_paths(rows, cap=OVERSAMPLE_CAP):
    """가장 희귀한 클래스 기준 ceil(sqrt(중앙 빈도 / 희귀 빈도))회 반복 (최대 cap). 빈 라벨은 1회."""
    frequencies = [0] * NC
    for row in rows:
        for class_id in row['classes']:
            frequencies[class_id] += 1
    present = [frequency for frequency in frequencies if frequency]
    assert present, '양성 이미지가 없음'
    reference = float(statistics.median(present))
    paths, repeats = [], []
    for row in rows:
        repeat = 1
        if row['classes']:
            rarest = max(1, min(frequencies[class_id] for class_id in row['classes']))
            repeat = min(cap, max(1, math.ceil(math.sqrt(reference / rarest))))
        paths.extend([row['image_path'].as_posix()] * repeat)
        repeats.append(repeat)
    return paths, repeats


def write_lines(path, values):
    path.write_text('\n'.join(map(str, values)) + '\n', encoding='utf-8')


def write_train_list(path, rows, cap):
    """학습 목록 (cap=1 이면 과표본 없음). cap=3 이었다면 몇 장이 몇 번 반복됐을지도 함께 돌려준다."""
    paths, repeats = oversampled_paths(rows, cap)
    write_lines(path, paths)
    would = Counter(oversampled_paths(rows)[1])
    return {'oversampled': len(paths), 'repeat_max': max(repeats),
            'repeat_hist_cap3': {str(repeat): count for repeat, count in sorted(would.items())}}


def write_yaml(path, data_root, train_list, val_list, test_list):
    """ultralytics 데이터 yaml. 저장소 경로에 공백·한글이 있어 JSON 문자열(= YAML 큰따옴표)로 쓴다."""
    quote = lambda value: json.dumps(Path(value).as_posix(), ensure_ascii=False)
    names = '\n'.join(f'  {index}: {name}' for index, name in enumerate(NAMES))
    path.write_text(f'path: {quote(data_root)}\ntrain: {quote(train_list)}\nval: {quote(val_list)}\n'
                    f'test: {quote(test_list)}\nnames:\n{names}\n', encoding='utf-8')


def guard_split(split_dir, records, fold_groups, config, started):
    """학습이 시작된 실행을 다른 데이터·fold·설정으로 이어가면 그룹 누수·비교 불가 → 중단."""
    rows = sorted((row['split'], row['bundled_name'], row['group']) for row in records)
    state = {'data_sha256': hashlib.sha256(json.dumps([rows, [sorted(g) for g in fold_groups]]).encode()).hexdigest(),
             **config}
    marker = split_dir / 'split_state.json'
    saved = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else state
    changed = sorted(key for key in state.keys() | saved.keys() if state.get(key) != saved.get(key))
    assert not (changed and started), (f'{split_dir.name} 는 다른 {changed} 로 학습을 시작한 실행 — '
                                       '새 --name 을 쓰거나 runs/ 의 해당 실행 폴더를 지우세요')
    split_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def prepare_splits(records, k, split_dir, data_root, config, started=False, cap=OVERSAMPLE_CAP, allow_overlap=False):
    """test 격리 + 학습 목록·yaml 을 split_dir 에 쓴다. 반환: (runs, final, group_overlap).

    k≥2: 그룹 K-fold 목록·yaml 과 최종(train+val 전체) 목록·yaml. k=1: train/val 목록과 single.yaml (final 없음).
    """
    test = [row for row in records if row['split'] == 'test']
    pool = [row for row in records if row['split'] != 'test']
    assert test and pool, f'test {len(test)}장 / train+val {len(pool)}장 — 비어 있으면 안 됨'
    overlap = group_overlap(records)
    leaked = overlap['test_in_train_val_groups'] + (overlap['val_in_train_groups'] if k == 1 else 0)
    assert allow_overlap or not leaked, (f'평가 이미지가 학습과 같은 촬영 그룹에 있음 {overlap} — 그룹 단위로 나눈 '
                                         '데이터를 쓰거나, 누수를 감수하고 모델 카드에 남기려면 --allow-group-overlap')
    test_list = split_dir / 'test.txt'

    if k == 1:
        train = [row for row in pool if row['split'] == 'train']
        val = [row for row in pool if row['split'] == 'val']
        assert train and val, f'train {len(train)}장 / val {len(val)}장 — 비어 있으면 안 됨'
        guard_split(split_dir, records, [{row['group'] for row in val}], config, started)
        write_lines(test_list, [row['image_path'].as_posix() for row in test])
        info = write_train_list(split_dir / 'train.txt', train, cap)
        write_lines(split_dir / 'val.txt', [row['image_path'].as_posix() for row in val])
        write_yaml(split_dir / 'single.yaml', data_root, split_dir / 'train.txt', split_dir / 'val.txt', test_list)
        run = {'fold': 'single', 'yaml': split_dir / 'single.yaml', 'train_images': len(train), **info,
               'val_images': len(val), 'val_groups': len({row['group'] for row in val})}
        print(f'single train={len(train)} lines={info["oversampled"]} val={len(val)} test={len(test)} '
              f'repeat_hist(cap3)={info["repeat_hist_cap3"]}')
        return [run], None, overlap

    fold_groups = assign_folds(pool, k)
    guard_split(split_dir, records, fold_groups, config, started)
    write_lines(test_list, [row['image_path'].as_posix() for row in test])
    folds = []
    for fold, groups in enumerate(fold_groups):
        validation = [row for row in pool if row['group'] in groups]
        training = [row for row in pool if row['group'] not in groups]
        assert validation and training, f'fold{fold} 가 비어 있음'
        assert {row['group'] for row in validation}.isdisjoint({row['group'] for row in training}), f'fold{fold} 누수'
        train_list, val_list = split_dir / f'fold{fold}_train.txt', split_dir / f'fold{fold}_val.txt'
        info = write_train_list(train_list, training, cap)
        write_lines(val_list, [row['image_path'].as_posix() for row in validation])
        write_yaml(split_dir / f'fold{fold}.yaml', data_root, train_list, val_list, test_list)
        folds.append({'fold': fold, 'yaml': split_dir / f'fold{fold}.yaml', 'train_images': len(training), **info,
                      'val_images': len(validation), 'val_groups': len(groups)})
        print(f'fold={fold} train={len(training)} oversampled={info["oversampled"]} val={len(validation)} '
              f'groups={len(groups)} repeat_max={info["repeat_max"]}')

    all_list = split_dir / 'all_train_val.txt'
    info = write_train_list(all_list, pool, cap)
    # 노트북 그대로 final 의 val 은 fold0 val(= 학습 데이터 일부). val=False 라 마지막 epoch 점검에만 쓰이고 보고하지 않는다.
    write_yaml(split_dir / 'final.yaml', data_root, all_list, split_dir / 'fold0_val.txt', test_list)
    return folds, {'yaml': split_dir / 'final.yaml', 'train_images': len(pool), 'oversampled': info['oversampled']}, overlap


def run_settings(args):
    """모드별 기본값. K-fold: 노트북 그대로 (cache=disk, AdamW lr0 0.001).
    단일 학습: 큰 데이터용 (cache 없음 — disk 는 원본 해상도 .npy 라 수백 GB; optimizer=auto — ultralytics 가
    반복 1만 회 초과면 MuSGD lr0 0.01, 아니면 AdamW lr0 0.002·5/(4+nc) 를 고른다)."""
    single = args.folds == 1
    cache = args.cache or ('none' if single else 'disk')
    optimizer = args.optimizer or ('auto' if single else 'AdamW')
    cv_args = {**CV_ARGS, 'cache': False if cache == 'none' else cache, 'optimizer': optimizer}
    if optimizer in ('SGD', 'MuSGD'):
        cv_args['lr0'] = 0.01  # ultralytics 의 SGD 계열 기본값 (AdamW 용 0.001 은 너무 작음)
    for item in getattr(args, 'hyp', None) or []:  # --hyp lr0=0.0015 처럼 학습 인자를 직접 덮어쓴다 (미세조정용)
        key, value = item.split('=', 1)
        cv_args[key] = ast.literal_eval(value)
    return {'mode': 'single' if single else f'{args.folds}-fold',
            'oversample_cap': 1 if args.no_oversample else OVERSAMPLE_CAP, 'cv_args': cv_args,
            'final_args': None if single else {**FINAL_ARGS, 'cache': cv_args['cache']}}


# ---------------------------------------------------------------- 지표·보고서 (순수 Python)

def best_epoch_metrics(results_csv):
    """results.csv 에서 val mAP50-95 가 가장 높은 epoch 의 지표 (동률이면 앞 epoch, pandas idxmax 와 같음)."""
    with results_csv.open(encoding='utf-8', newline='') as file:
        rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(file)]
    key = 'metrics/mAP50-95(B)'
    scored = [row for row in rows if math.isfinite(float(row.get(key) or 'nan'))]
    assert scored, f'{results_csv} 에 {key} 값 없음'
    best = max(scored, key=lambda row: float(row[key]))
    # ultralytics ≥8.1 은 epoch 을 1부터 쓴다. 노트북의 '+1' 은 0부터 쓰던 옛 형식 기준이라 둘 다 처리.
    offset = 1 if float(rows[0]['epoch']) == 0 else 0
    return {'best_epoch': int(float(best['epoch'])) + offset, 'epochs_run': int(float(rows[-1]['epoch'])) + offset,
            'precision': float(best['metrics/precision(B)']), 'recall': float(best['metrics/recall(B)']),
            'mAP50': float(best['metrics/mAP50(B)']), 'mAP50-95': float(best[key])}


def summarize_cv(folds):
    """fold 별 best epoch 지표의 평균·표본 표준편차(ddof=1, pandas 기본)와 mAP50-95 최고 fold (동률이면 앞 fold)."""
    return {'best_fold': max(folds, key=lambda row: row['mAP50-95'])['fold'],
            'mean': {key: statistics.mean([row[key] for row in folds]) for key in METRICS},
            'std': {key: statistics.stdev([row[key] for row in folds]) for key in METRICS}}


def det_metrics(metrics):
    """ultralytics DetMetrics → 전체·클래스별 P/R/mAP50/mAP50-95 와 이미지당 처리 시간(ms)."""
    box = metrics.box
    return {
        'overall': dict(zip(METRICS, map(float, (box.mp, box.mr, box.map50, box.map)))),
        'per_class': {metrics.names[int(class_id)]: dict(zip(METRICS, map(float, box.class_result(index))))
                      for index, class_id in enumerate(metrics.ap_class_index)},
        'speed_ms': {key: round(float(value), 2) for key, value in metrics.speed.items()},
    }


def build_report(args, settings, data, runs, cv, final, result, versions):
    report = {
        'name': args.name,
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'versions': versions,
        'config': {'mode': settings['mode'], 'model': args.model, 'imgsz': args.imgsz, 'batch': args.batch,
                   'epochs': args.epochs, 'final_epochs': None if final is None else args.final_epochs,
                   'folds': args.folds, 'workers': args.workers, 'device': 0, 'cv_seed': f'{SEED} + fold',
                   'oversample_cap': settings['oversample_cap'], 'cv_args': settings['cv_args'],
                   'final_args': settings['final_args']},
        'data': data,
        'cv': {'folds': [{key: rel(value) if isinstance(value, Path) else value for key, value in run.items()}
                         for run in runs], **(cv or {})},
        'final': result and {**result, **({'train_images': final['train_images'], 'oversampled': final['oversampled']}
                                          if final else {})},
    }
    if result:
        report['dashboard_command'] = (f'python scripts/predict_to_schema.py --weights {result["weights"]} '
                                       f'--model-version MarineWaste-{args.name.upper()}-Final --imgsz {args.imgsz}')
    return report


def model_card(report):
    """사람이 읽는 모델 카드 (한국어 markdown)."""
    cfg, data, cv, final, versions = (report[key] for key in ('config', 'data', 'cv', 'final', 'versions'))
    single = cfg['mode'] == 'single'
    splits, runs = data['splits'], cv['folds']
    overlap = data.get('group_overlap') or {}
    pool = splits['train']['images'] + splits['val']['images']
    f3 = lambda value: '-' if value is None else f'{value:.3f}'
    row = lambda cells: '| ' + ' | '.join(map(str, cells)) + ' |'
    resolved = runs[0].get('resolved') or {}
    epochs = f'최대 {cfg["epochs"]} epoch' if single else f'CV 최대 {cfg["epochs"]} epoch · 최종 {cfg["final_epochs"]} epoch'
    if single:
        method = (f'train {splits["train"]["images"]}장(학습 목록 {runs[0]["oversampled"]}줄)으로 한 번 학습하며 매 epoch '
                  f'val {splits["val"]["images"]}장으로 검증했고, val mAP50-95 가 가장 높은 epoch 의 best.pt 가 최종 모델이다.')
    else:
        method = (f'train+val {pool}장을 촬영 그룹 단위 multi-label stratified {cfg["folds"]}-fold 로 나눠 교차검증했다 '
                  f'(한 그룹은 한 fold 에만 속함). val mAP50-95 가 가장 높은 fold{cv["best_fold"]} 의 best.pt 를 '
                  f'train+val 전체로 {cfg["final_epochs"]} epoch 미세조정한 last.pt 가 최종 모델이다.')
    oversample = (f'학습 목록은 희귀 클래스 이미지를 최대 {cfg["oversample_cap"]}회 반복했다.' if cfg['oversample_cap'] > 1
                  else '과표본은 쓰지 않았다 (`--no-oversample`).')
    lines = [
        f'# MarineWaste {report["name"]} 모델 카드', '',
        f'- 생성: {report["created_at"]}',
        f'- 최종 가중치: `{final["weights"]}`' if final else '- 최종 가중치: 없음 (`--skip-final`, test 미평가)',
        f'- 방식: {"단일 학습" if single else cfg["mode"] + " 교차검증 + 최종 미세조정"} · 시작 가중치 `{cfg["model"]}` · '
        f'imgsz {cfg["imgsz"]} · batch {cfg["batch"]} (-1 = autobatch, 실제 {resolved.get("batch", "-")}) · {epochs}',
        f'- optimizer: {cfg["cv_args"]["optimizer"]} (실제 {resolved.get("optimizer", "-")}, lr0 {resolved.get("lr0", "-")}) · '
        f'cache {cfg["cv_args"]["cache"]}',
        f'- 환경: ultralytics {versions["ultralytics"]} · torch {versions["torch"]} (CUDA {versions["cuda"]}) · '
        f'{versions["gpu"]} · Python {versions["python"]}',
        f'- 데이터: `{data["root"]}` · 그룹 CSV `{data["groups_csv"]}`',
        '', '## 평가 방법', '',
        f'원본 test split({splits["test"]["images"]}장, {splits["test"]["groups"]}그룹)은 학습·모델 선택에 쓰지 않고 '
        f'마지막에 한 번만 평가했다. {method} {oversample}',
    ]
    if any(overlap.values()):
        lines += ['', '## 누수 경고', '',
                  f'val {overlap["val_in_train_groups"]}장, test {overlap["test_in_train_val_groups"]}장이 학습 데이터와 같은 '
                  '촬영 그룹에 속한다 (`--allow-group-overlap`). 같은 촬영의 다른 사진·타일을 학습한 모델의 점수이므로 '
                  '이 카드의 검증·test 지표는 처음 보는 현장에 대한 성능보다 낙관적이다.']
    lines += [
        '', '## 데이터', '',
        row(['split', '이미지', '양성', '음성(빈 라벨)', '그룹', '객체']), row(['---'] + ['---:'] * 5),
        *(row([split, *(splits[split][key] for key in ('images', 'positives', 'negatives', 'groups', 'objects'))])
          for split in SPLITS),
        '', row(['클래스 (객체 수)', *SPLITS]), row(['---'] + ['---:'] * 3),
        *(row([name, *(splits[split]['instances'][name] for split in SPLITS)]) for name in NAMES),
        '', '## 검증 (val mAP50-95 최고 epoch)' if single else '## 교차검증 (fold 별 val mAP50-95 최고 epoch)', '',
        row(['실행', 'best epoch / 실행', '학습 이미지 (목록 줄)', '검증 이미지 (그룹)', *METRICS]),
        row(['---'] + ['---:'] * 7),
        *(row([run['fold'], f'{run["best_epoch"]} / {run["epochs_run"]}',
               f'{run["train_images"]} ({run["oversampled"]})', f'{run["val_images"]} ({run["val_groups"]})',
               *(f3(run[key]) for key in METRICS)]) for run in runs),
    ]
    if not single:
        lines.append(row(['**평균 ± 표준편차**', '', '', '',
                          *(f'{cv["mean"][key]:.3f} ± {cv["std"][key]:.3f}' for key in METRICS)]))
    if final:
        evals = [key for key in EVAL_LABELS if final.get(key)]
        source = ('단일 학습 best.pt' if single else
                  f'fold{final["init_fold"]} → train+val {final["train_images"]}장, 목록 {final["oversampled"]}줄')
        lines += [
            '', f'## 최종 test ({source})', '',
            row(['평가', *METRICS, '추론 ms/장']), row(['---'] + ['---:'] * 5),
            *(row([EVAL_LABELS[key], *(f3(final[key]['overall'][m]) for m in METRICS),
                   final[key]['speed_ms'].get('inference', '-')]) for key in evals),
            '', row(['클래스', 'test 객체', *METRICS, *(f'{key[5:].upper()} mAP50-95' for key in evals[1:])]),
            row(['---'] + ['---:'] * (5 + len(evals) - 1)),
            *(row([name, splits['test']['instances'][name],
                   *(f3(final['test']['per_class'].get(name, {}).get(m)) for m in METRICS),
                   *(f3(final[key]['per_class'].get(name, {}).get('mAP50-95')) for key in evals[1:])])
              for name in NAMES),
        ]
        if final.get('tta_note'):
            lines += ['', f'- TTA: {final["tta_note"]}']
    fmt = lambda args: ', '.join(f'{key}={value}' for key, value in args.items())
    lines += ['', '## 학습 설정', '',
              f'- {"학습" if single else "CV"} (seed = {SEED}{"" if single else " + fold"}): `{fmt(cfg["cv_args"])}`']
    if cfg['final_args']:
        lines.append(f'- 최종 (fold 가중치에서 시작): `{fmt(cfg["final_args"])}`')
    lines += [
        f'- 공통: imgsz={cfg["imgsz"]}, batch={cfg["batch"]}, device={cfg["device"]}, workers={cfg["workers"]}',
        '- 실제 적용 (체크포인트 train_args): ' + '; '.join(
            f'{run["fold"]} ' + fmt(run.get('resolved') or {}) for run in runs),
        '', '## 해석 시 주의', '',
        '- 검증 지표는 학습 중 val 값(ultralytics 기본 conf 0.001·NMS IoU 0.7)이다.'
        + ('' if single else ' ± 는 표본 표준편차(n-1)이고, fold 선택은 서로 다른 검증 집합의 점수 비교다.'),
        '- copy_paste 는 세그먼트 라벨에만 적용되므로 Bbox 데이터에서는 효과가 없다.',
        '- test 지표는 conf 0.001 기준이며 대시보드(conf 25 후처리) 탐지 수와는 다르다.',
    ]
    if not single:
        lines.append('- 최종 학습은 val=False 이고, 마지막 epoch 자동 검증은 학습에 포함된 fold0 val 로 돌기 때문에 보고하지 않는다.')
    if final:
        lines += ['', '## 대시보드 갱신', '', '```bash', report['dashboard_command'], '```']
    return '\n'.join(lines) + '\n'


def write_reports(report, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = out_dir / f'{report["name"]}_metrics.json'
    card = out_dir / f'{report["name"]}_model_card.md'
    metrics.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    card.write_text(model_card(report), encoding='utf-8')
    return metrics, card


# ---------------------------------------------------------------- 학습 (ultralytics·torch 는 여기서만 import)

def load_ultralytics():
    config_dir = ROOT / '.ultralytics'
    config_dir.mkdir(exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(config_dir))
    import torch
    import ultralytics
    from ultralytics import YOLO

    assert torch.cuda.is_available(), 'CUDA GPU 가 필요합니다 (torch.cuda.is_available() 가 False).'
    arch = 'sm_%d%d' % torch.cuda.get_device_capability(0)
    if arch not in torch.cuda.get_arch_list():
        print(f'경고: torch {torch.__version__} 빌드에 {arch} 커널 없음 — RTX 50 시리즈는 CUDA 12.8 이상 빌드 필요')
    versions = {'python': platform.python_version(), 'ultralytics': ultralytics.__version__,
                'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)}
    print('READY', json.dumps(versions, ensure_ascii=False))
    return YOLO, versions


def resolve_model(model):
    """경로 → models/<이름> → ultralytics 모델 이름 (없으면 runs/ 에 내려받음) 순."""
    for path in (Path(model), MODELS / model):
        if path.is_file():
            return str(path.resolve())
    return model


def load_checkpoint(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False)


def training_finished(last):
    """resume 불가 = 끝난 학습. ultralytics 는 끝나면 last.pt 를 epoch=-1 로 정리하고, 정리 전에 끊겨도
    마지막 epoch 까지 저장됐으면 resume 이 'nothing to resume' 으로 실패한다."""
    ckpt = load_checkpoint(last)
    epoch = ckpt.get('epoch', -1)
    return epoch == -1 or epoch + 1 >= (ckpt.get('train_args') or {}).get('epochs', math.inf)


def resolved_args(weights):
    """체크포인트 train_args: optimizer=auto·batch=-1 이 실제로 무엇이 됐는지 (args.yaml 은 결정 전 값)."""
    args = load_checkpoint(weights).get('train_args') or {}
    return {key: args.get(key) for key in ('optimizer', 'lr0', 'batch', 'cache')}  # auto 는 momentum 을 args 에 안 남김


def train_run(YOLO, run_dir, weights, train_args):
    """DONE 이면 건너뛰고, 끝나지 않은 last.pt 가 있으면 이어서, 없으면 처음부터 학습."""
    done, last = run_dir / 'DONE', run_dir / 'weights' / 'last.pt'
    if done.is_file():
        print('DONE', run_dir.name)
        return
    if last.is_file() and not training_finished(last):
        print('RESUME', last)
        YOLO(str(last)).train(resume=True)
    elif last.is_file():
        print('FINISHED (DONE 표식만 없음)', run_dir.name)
    else:
        print('START', run_dir.name, weights)
        YOLO(str(weights)).train(project=str(run_dir.parent), name=run_dir.name, exist_ok=True, **train_args)
    done.write_text('ok\n', encoding='utf-8')


def evaluate_test(YOLO, args, prefix, weights, data_yaml):
    """test 를 한 번 평가: 표준(predict 기본 = NMS 경로), NMS-free 헤드가 있으면 end-to-end(nms=False), TTA 는
    ultralytics 가 실제로 적용할 때만. ultralytics 8.4 의 TTA 는 정확히 Detect 헤드 + NMS 경로에서만 다중 스케일이고
    아니면 경고 후 단일 스케일로 돌아가 같은 숫자를 다시 보고하게 된다. 가중치는 models/ 로 복사."""
    from ultralytics.nn.modules import Detect

    head = YOLO(str(weights)).model.model[-1]
    evals = {'test': {}}
    if getattr(head, 'one2one_cv2', None) is not None:  # YOLO26 등 one-to-one(NMS-free) 헤드
        evals['test_e2e'] = {'nms': False}
    tta_note = None if type(head) is Detect else f'{type(head).__name__} 헤드는 augment=True 를 지원하지 않아 생략'
    if tta_note is None:
        evals['test_tta'] = {'augment': True}
    tests = {}
    for key, extra in evals.items():  # 평가마다 새로 불러온다 (val 이 헤드 선택·fuse 를 모델에 직접 적용함)
        metrics = YOLO(str(weights)).val(data=str(data_yaml), split='test', imgsz=args.imgsz, device=0,
                                         workers=args.workers, project=str(RUNS), name=f'{prefix}_{key}',
                                         exist_ok=True, plots=True, **extra)
        tests[key] = det_metrics(metrics)
    if 'test_tta' in tests and tests['test_tta']['overall'] == tests['test']['overall']:
        tests.pop('test_tta')
        tta_note = 'TTA 결과가 표준과 똑같아 적용되지 않은 것으로 보고 제외'
    MODELS.mkdir(exist_ok=True)
    target = MODELS / f'{prefix}_final.pt'
    shutil.copy2(weights, target)
    return {'weights': rel(target), 'tta_note': tta_note, **tests}


def train_final(YOLO, args, prefix, best_fold, final, runtime, final_args):
    """가장 좋은 fold 의 best.pt 를 train+val 전체로 미세조정하고, 이때만 test 를 평가한다."""
    run_dir = RUNS / f'{prefix}_final'
    train_run(YOLO, run_dir, best_fold['weights'],
              dict(data=str(final['yaml']), epochs=args.final_epochs, **runtime, **final_args))
    last = run_dir / 'weights' / 'last.pt'  # val=False 라 best.pt 가 아닌 last.pt 를 쓴다 (노트북과 같음)
    assert last.is_file(), last
    return {'init_fold': best_fold['fold'], 'init_weights': rel(best_fold['weights']), 'run': rel(run_dir),
            'resolved': resolved_args(last), **evaluate_test(YOLO, args, prefix, last, final['yaml'])}


def main(args):
    assert args.folds >= 1, '--folds 는 1(단일 학습) 이상'
    assert re.fullmatch(r'[\w.-]+', args.name), f'--name 은 파일 이름에 쓸 수 있는 문자만: {args.name!r}'
    prefix = f'marine_waste_{args.name}'
    single = args.folds == 1
    settings = run_settings(args)
    data_root = Path(args.data_root).resolve()
    group_csv = find_group_csv(data_root, args.groups)
    records = load_records(data_root, group_csv)
    config = {'folds': args.folds, 'model': args.model, 'imgsz': args.imgsz, 'batch': args.batch,
              'epochs': args.epochs, 'optimizer': settings['cv_args']['optimizer'],
              **({'hyp': sorted(args.hyp)} if args.hyp else {}),
              'oversample_cap': settings['oversample_cap']}
    started = (any(RUNS.glob(f'{prefix}_cv_fold*/weights/last.pt'))
               or any((RUNS / f'{prefix}_{part}' / 'weights' / 'last.pt').is_file() for part in ('final', 'single')))
    runs, final, overlap = prepare_splits(records, args.folds, RUNS / f'{prefix}_splits', data_root, config, started,
                                          settings['oversample_cap'], args.allow_group_overlap)
    data = {'root': rel(data_root), 'groups_csv': rel(group_csv), 'splits': split_counts(records),
            'group_overlap': overlap}
    print('DATA', json.dumps({split: data['splits'][split]['images'] for split in SPLITS}), 'overlap', json.dumps(overlap))

    YOLO, versions = load_ultralytics()
    weights = resolve_model(args.model)
    RUNS.mkdir(exist_ok=True)
    os.chdir(RUNS)  # ultralytics 는 yolo*.pt·AMP 점검용 가중치를 현재 폴더에 내려받는다 → 저장소 루트 대신 runs/
    runtime = dict(imgsz=args.imgsz, batch=args.batch, device=0, workers=args.workers)
    for run in runs:
        run_dir = RUNS / (f'{prefix}_single' if single else f'{prefix}_cv_fold{run["fold"]}')
        seed = SEED + (0 if single else run['fold'])
        train_run(YOLO, run_dir, weights, dict(data=str(run['yaml']), epochs=args.epochs, seed=seed, **runtime,
                                               **settings['cv_args']))
        best = run_dir / 'weights' / 'best.pt'
        assert best.is_file() and (run_dir / 'results.csv').is_file(), run_dir
        run.update(best_epoch_metrics(run_dir / 'results.csv'), weights=best, resolved=resolved_args(best))
        print('RUN', json.dumps({key: run[key] for key in ('fold', 'best_epoch', *METRICS, 'resolved')}))

    cv, result = None, None
    if single:
        if not args.skip_final:
            result = {'init_fold': 'single', 'init_weights': rel(runs[0]['weights']), 'run': rel(run_dir),
                      'resolved': runs[0]['resolved'],
                      **evaluate_test(YOLO, args, prefix, runs[0]['weights'], runs[0]['yaml'])}
    else:
        cv = summarize_cv(runs)
        print('CV mean', json.dumps(cv['mean']), 'std', json.dumps(cv['std']), 'best fold', cv['best_fold'])
        if not args.skip_final:
            result = train_final(YOLO, args, prefix, runs[cv['best_fold']], final, runtime, settings['final_args'])
    report = build_report(args, settings, data, runs, cv, final, result, versions)
    for path in write_reports(report, RUNS):
        print('WROTE', rel(path))
    if result:
        print(json.dumps({key: result[key]['overall'] for key in EVAL_LABELS if result.get(key)}, indent=2))
        if result['tta_note']:
            print('TTA:', result['tta_note'])
        print('\n대시보드 갱신 (저장소 루트에서):\n  ' + report['dashboard_command'])


# ---------------------------------------------------------------- self-test

def self_test():
    """합성 데이터로 순수 로직 점검: 그룹 fold 배정·과표본·목록/yaml·분할 보호·누수 판정·results.csv·보고서(두 모드)."""
    import random
    from types import SimpleNamespace

    rng = random.Random(7)
    read = lambda path: path.read_text(encoding='utf-8').splitlines()
    with tempfile.TemporaryDirectory(prefix='marine waste 해양 ') as tmp:  # 공백·한글 경로도 점검
        tmp = Path(tmp)
        data_root = tmp / 'colab_detection'
        for split in SPLITS:
            (data_root / 'images' / split).mkdir(parents=True)
            (data_root / 'labels' / split).mkdir(parents=True)
        rows = []
        for g in range(150):
            split = 'test' if g % 7 == 0 else 'val' if g % 7 == 1 else 'train'
            group = hashlib.sha256(f'syn:{g}'.encode()).hexdigest()[:16]
            for i in range(rng.randint(1, 9)):
                boxes = [] if g % 10 == 3 else rng.choices(range(NC), weights=[40, 25, 15, 10, 8, 6, 5, 4, 3, 2, 2],
                                                           k=rng.randint(1, 4))
                (data_root / 'images' / split / f'syn_{g}_{i}.jpg').write_bytes(b'')
                (data_root / 'labels' / split / f'syn_{g}_{i}.txt').write_text(
                    ''.join(f'{c} 0.5 0.5 0.1 0.1\n' for c in boxes), encoding='utf-8')
                rows.append({'bundled_name': f'syn_{g}_{i}.jpg', 'split': split, 'group': group})
        (data_root / 'images' / 'train' / 'syn_1_0.npy').write_bytes(b'')  # cache='disk' 산출물은 무시돼야 함
        names = '\n'.join(f'  {index}: {name}' for index, name in enumerate(NAMES))
        (data_root / 'dataset.yaml').write_text(f'path: /x\ntrain: images/train\nval: images/val\ntest: images/test\n'
                                                f'names:\n{names}\n', encoding='utf-8')
        with (data_root / 'groups.csv').open('w', newline='', encoding='utf-8-sig') as file:
            writer = csv.DictWriter(file, fieldnames=['bundled_name', 'split', 'group'])
            writer.writeheader()
            writer.writerows(rows)

        assert find_group_csv(data_root) == (data_root / 'groups.csv').resolve()
        records = load_records(data_root, find_group_csv(data_root))
        test = [row for row in records if row['split'] == 'test']
        pool = [row for row in records if row['split'] != 'test']
        stray = data_root / 'images' / 'val' / 'stray.jpg'
        stray.write_bytes(b'')
        _expect_assert(lambda: load_records(data_root, data_root / 'groups.csv'), '그룹 CSV 에 없는 이미지')
        stray.unlink()

        # 1) 그룹 fold 배정: 결정적, 그룹 단위 분할, 모든 클래스·음성이 각 fold 에, 크기 균형
        fold_groups = assign_folds(pool, 3)
        assert fold_groups == assign_folds(pool, 3), 'fold 배정이 결정적이지 않음'
        pool_groups = {row['group'] for row in pool}
        assert sum(map(len, fold_groups)) == len(pool_groups) and set().union(*fold_groups) == pool_groups
        sizes = [sum(row['group'] in groups for row in pool) for groups in fold_groups]
        assert max(sizes) <= 1.15 * min(sizes), f'fold 크기 불균형: {sizes}'
        for groups in fold_groups:
            rows_in = [row for row in pool if row['group'] in groups]
            assert {c for row in rows_in for c in row['classes']} == set(range(NC))
            assert any(not row['classes'] for row in rows_in), 'hard negative 가 없는 fold'
        k5 = assign_folds(pool, 5)
        assert sum(map(len, k5)) == len(pool_groups) and set().union(*k5) == pool_groups

        # 2) 과표본 손계산: 빈도 c0=9, c1=1, c2=4 → 중앙값 4 → c1 포함 이미지 ceil(sqrt(4/1))=2회
        fake = lambda classes_list: [{'classes': classes, 'image_path': Path(f'/x/{index}.jpg')}
                                     for index, classes in enumerate(classes_list)]
        paths, repeats = oversampled_paths(fake([[0, 1]] + [[0]] * 8 + [[2]] * 4 + [[]]))
        assert repeats == [2] + [1] * 13 and len(paths) == 15 and paths[:2] == ['/x/0.jpg'] * 2, repeats
        _, repeats = oversampled_paths(fake([[0]] * 100 + [[1]] + [[2]] * 50))  # sqrt(50/1) → 8 → cap 3
        assert repeats == [1] * 100 + [3] + [1] * 50, repeats[100]
        _, repeats = oversampled_paths(fake([[0]] * 3 + [[1]]))  # 짝수 개 중앙값 (1+3)/2=2 → ceil(sqrt 2)=2
        assert repeats == [1, 1, 1, 2], repeats
        info = write_train_list(tmp / 'nocap.txt', fake([[0]] * 100 + [[1]] + [[2]] * 50), cap=1)
        assert info == {'oversampled': 151, 'repeat_max': 1, 'repeat_hist_cap3': {'1': 150, '3': 1}}, info

        # 3) 목록·yaml: fold 간 val 이 겹치지 않고 합치면 train+val 전체, test 는 어디에도 없음
        split_dir = tmp / 'runs' / 'marine_waste_selftest_splits'
        config = {'folds': 3, 'model': DEFAULT_MODEL, 'imgsz': 960, 'batch': -1, 'epochs': 45}
        folds, final, overlap = prepare_splits(records, 3, split_dir, data_root, config)
        assert overlap == {'val_in_train_groups': 0, 'test_in_train_val_groups': 0}
        group_of = {row['image_path'].as_posix(): row['group'] for row in records}
        test_paths = set(read(split_dir / 'test.txt'))
        pool_paths = {row['image_path'].as_posix() for row in pool}
        assert test_paths == {row['image_path'].as_posix() for row in test}
        val_union = []
        for fold in folds:
            train, val = read(split_dir / f'fold{fold["fold"]}_train.txt'), read(split_dir / f'fold{fold["fold"]}_val.txt')
            assert {group_of[p] for p in train}.isdisjoint({group_of[p] for p in val}), '그룹 누수'
            assert test_paths.isdisjoint(set(train) | set(val)), 'test 누수'
            assert len(train) == fold['oversampled'] > len(set(train)) == fold['train_images']
            assert max(Counter(train).values()) <= OVERSAMPLE_CAP
            val_union += val
        assert sorted(val_union) == sorted(pool_paths), 'val 합이 train+val 과 다름'
        all_lines = read(split_dir / 'all_train_val.txt')
        assert set(all_lines) == pool_paths and len(all_lines) == final['oversampled']
        for yaml_path in [fold['yaml'] for fold in folds] + [final['yaml']]:
            values = dict(line.split(': ', 1) for line in read(yaml_path) if line.startswith(('path', 'train', 'val',
                                                                                             'test')))
            values = {key: json.loads(value) for key, value in values.items()}  # 따옴표 처리 확인
            assert values['path'] == data_root.as_posix() and values['test'] == (split_dir / 'test.txt').as_posix()
            try:
                import yaml
            except ImportError:
                continue
            parsed = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
            assert {key: parsed[key] for key in values} == values and parsed['names'] == dict(enumerate(NAMES))
        assert json.loads(read(final['yaml'])[2].split(': ', 1)[1]).endswith('/fold0_val.txt')

        # 4) 분할 보호: 학습 시작 후 데이터·설정이 바뀌면 중단, 시작 전이면 새로 씀
        prepare_splits(records, 3, split_dir, data_root, config, started=True)
        for changed_records, changed_config in (([{**records[0], 'group': 'moved'}] + records[1:], config),
                                                (records, {**config, 'imgsz': 640})):
            _expect_assert(lambda: prepare_splits(changed_records, 3, split_dir, data_root, changed_config, started=True),
                         '새 --name')
        prepare_splits(records, 3, split_dir, data_root, {**config, 'imgsz': 640}, started=False)
        prepare_splits(records, 3, split_dir, data_root, config, started=False)

        # 5) 단일 학습(--folds 1): train/val/test 목록이 split 그대로, cap=1 이면 반복 없음
        single_dir = tmp / 'runs' / 'marine_waste_single_splits'
        single_config = {**config, 'folds': 1}
        for cap in (OVERSAMPLE_CAP, 1):
            runs, no_final, _ = prepare_splits(records, 1, single_dir, data_root, single_config, cap=cap)
            listed = read(single_dir / 'train.txt')
            assert no_final is None and runs[0]['yaml'].name == 'single.yaml' and runs[0]['fold'] == 'single'
            assert set(listed) == {row['image_path'].as_posix() for row in records if row['split'] == 'train'}
            assert (len(listed) == len(set(listed))) == (cap == 1) and runs[0]['repeat_hist_cap3']['2'] > 0
            assert set(read(single_dir / 'val.txt')) == {r['image_path'].as_posix() for r in records if r['split'] == 'val'}
            assert json.loads(read(runs[0]['yaml'])[2].split(': ', 1)[1]).endswith('/val.txt')

        # 6) 누수 판정: val 이 train 그룹을 공유하면 단일 학습은 중단 (--allow-group-overlap 이면 기록만),
        #    test 가 train+val 그룹을 공유하면 두 모드 모두 중단
        a_train_group = next(row['group'] for row in records if row['split'] == 'train')
        val_leak = [{**row, 'group': a_train_group} if row['split'] == 'val' and i % 2 else row
                    for i, row in enumerate(records)]
        _expect_assert(lambda: prepare_splits(val_leak, 1, tmp / 'leak1', data_root, single_config), 'allow-group-overlap')
        _, _, leak = prepare_splits(val_leak, 1, tmp / 'leak1', data_root, single_config, allow_overlap=True)
        assert leak['val_in_train_groups'] > 0 and leak['test_in_train_val_groups'] == 0, leak
        test_leak = [{**row, 'group': a_train_group} if row['split'] == 'test' else row for row in records]
        _expect_assert(lambda: prepare_splits(test_leak, 3, tmp / 'leak3', data_root, config), 'allow-group-overlap')
        assert prepare_splits(test_leak, 3, tmp / 'leak3', data_root, config, allow_overlap=True)[2]['test_in_train_val_groups'] == len(test)

        # 7) 모드별 기본값
        ns = lambda **kw: SimpleNamespace(**{'folds': 3, 'cache': None, 'optimizer': None, 'no_oversample': False, **kw})
        s1, s3 = run_settings(ns(folds=1)), run_settings(ns())
        assert (s1['cv_args']['cache'], s1['cv_args']['optimizer'], s1['final_args'], s1['mode']) == (False, 'auto', None, 'single')
        assert (s3['cv_args']['cache'], s3['cv_args']['optimizer'], s3['final_args']['cache'], s3['mode']) == ('disk', 'AdamW', 'disk', '3-fold')
        assert run_settings(ns(optimizer='MuSGD', cache='ram'))['cv_args'] == {**CV_ARGS, 'optimizer': 'MuSGD', 'lr0': 0.01, 'cache': 'ram'}
        assert run_settings(ns(no_oversample=True))['oversample_cap'] == 1

        # 8) results.csv: 새 형식(epoch 1부터)과 옛 형식(열 이름 공백, epoch 0부터), 동률이면 앞 epoch
        scores = [0.1, 0.3, 0.3, 0.2, 0.25]
        for name, header, first in (('new.csv', '{}', 1), ('old.csv', '{:>24}', 0)):
            columns = ['epoch', 'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)']
            lines = [','.join(header.format(column) for column in columns)]
            lines += [f'{first + i},0.{i + 5},0.{i + 4},{score + 0.2:.2f},{score}' for i, score in enumerate(scores)]
            (tmp / name).write_text('\n'.join(lines) + '\n', encoding='utf-8')
            best = best_epoch_metrics(tmp / name)
            assert (best['best_epoch'], best['epochs_run'], best['mAP50-95'], best['precision']) == (2, 5, 0.3, 0.6), best

        # 9) 지표 변환·보고서 (DetMetrics 흉내) — K-fold 와 단일 학습
        box = SimpleNamespace(mp=0.8, mr=0.7, map50=0.75, map=0.5,
                              class_result=lambda index: [(0.9, 0.8, 0.85, 0.6), (0.7, 0.6, 0.65, 0.4)][index])
        test_metrics = det_metrics(SimpleNamespace(box=box, ap_class_index=[0, 2], names=dict(enumerate(NAMES)),
                                                   speed={'preprocess': 1.0, 'inference': 12.345, 'postprocess': 2.0}))
        assert test_metrics['per_class']['PET_Bottle']['mAP50-95'] == 0.4 and 'Rope' not in test_metrics['per_class']
        resolved = {'optimizer': 'MuSGD', 'lr0': 0.01, 'momentum': 0.9, 'batch': 12, 'cache': False}
        for fold, score in zip(folds, (0.40, 0.50, 0.45)):
            fold.update(best_epoch=10, epochs_run=20, precision=0.7, recall=0.6, mAP50=score + 0.2, **{'mAP50-95': score},
                        weights=tmp / 'runs' / f'fold{fold["fold"]}' / 'best.pt', resolved=resolved)
        cv = summarize_cv(folds)
        assert cv['best_fold'] == 1 and abs(cv['mean']['mAP50-95'] - 0.45) < 1e-12 and abs(cv['std']['mAP50-95'] - 0.05) < 1e-12
        args = SimpleNamespace(name='selftest', model=DEFAULT_MODEL, imgsz=960, batch=-1, epochs=45, final_epochs=20,
                               folds=3, workers=8)
        versions = {'python': platform.python_version(), 'ultralytics': '0', 'torch': '0', 'cuda': '0', 'gpu': '없음'}
        data = {'root': rel(data_root), 'groups_csv': rel(data_root / 'groups.csv'), 'splits': split_counts(records),
                'group_overlap': overlap}
        result = {'init_fold': 1, 'init_weights': 'runs/fold1/best.pt', 'run': 'runs/final', 'resolved': resolved,
                  'weights': 'models/marine_waste_selftest_final.pt', 'tta_note': None, 'test': test_metrics,
                  'test_tta': test_metrics}
        for out, final_result in ((tmp / 'full', result), (tmp / 'cv_only', None)):
            report = build_report(args, s3, data, folds, cv, final, final_result, versions)
            metrics_path, card_path = write_reports(report, out)
            saved, card = json.loads(metrics_path.read_text(encoding='utf-8')), card_path.read_text(encoding='utf-8')
            assert saved['cv']['best_fold'] == 1 and '0.450 ± 0.050' in card and '| Rope |' in card
            assert (saved['final'] is None) == (final_result is None) and ('--skip-final' in card) == (final_result is None)
            assert '누수 경고' not in card and 'final_args' in saved['config']
        assert ('python scripts/predict_to_schema.py --weights models/marine_waste_selftest_final.pt '
                '--model-version MarineWaste-SELFTEST-Final --imgsz 960') in (tmp / 'full' / 'selftest_model_card.md').read_text(encoding='utf-8')

        runs[0].update(best_epoch=7, epochs_run=9, precision=0.6, recall=0.5, mAP50=0.55, **{'mAP50-95': 0.33},
                       weights=tmp / 'runs' / 'single' / 'best.pt', resolved=resolved)
        single_args = SimpleNamespace(**{**vars(args), 'name': 'single1', 'folds': 1})
        single_result = {'init_fold': 'single', 'init_weights': 'runs/single/best.pt', 'run': 'runs/single',
                         'resolved': resolved, 'weights': 'models/marine_waste_single1_final.pt',
                         'tta_note': 'TTA 결과가 표준과 똑같아 적용되지 않은 것으로 보고 제외',
                         'test': test_metrics, 'test_e2e': test_metrics}
        report = build_report(single_args, s1, {**data, 'group_overlap': leak}, runs, None, None, single_result, versions)
        _, card_path = write_reports(report, tmp / 'single')
        card = card_path.read_text(encoding='utf-8')
        assert '단일 학습' in card and '평균 ± 표준편차' not in card and '누수 경고' in card and '최종 (fold' not in card
        assert 'end-to-end (NMS-free 헤드, nms=False)' in card and 'E2E mAP50-95' in card and 'TTA:' in card
        assert 'TTA (NMS' not in card and report['config']['final_epochs'] is None
        assert '실제 12' in card and 'MuSGD' in card

    heavy = {'torch', 'ultralytics', 'numpy', 'pandas'} & set(sys.modules)
    assert not heavy, f'self-test 가 무거운 모듈을 불러옴: {heavy}'
    print(f'SELF-TEST OK: 합성 {len(records)}장 (test {len(test)}), fold 크기 {sizes}, '
          f'과표본 {[fold["oversampled"] for fold in folds]}, 그룹 {len(pool_groups)}, 단일 학습·누수 판정 포함')


def _expect_assert(call, text):
    """call 이 text 를 담은 AssertionError 를 내야 한다 (아무 일 없으면 실패, 다른 예외는 그대로 올라감)."""
    try:
        call()
    except AssertionError as error:
        assert text in str(error), error
        return
    raise RuntimeError(f'막지 못함: {text}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--model', default=DEFAULT_MODEL, help='시작 가중치: 경로, models/<이름>, 또는 ultralytics 모델 이름')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--batch', type=int, default=-1, help='-1 = autobatch')
    parser.add_argument('--epochs', type=int, default=45, help='fold(또는 단일 학습) 최대 epoch (patience 10)')
    parser.add_argument('--final-epochs', type=int, default=20, help='K-fold 모드의 train+val 전체 미세조정 epoch')
    parser.add_argument('--folds', type=int, default=3, help='1 = 단일 학습 (train→val, test 1회)')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--optimizer', choices=OPTIMIZERS,
                        help='기본: K-fold 는 AdamW(lr0 0.001, 노트북), 단일 학습은 auto (ultralytics 가 MuSGD/AdamW 와 lr0 결정)')
    parser.add_argument('--hyp', action='append', metavar='KEY=VALUE',
                        help='ultralytics 학습 인자 덮어쓰기 (여러 번 가능). 예: --hyp lr0=0.0015 --hyp mixup=0.0')
    parser.add_argument('--cache', choices=['disk', 'ram', 'none'],
                        help='기본: K-fold 는 disk(노트북), 단일 학습은 none (disk 는 원본 해상도 .npy 라 대용량에 부적합)')
    parser.add_argument('--no-oversample', action='store_true', help='희귀 클래스 반복 없이 학습 목록을 한 번씩만')
    parser.add_argument('--allow-group-overlap', action='store_true',
                        help='val/test 가 학습과 촬영 그룹을 공유해도 진행 (모델 카드에 누수 경고)')
    parser.add_argument('--name', default='v4',
                        help='실행 접두어 → runs/marine_waste_<name>_*, runs/<name>_metrics.json, models/marine_waste_<name>_final.pt')
    parser.add_argument('--data-root', default=str(DATA_ROOT), help='images/{split}, labels/{split}, dataset.yaml 이 있는 폴더')
    parser.add_argument('--groups', help='그룹 CSV (bundled_name, split, group). 기본: <data-root>/groups.csv → '
                                         'data/processed/marine_waste_v3_groups.csv → 저장소 루트')
    parser.add_argument('--skip-final', action='store_true', help='학습까지만 (K-fold 최종 미세조정과 test 평가 생략)')
    parser.add_argument('--self-test', action='store_true', help='GPU·데이터·ultralytics 없이 순수 로직 점검')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        main(args)
