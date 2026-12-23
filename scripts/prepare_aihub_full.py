"""AI Hub 해안 오염물질 전체 데이터 → train_local.py 가 읽는 YOLO 탐지 데이터셋.

라벨·이미지 zip 을 data/aihub/extracted/ 에 풀고 (끝난 zip 은 건너뛰고, 받는 중인 zip 은 다음 실행으로 미룸)
Bbox 라벨을 YOLO txt 로 바꿔 data/processed/aihub_full/ 에 images/{split}(링크)·labels/{split}·dataset.yaml·
groups.csv·report.json 을 만든다. 이미지가 아직 없는 라벨은 세기만 하고 건너뛰므로 zip 이 더 도착하면 같은
명령을 다시 실행한다. split 은 라벨 전체로 정하므로 이미지 도착 순서와 무관하게 같다.

분할 (--split)
  official: 공식 Training → train, 공식 Validation → 촬영 그룹(층·날짜·기체) 단위 val/test 반반.
            공식 두 분할은 같은 촬영 그룹과 같은 시각의 타일을 공유한다 → report.json 의 leakage.
  grouped : Training+Validation 을 촬영 그룹 단위로 train/val/test 8:1:1 로 다시 나눈다 (그룹 누수 없음).

사용법
  python scripts/prepare_aihub_full.py
  python scripts/prepare_aihub_full.py --split grouped
  python scripts/prepare_aihub_full.py --subset 20000      # train 만 약 2만 장 → data/processed/aihub_subset_20000/
  python scripts/prepare_aihub_full.py --self-test
"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from train_local import NAMES, NC, OVERSAMPLE_CAP, SPLITS, oversampled_paths

ROOT = Path(__file__).resolve().parents[1]
AIHUB = ROOT / 'data' / 'aihub'
RAW = AIHUB / '123.해안_오염물질_데이터' / '01.데이터'
EXTRACTED = AIHUB / 'extracted'
PROCESSED = ROOT / 'data' / 'processed'
CLASS_ID = {name: index for index, name in enumerate(NAMES)}
ZIP_NAME = re.compile(r'([TV])([LS])_(부유쓰레기|해안쓰레기)\((Bbox|Polygon)\)\.zip')
STRATUM = {'부유쓰레기': 'floating', '해안쓰레기': 'coastal'}
TARGETS = {'official': {'val': 0.5, 'test': 0.5}, 'grouped': {'train': 0.8, 'val': 0.1, 'test': 0.1}}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
SETTLE_SECONDS = 120  # 이 시간 안에 바뀐 zip 은 아직 쓰는 중으로 본다 (aihubshell 은 조각을 cat 으로 합친다)
SEED = 2026


# ---------------------------------------------------------------- zip 찾기·풀기

def find_zips(raw):
    """raw 아래 AI Hub zip → {이름: 정보}. 'TL_해안쓰레기(Bbox).zip' = 라벨·공식 Training·해안·Bbox."""
    zips = {}
    for path in sorted(raw.rglob('*.zip')):
        match = ZIP_NAME.fullmatch(path.name)
        if match:
            tv, ls, stratum, annotation = match.groups()
            zips[path.name] = {'path': path, 'kind': 'label' if ls == 'L' else 'image',
                               'official': 'train' if tv == 'T' else 'eval', 'stratum': STRATUM[stratum],
                               'annotation': annotation}
    return zips


def zip_ready(path, settle=SETTLE_SECONDS):
    """받는 중이면 False: .part 조각이 남았거나, 최근에 바뀌었거나, 끝의 중앙 디렉터리를 못 읽는 경우."""
    if any(path.parent.glob(glob.escape(path.name) + '.part*')):
        return False
    if time.time() - path.stat().st_mtime < settle:
        return False
    try:
        with zipfile.ZipFile(path):
            return True
    except zipfile.BadZipFile:
        return False


def extract(zip_path, out_root):
    """zip → out_root/<zip 이름>/. 다 풀면 .done(크기·mtime) 표식, 중단되면 다음 실행에서 남은 파일만 푼다."""
    target = out_root / zip_path.stem
    stat = zip_path.stat()
    stamp = f'{stat.st_size} {stat.st_mtime_ns}'
    done = target / '.done'
    if done.is_file() and done.read_text(encoding='utf-8').strip() == stamp:
        return target, 0
    written = 0
    started = time.time()
    with zipfile.ZipFile(zip_path) as bundle:
        for info in bundle.infolist():
            if info.is_dir():
                continue
            assert not info.filename.startswith('/') and '..' not in Path(info.filename).parts, info.filename
            path = target / info.filename
            if path.is_file() and path.stat().st_size == info.file_size:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + '.partial')
            with bundle.open(info) as source, partial.open('wb') as sink:
                shutil.copyfileobj(source, sink, 1 << 20)
            partial.replace(path)
            written += 1
    done.write_text(stamp + '\n', encoding='utf-8')
    print(f'EXTRACTED {zip_path.name}: {written} files, {time.time() - started:.0f}s')
    return target, written


# ---------------------------------------------------------------- 라벨

def convert(data, fixes):
    """labelme Bbox → YOLO 줄. 뒤집힌 좌표는 바로잡고 이미지 밖은 잘라내며, 1px 미만·11종 밖·사각형 아닌 것은 버린다."""
    width, height = data['imageWidth'], data['imageHeight']
    lines, boxes = [], []
    for shape in data.get('shapes') or []:
        label, points = shape.get('label'), shape.get('points') or []
        if label not in CLASS_ID:
            fixes[f'unknown_label:{label}'] += 1
            continue
        if shape.get('shape_type') != 'rectangle' or len(points) != 2:
            fixes['not_rectangle'] += 1
            continue
        (ax, ay), (bx, by) = points
        x1, x2, y1, y2 = min(ax, bx), max(ax, bx), min(ay, by), max(ay, by)
        fixes['reversed'] += ax > bx or ay > by
        cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
        fixes['clipped'] += (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2)
        if cx2 - cx1 < 1 or cy2 - cy1 < 1:
            fixes['degenerate'] += 1
            continue
        boxes.append(CLASS_ID[label])
        lines.append(f'{CLASS_ID[label]} {(cx1 + cx2) / 2 / width:.6f} {(cy1 + cy2) / 2 / height:.6f} '
                     f'{(cx2 - cx1) / width:.6f} {(cy2 - cy1) / height:.6f}')
    return lines, boxes


def load_labels(label_dir, info, stats):
    """풀어 둔 Bbox 라벨 JSON → 레코드. 깨진 JSON 은 세고 건너뛰며, 도형은 있는데 쓸 박스가 없으면 제외한다
    (빈 라벨로 두면 물체가 있는 이미지를 배경으로 학습하게 됨). 도형이 아예 없는 이미지는 음성으로 남긴다."""
    records = []
    for path in sorted(label_dir.rglob('*.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
        except (ValueError, UnicodeDecodeError) as error:
            stats['parse_errors'].append(f'{label_dir.name}/{path.relative_to(label_dir)}: {error}'[:200])
            continue
        lines, boxes = convert(data, stats['shape_fixes'])
        if data.get('shapes') and not lines:
            stats['no_valid_box'] += 1
            continue
        stratum = info['stratum']
        records.append({
            'stem': path.stem, 'stratum': stratum, 'official': info['official'],
            'date': data.get('date'), 'time': data.get('time'), 'device': data.get('device'),
            'gtype': data.get('gtype'), 'altitude': data.get('altitude'),
            'size': (data['imageWidth'], data['imageHeight']), 'lines': lines, 'boxes': boxes,
            'classes': sorted(set(boxes)),
            # 같은 시각의 타일끼리도 gtype 이 다른 경우가 있어 gtype 은 그룹 키에서 뺀다
            'group': f'{stratum}|{data.get("date")}|{data.get("device")}',
        })
    return records


def polygon_summary(label_dir):
    """Polygon 라벨(이후 분할 모델용) 스키마·개수 요약."""
    files, errors, labels, shape_types, sizes, keys = 0, 0, Counter(), Counter(), Counter(), Counter()
    for path in sorted(label_dir.rglob('*.json')):
        files += 1
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
        except (ValueError, UnicodeDecodeError):
            errors += 1
            continue
        keys[','.join(sorted(data))] += 1
        sizes[f'{data.get("imageWidth")}x{data.get("imageHeight")}'] += 1
        for shape in data.get('shapes') or []:
            labels[shape.get('label')] += 1
            shape_types[shape.get('shape_type')] += 1
    return {'files': files, 'parse_errors': errors, 'labels': dict(labels.most_common()),
            'shape_types': dict(shape_types), 'sizes': dict(sizes.most_common(5)), 'json_keys': dict(keys.most_common(3))}


# ---------------------------------------------------------------- 분할

def assign_groups(records, targets, coverage=()):
    """촬영 그룹을 targets 비율에 맞춰 탐욕 배정 (특징 = 층별 클래스 이미지 수 + 이미지 수).

    전체 대비 비중이 큰 그룹부터 Σ(split 비중 − 목표)² 가 가장 작아지는 split 에 넣고, coverage 의 split 에
    빠진 클래스가 있으면 그 클래스를 가진 가장 작은 그룹을 (원래 split 의 클래스를 잃지 않는 한) 옮긴다.
    """
    groups = defaultdict(list)
    for row in records:
        groups[row['group']].append(row)
    strata = sorted({row['stratum'] for row in records})
    vectors, classes = {}, {}
    for group, rows in groups.items():
        vector = [0] * (len(strata) * (NC + 1))
        for row in rows:
            base = strata.index(row['stratum']) * (NC + 1)
            vector[base + NC] += 1
            for class_id in row['classes']:
                vector[base + class_id] += 1
        vectors[group], classes[group] = vector, {c for row in rows for c in row['classes']}
    total = [sum(column) for column in zip(*vectors.values())]
    active = [j for j, value in enumerate(total) if value]
    splits = list(targets)
    counts = {split: [0] * len(total) for split in splits}
    assignment = {}
    for group in sorted(groups, key=lambda g: (-max(vectors[g][j] / total[j] for j in active), g)):
        def cost(choice):
            return math.fsum(((counts[s][j] + (vectors[group][j] if s == choice else 0)) / total[j] - targets[s]) ** 2
                             for s in splits for j in active)
        choice = min(splits, key=lambda s: (cost(s), splits.index(s)))
        assignment[group] = choice
        counts[choice] = [c + v for c, v in zip(counts[choice], vectors[group])]

    present = lambda split, without=None: {c for g, s in assignment.items() if s == split and g != without
                                           for c in classes[g]}
    for _ in range(len(groups) + 1):
        missing = [(split, c) for split in coverage for c in range(NC) if c not in present(split)]
        if not missing:
            return assignment
        split, class_id = missing[0]
        candidates = [g for g, s in assignment.items() if s != split and class_id in classes[g]
                      and present(s, without=g) == present(s)]
        assert candidates, f'{NAMES[class_id]} 를 {split} 에 넣을 그룹이 없음 (누수 없이 불가)'
        assignment[min(candidates, key=lambda g: (len(groups[g]), g))] = split
    raise AssertionError('클래스 포함 조정이 수렴하지 않음')


def assign_splits(records, mode):
    """라벨 전체(이미지 유무와 무관)로 split 을 정한다 → 이미지가 늦게 도착해도 분할은 그대로."""
    pending = records
    if mode == 'official':
        for row in records:
            if row['official'] == 'train':
                row['split'] = 'train'
        pending = [row for row in records if row['official'] == 'eval']
    assignment = assign_groups(pending, TARGETS[mode], coverage=('val', 'test'))
    for row in pending:
        row['split'] = assignment[row['group']]


def leakage(records):
    """val·test 이미지 중 train 과 촬영 그룹 / 같은 층·기체·날짜·시각(같은 원본 사진의 타일로 보임)을 공유하는 수."""
    train_groups = {row['group'] for row in records if row['split'] == 'train'}
    stamp = lambda row: (row['stratum'], row['device'], row['date'], row['time'])
    train_stamps = {stamp(row) for row in records if row['split'] == 'train'}
    result = {}
    for split in ('val', 'test'):
        rows = [row for row in records if row['split'] == split]
        result[split] = {'images': len(rows), 'in_train_groups': sum(row['group'] in train_groups for row in rows),
                         'same_timestamp_as_train': sum(stamp(row) in train_stamps for row in rows)}
    groups = {split: {row['group'] for row in records if row['split'] == split} for split in ('val', 'test')}
    result['val_test_shared_groups'] = len(groups['val'] & groups['test'])
    return result


def split_summary(records):
    summary = {}
    for split in SPLITS:
        rows = [row for row in records if row['split'] == split]
        instances = Counter(c for row in rows for c in row['boxes'])
        images_with = Counter(c for row in rows for c in row['classes'])
        summary[split] = {'images': len(rows), 'groups': len({row['group'] for row in rows}),
                          'negatives': sum(not row['boxes'] for row in rows),
                          'strata': dict(Counter(row['stratum'] for row in rows)),
                          'instances': {name: instances[i] for i, name in enumerate(NAMES)},
                          'images_with': {name: images_with[i] for i, name in enumerate(NAMES)}}
    return summary


def subsample(records, n, seed=SEED):
    """train 만 약 n 장으로: 그룹별 크기 비례 할당(최소 1장), 그룹 안에서는 희귀 클래스 가중 무작위 (결정적).

    가중치 = 1 + sqrt(중앙 빈도 / 가장 희귀한 클래스 빈도), Efraimidis–Spirakis 키 u^(1/w) 상위 할당량만 고른다.
    """
    train = [row for row in records if row['split'] == 'train']
    if n >= len(train):
        return records
    frequency = Counter(c for row in train for c in row['classes'])
    reference = statistics.median(frequency.values())

    def key(row):
        weight = 1 + max((math.sqrt(reference / frequency[c]) for c in row['classes']), default=0)
        u = (int(hashlib.sha256(f'{seed}:{row["stem"]}'.encode()).hexdigest()[:12], 16) + 1) / (16 ** 12 + 1)
        return u ** (1 / weight)

    groups = defaultdict(list)
    for row in train:
        groups[row['group']].append(row)
    keep = set()
    for rows in groups.values():
        quota = max(1, round(n * len(rows) / len(train)))
        keep.update(row['stem'] for row in sorted(rows, key=key, reverse=True)[:quota])
    return [row for row in records if row['split'] != 'train' or row['stem'] in keep]


# ---------------------------------------------------------------- 이미지·데이터셋 쓰기

def jpeg_size(path):
    """JPEG SOF 헤더의 (width, height). JPEG 가 아니거나 못 읽으면 None."""
    with open(path, 'rb') as file:
        if file.read(2) != b'\xff\xd8':
            return None
        while True:
            marker = file.read(2)
            while len(marker) == 2 and marker[0] == 0xFF and marker[1] == 0xFF:
                marker = marker[1:] + file.read(1)
            if len(marker) < 2 or marker[0] != 0xFF:
                return None
            if marker[1] == 0x01 or 0xD0 <= marker[1] <= 0xD8:
                continue
            length = int.from_bytes(file.read(2), 'big')
            if marker[1] in SOF_MARKERS:
                data = file.read(5)
                return int.from_bytes(data[3:5], 'big'), int.from_bytes(data[1:3], 'big')
            file.seek(length - 2, 1)


def without_trailer(image, extracted):
    """JPEG 끝 표식(FFD9) 뒤에 덧붙은 데이터(삼성 휴대폰의 98바이트 'SEFT' 트레일러)를 잘라낸 사본 경로와 상태.

    ultralytics 는 마지막 2바이트가 FFD9 가 아니면 손상으로 보고 품질 100 으로 다시 인코딩한 파일로 링크를
    바꿔치기한다 (재인코딩·용량 증가·링크 깨짐). 사본은 extracted/_trimmed/ 에 한 번만 만들고 모든 데이터셋이 같이 쓴다.
    FFD9 가 아예 없으면(진짜 잘린 파일) 원본을 그대로 쓰고 'no_eoi' 로 센다."""
    with open(image, 'rb') as file:
        file.seek(-2, 2)
        if file.read() == b'\xff\xd9':
            return image, None
    trimmed = extracted / '_trimmed' / image.relative_to(extracted)
    if trimmed.is_file():
        return trimmed, 'trimmed'
    data = image.read_bytes()
    end = data.rfind(b'\xff\xd9')
    if end < 0:
        return image, 'no_eoi'
    trimmed.parent.mkdir(parents=True, exist_ok=True)
    partial = trimmed.with_name(trimmed.name + '.partial')
    partial.write_bytes(data[:end + 2])
    partial.replace(trimmed)
    return trimmed, 'trimmed'


def index_images(image_dirs):
    index = {}
    for directory in image_dirs:
        for path in directory.rglob('*'):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                assert index.setdefault(path.stem, path) == path, f'이미지 이름 중복: {path} / {index[path.stem]}'
    return index


def write_dataset(out, records, link):
    """images/{split}/<층>_<stem>.jpg 링크(심볼릭: 상대 경로, 하드: 같은 파일시스템)와 labels/{split}/*.txt.
    원하는 목록에 없는 옛 항목(.npy 캐시 포함)은 지운다."""
    wanted = {}
    for row in records:
        name = f'{row["stratum"]}_{row["stem"]}'
        row['bundled_name'] = name + row['image'].suffix
        wanted[(row['split'], name)] = row
    changed = Counter()
    for split in SPLITS:
        for sub in ('images', 'labels'):
            directory = out / sub / split
            directory.mkdir(parents=True, exist_ok=True)
            for path in directory.iterdir():
                if (split, path.stem) not in wanted or (sub == 'labels' and path.suffix != '.txt'):
                    path.unlink()
                    changed['removed'] += 1
    for (split, name), row in wanted.items():
        image = out / 'images' / split / row['bundled_name']
        if link == 'symlink':
            target = os.path.relpath(row['image'], image.parent)
            if not (image.is_symlink() and os.readlink(image) == target):
                image.unlink(missing_ok=True)
                image.symlink_to(target)
                changed['linked'] += 1
        elif not (image.exists() and os.path.samefile(image, row['image'])):
            image.unlink(missing_ok=True)
            os.link(row['image'], image)
            changed['linked'] += 1
        label = out / 'labels' / split / f'{name}.txt'
        text = ''.join(line + '\n' for line in row['lines'])
        if not label.is_file() or label.read_text(encoding='utf-8') != text:
            label.write_text(text, encoding='utf-8')
            changed['labels_written'] += 1
    with (out / 'groups.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=['bundled_name', 'split', 'group', 'official_split'])
        writer.writeheader()
        for row in sorted(records, key=lambda r: (r['split'], r['bundled_name'])):
            writer.writerow({'bundled_name': row['bundled_name'], 'split': row['split'], 'group': row['group'],
                             'official_split': row['official']})
    names = '\n'.join(f'  {index}: {name}' for index, name in enumerate(NAMES))
    (out / 'dataset.yaml').write_text(f'path: {json.dumps(out.as_posix(), ensure_ascii=False)}\ntrain: images/train\n'
                                      f'val: images/val\ntest: images/test\nnames:\n{names}\n', encoding='utf-8')
    return dict(changed)


def build(raw, extracted, processed, split='official', subset=0, link='symlink', seed=SEED, settle=SETTLE_SECONDS):
    """zip 풀기 → 라벨 변환 → 분할 → (subset) → 데이터셋 쓰기. (출력 폴더, report) 를 돌려준다."""
    zips = find_zips(raw)
    status, label_dirs, image_dirs, polygon = {}, {}, [], {}
    for name, info in zips.items():
        wanted = info['annotation'] == 'Bbox' or info['kind'] == 'label'  # Polygon 이미지는 아직 쓰지 않음
        if not zip_ready(info['path'], settle):
            status[name] = 'pending'
            continue
        if not wanted:
            status[name] = 'ready (not extracted)'
            continue
        directory, _ = extract(info['path'], extracted)
        status[name] = 'extracted'
        if info['kind'] == 'image':
            image_dirs.append(directory)
        elif info['annotation'] == 'Bbox':
            label_dirs[name] = (directory, info)
        else:
            polygon[name] = polygon_summary(directory)
    assert len(label_dirs) == 4, f'Bbox 라벨 zip 4개가 모두 있어야 분할이 고정됨: {sorted(label_dirs)}'

    stats = {'parse_errors': [], 'shape_fixes': Counter(), 'no_valid_box': 0}
    records = [row for directory, info in label_dirs.values() for row in load_labels(directory, info, stats)]
    stems = Counter(row['stem'] for row in records)
    assert all(count == 1 for count in stems.values()), f'라벨 이름 중복: {[s for s, c in stems.items() if c > 1][:5]}'
    assign_splits(records, split)
    label_summary, leaks = split_summary(records), leakage(records)
    train_labels = [{'classes': row['classes'], 'image_path': Path(row['stem'])}
                    for row in records if row['split'] == 'train']
    _, repeats = oversampled_paths(train_labels)

    index = index_images(image_dirs)
    available, missing, mismatch, tails = [], 0, [], Counter()
    for row in records:
        image = index.get(row['stem'])
        if image is None:
            missing += 1
            continue
        jpeg = image.suffix.lower() in ('.jpg', '.jpeg')
        size = jpeg_size(image) if jpeg else row['size']
        if size != row['size']:
            mismatch.append(f'{row["stem"]}: json {row["size"]} / image {size}')
            continue
        if jpeg:
            image, tail = without_trailer(image, extracted)
            if tail:
                tails[tail] += 1
        available.append({**row, 'image': image})
    if subset:
        available = subsample(available, subset, seed)
    out = processed / ((f'aihub_subset_{subset}' if subset else 'aihub_full') + ('' if split == 'official' else f'_{split}'))
    out.mkdir(parents=True, exist_ok=True)
    changed = write_dataset(out, available, link)
    report = {
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'split_mode': split, 'subset': subset, 'seed': seed, 'link': link, 'group_key': 'stratum|date|device',
        'zips': status,
        'labels': {'files': len(records) + len(stats['parse_errors']) + stats['no_valid_box'],
                   'records': len(records), 'parse_errors': stats['parse_errors'],
                   'no_valid_box_skipped': stats['no_valid_box'], 'shape_fixes': dict(stats['shape_fixes'])},
        'label_splits': label_summary,
        'leakage': leaks,
        'oversampling_cap3_train_labels': {'images': len(repeats), 'lines': sum(repeats),
                                           'repeat_hist': dict(sorted(Counter(repeats).items()))},
        'images': {'indexed': len(index), 'labels_without_image': missing, 'size_mismatch': len(mismatch),
                   'size_mismatch_examples': mismatch[:10], 'in_dataset': len(available),
                   'jpeg_trailer_trimmed': tails['trimmed'], 'jpeg_without_eoi': tails['no_eoi']},
        'dataset': split_summary(available),
        'dataset_changes': changed,
        'polygon_labels': polygon,
    }
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return out, report


def main(args):
    started = time.time()
    out, report = build(RAW, EXTRACTED, PROCESSED, args.split, args.subset, args.link, args.seed, args.settle)
    pending = [name for name, state in report['zips'].items() if state == 'pending']
    print(json.dumps({'labels': report['labels']['records'], 'images': report['images'],
                      'dataset': {s: report['dataset'][s]['images'] for s in SPLITS},
                      'label_splits': {s: report['label_splits'][s]['images'] for s in SPLITS},
                      'leakage': report['leakage'], 'pending_zips': pending}, ensure_ascii=False, indent=2))
    print(f'WROTE {out.relative_to(ROOT)} ({time.time() - started:.0f}s)')
    if pending:
        print('아직 받는 중인 zip 이 있음 → 도착 후 같은 명령을 다시 실행')


# ---------------------------------------------------------------- self-test

def fake_jpeg(width, height):
    """SOI + APP1 + SOF0 + EOI 만 있는 가짜 JPEG (jpeg_size 점검용)."""
    app1 = b'\xff\xe1' + (10).to_bytes(2, 'big') + b'Exif\0\0\0\0'
    sof0 = (b'\xff\xc0' + (17).to_bytes(2, 'big') + b'\x08' + height.to_bytes(2, 'big') + width.to_bytes(2, 'big')
            + b'\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01')
    return b'\xff\xd8' + app1 + sof0 + b'\xff\xd9'


def self_test():
    """합성 zip 으로 풀기·준비 판정·변환·분할·누수 집계·subset·링크·재실행·train_local 호환을 점검 (GPU·데이터 불필요)."""
    import random
    from train_local import load_records

    rng = random.Random(3)
    with tempfile.TemporaryDirectory(prefix='aihub 해양 ') as tmp:
        tmp = Path(tmp)
        raw, extracted, processed = tmp / 'raw', tmp / 'extracted', tmp / 'processed'
        labels = {(o, s): {} for o in 'TV' for s in STRATUM}
        images = {(o, s): {} for o in 'TV' for s in STRATUM}
        prefix = {'부유쓰레기': 'FD', '해안쓰레기': 'CD'}
        serial = 0
        for stratum in STRATUM:
            for session in range(14):
                date, device = f'2021-10-{session + 1:02d}', ['Mavic2Pro', 'Phantom4Pro'][session % 2]
                for i in range(rng.randint(15, 30)):
                    serial += 1
                    official = 'V' if i % 6 == 0 else 'T'  # 실제처럼 공식 두 분할이 세션을 공유
                    stem = f'{prefix[stratum]}_{serial}'
                    shapes = [{'label': NAMES[(session + i + k) % NC], 'shape_type': 'rectangle', 'origin': 'coast',
                               'points': [[100 + 50 * k, 100], [180 + 50 * k, 200]]} for k in range(1 + i % 3)]
                    labels[official, stratum][f'{official}L1/{stem}.json'] = {
                        'imagePath': f'{stem}.jpg', 'imageWidth': 1200, 'imageHeight': 800, 'date': date,
                        'time': f'10:{i % 3:02d}:00', 'device': device, 'gtype': 'sand', 'altitude': 5.0, 'shapes': shapes}
                    images[official, stratum][f'{official}S1/{stem}.jpg'] = fake_jpeg(1200, 800)
        special = labels['T', '해안쓰레기']
        first = next(iter(special))
        special[first]['shapes'] = [  # 뒤집힘·잘림·퇴화·11종 밖을 한 장에
            {'label': 'Rope', 'shape_type': 'rectangle', 'points': [[300, 400], [200, 300]]},
            {'label': 'Glass', 'shape_type': 'rectangle', 'points': [[-10, 700], [50, 820]]},
            {'label': 'Metal', 'shape_type': 'rectangle', 'points': [[5, 5], [5.5, 30]]},
            {'label': 'Vegetation', 'shape_type': 'polygon', 'points': [[1, 1], [2, 2], [3, 1]]}]
        all_bad, empty, wrong_size = list(special)[1:4]
        special[all_bad]['shapes'] = [{'label': 'Vegetation', 'shape_type': 'rectangle', 'points': [[1, 1], [9, 9]]}]
        special[empty]['shapes'] = []
        images['T', '해안쓰레기'][wrong_size.replace('TL1/', 'TS1/').replace('.json', '.jpg')] = fake_jpeg(800, 1200)
        special['TL1/broken.json'] = None
        phone, truncated_jpeg = list(images['T', '부유쓰레기'])[:2]  # 삼성 트레일러가 붙은 JPEG, 끝 표식이 없는 JPEG
        images['T', '부유쓰레기'][phone] = fake_jpeg(1200, 800) + b'\x00\x01\n6\x00\x00\x00SEFT'
        images['T', '부유쓰레기'][truncated_jpeg] = fake_jpeg(1200, 800)[:-2]

        def write_zip(path, members):
            path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(path, 'w') as bundle:
                for member, value in members.items():
                    data = value if isinstance(value, bytes) else b'{"broken": ' if value is None else \
                        json.dumps(value, ensure_ascii=False).encode('utf-8')
                    bundle.writestr(member, data)

        folder = {'T': '1.Training', 'V': '2.Validation'}
        for (official, stratum), members in labels.items():
            write_zip(raw / folder[official] / '라벨링데이터' / f'{official}L_{stratum}(Bbox).zip', members)
        write_zip(raw / folder['T'] / '라벨링데이터' / 'TL_부유쓰레기(Polygon).zip', {'TL1/FD_Polygon_1.json': {
            'imageWidth': 1200, 'imageHeight': 800, 'shapes': [{'label': 'Vegetation', 'shape_type': 'polygon',
                                                                'points': [[1, 1], [5, 1], [3, 4]]}]}})
        image_zip = lambda official, stratum: raw / folder[official] / '원천데이터' / f'{official}S_{stratum}(Bbox).zip'
        for official in 'TV':  # 부유 이미지만 먼저 도착, 해안 학습 zip 은 조각 상태
            write_zip(image_zip(official, '부유쓰레기'), images[official, '부유쓰레기'])
        part = image_zip('T', '해안쓰레기').with_name('TS_해안쓰레기(Bbox).zip.part0')
        part.write_bytes(b'partial')

        out, first_report = build(raw, extracted, processed, settle=0)
        assert first_report['zips']['TL_해안쓰레기(Bbox).zip'] == 'extracted'
        assert 'TS_해안쓰레기(Bbox).zip' not in first_report['zips'], '조각 파일을 zip 으로 착각'
        fixes = first_report['labels']['shape_fixes']
        assert (fixes['reversed'], fixes['clipped'], fixes['degenerate'], fixes['unknown_label:Vegetation']) == (1, 1, 1, 2), fixes
        assert first_report['labels']['no_valid_box_skipped'] == 1 and len(first_report['labels']['parse_errors']) == 1
        floating = sum(len(images[o, '부유쓰레기']) for o in 'TV')
        assert first_report['images']['in_dataset'] == floating, first_report['images']
        assert first_report['images']['labels_without_image'] == first_report['labels']['records'] - floating

        # 공식 분할: train = 공식 Training, val/test = 공식 Validation 을 그룹 단위로, 둘 다 11종 모두
        rows = list(csv.DictReader((out / 'groups.csv').open(encoding='utf-8')))
        assert all((row['split'] == 'train') == (row['official_split'] == 'train') for row in rows)
        label_splits = first_report['label_splits']
        assert all(label_splits[s]['images_with'][name] for s in ('val', 'test') for name in NAMES), label_splits
        leaks = first_report['leakage']
        assert leaks['val_test_shared_groups'] == 0 and leaks['val']['in_train_groups'] == leaks['val']['images'] > 0

        # 링크·ultralytics 의 images→labels 경로 규칙 (마지막 /images/ → /labels/, 확장자 → .txt)
        for row in rows:
            image = out / 'images' / row['split'] / row['bundled_name']
            assert image.is_symlink() and image.resolve().is_relative_to(extracted.resolve()), image
            label = Path('/labels/'.join(str(image).rsplit('/images/', 1))).with_suffix('.txt')
            assert label.is_file(), label
        assert len(load_records(out, out / 'groups.csv')) == floating, 'train_local 이 데이터셋을 못 읽음'
        images_info = first_report['images']
        assert (images_info['jpeg_trailer_trimmed'], images_info['jpeg_without_eoi']) == (1, 1), images_info
        linked = out / 'images' / 'train' / f'floating_{Path(phone).stem}.jpg'
        assert '_trimmed' in linked.resolve().parts and linked.read_bytes() == fake_jpeg(1200, 800), linked.resolve()

        # 재실행: 해안 zip 도착 → 새 zip 만 풀고, 이미 있던 이미지의 split 은 그대로
        part.unlink()
        for official in 'TV':
            write_zip(image_zip(official, '해안쓰레기'), images[official, '해안쓰레기'])
        before = {row['bundled_name']: row['split'] for row in rows}
        out, report = build(raw, extracted, processed, settle=0)
        after = {row['bundled_name']: row['split'] for row in csv.DictReader((out / 'groups.csv').open(encoding='utf-8'))}
        assert all(after[name] == split for name, split in before.items()) and len(after) > len(before)
        rope = f'coastal_{Path(first).stem}'  # 뒤집힌 Rope 박스 (200,300)-(300,400) → 바로잡힌 YOLO 줄
        text = (out / 'labels' / after[rope + '.jpg'] / f'{rope}.txt').read_text(encoding='utf-8')
        assert text.splitlines() == ['1 0.208333 0.437500 0.083333 0.125000', '6 0.020833 0.937500 0.041667 0.125000'], text
        assert report['images']['size_mismatch'] == 1 and report['images']['labels_without_image'] == 0, report['images']
        assert report['polygon_labels']['TL_부유쓰레기(Polygon).zip']['labels'] == {'Vegetation': 1}
        assert len(load_records(out, out / 'groups.csv')) == report['images']['in_dataset']

        # 준비 판정: 방금 바뀐 zip·끝이 잘린 zip 은 대기
        fresh = image_zip('V', '해안쓰레기')
        assert not zip_ready(fresh, settle=3600) and zip_ready(fresh, settle=0)
        truncated = tmp / 'truncated.zip'
        truncated.write_bytes(fresh.read_bytes()[:-30])
        assert not zip_ready(truncated, settle=0)

        # grouped: 세 split 이 그룹을 공유하지 않음
        out_g, grouped = build(raw, extracted, processed, split='grouped', settle=0)
        split_groups = defaultdict(set)
        for row in csv.DictReader((out_g / 'groups.csv').open(encoding='utf-8')):
            split_groups[row['split']].add(row['group'])
        assert all(not split_groups[a] & split_groups[b] for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')))
        assert grouped['leakage']['val']['in_train_groups'] == grouped['leakage']['test']['same_timestamp_as_train'] == 0

        # subset: 결정적, train 만 약 n 장, 그룹마다 최소 1장, val/test 는 전체와 같음, 하드링크도 동작
        n = 120
        out_s, sub = build(raw, extracted, processed, subset=n, link='hardlink', settle=0)
        assert out_s.name == f'aihub_subset_{n}' and abs(sub['dataset']['train']['images'] - n) <= sub['dataset']['train']['groups']
        assert sub['dataset']['train']['groups'] == report['dataset']['train']['groups']
        assert all(sub['dataset'][s]['images'] == report['dataset'][s]['images'] for s in ('val', 'test'))
        listing = sorted(p.name for p in (out_s / 'images' / 'train').iterdir())
        assert all(not (out_s / 'images' / 'train' / name).is_symlink() for name in listing)
        build(raw, extracted, processed, subset=n, link='hardlink', settle=0)
        assert sorted(p.name for p in (out_s / 'images' / 'train').iterdir()) == listing, 'subset 이 결정적이지 않음'
        assert jpeg_size(next((extracted / 'TS_부유쓰레기(Bbox)').rglob('*.jpg'))) == (1200, 800)

    heavy = {'torch', 'ultralytics', 'numpy', 'pandas', 'cv2', 'PIL'} & set(sys.modules)
    assert not heavy, f'self-test 가 무거운 모듈을 불러옴: {heavy}'
    print(f'SELF-TEST OK: 라벨 {report["labels"]["records"]}개, 공식 분할 {[report["dataset"][s]["images"] for s in SPLITS]}, '
          f'grouped {[grouped["dataset"][s]["images"] for s in SPLITS]}, subset train {sub["dataset"]["train"]["images"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--split', choices=sorted(TARGETS), default='official')
    parser.add_argument('--subset', type=int, default=0, help='train 을 약 N 장으로 줄인 별도 데이터셋 (0 = 전체)')
    parser.add_argument('--link', choices=['symlink', 'hardlink'], default='symlink')
    parser.add_argument('--seed', type=int, default=SEED, help='subset 표본 seed')
    parser.add_argument('--settle', type=int, default=SETTLE_SECONDS, help='이 초 안에 바뀐 zip 은 받는 중으로 봄')
    parser.add_argument('--self-test', action='store_true', help='합성 zip 으로 순수 로직 점검')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        main(args)
