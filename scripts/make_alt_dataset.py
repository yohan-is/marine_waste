"""대체 모델 학습용 중복 제거 데이터 폴더 data/processed/alt_dedup 를 만든다 (원본은 읽기만, 심볼릭 링크로 구성).

AI Hub 드론 타일(1200×800)은 원본 사진을 겹쳐 자른 것이라 물체 하나가 평균 ~6장의 타일에 실린다 (train 29만 장의
실제 정보량은 훨씬 적다). make_demo_video.py 와 같은 원리로 원본 사진을 찾고 (촬영 그룹 + 원본 라벨 JSON 의 time),
타일 라벨이 원본 박스를 자른 것이라 같은 물체는 겹친 영역에서 박스가 같다는 점을 이용해 화소 없이 라벨만으로
타일 사이의 평행이동을 구한다 (같은 클래스·같은 크기의 잘리지 않은 박스 쌍이 가리키는 이동량 투표).
그다음 사진마다 물체를 하나로 묶고, 물체가 온전히(90%+) 들어가는 타일을 클래스 가중 탐욕 집합 덮개로 고른다
(희귀 3종은 2번, 새로 덮는 가중 이득이 1.5 이하인 타일은 생략). 위치를 못 구한 타일은 그대로 둔다.
결과(2026-11-24): train 294,362 → 120,955 장(41%). 위치를 구한 사진의 고유 물체 42만 개 중 클래스별 89~100% 가
선택 타일에 절반 이상 보인다 (희귀 3종 99~100%).
라벨로 구한 타일 간 이동량은 400쌍 무작위 화소 대조에서 98.5% 가 실제 위치와 일치.
val·test 는 원본 그대로 (디렉터리 링크) — val 은 비교용으로 똑같고, test 는 여기서 절대 평가하지 않는다.

출력 data/processed/alt_dedup/
  photo_index.csv   train 타일 → (그룹, time, 크기)  (원본 JSON 36만 개를 한 번만 읽고 캐시)
  groups.csv        선택된 train + 원본 val/test 행 (train_local.py 형식)
  dataset.yaml, images/{train(선택분 링크), val, test}, labels/{...}
  report.json       사진·물체·선택 통계

사용법
  python3 scripts/make_alt_dataset.py              # 색인(처음 한 번) → 선택 → 폴더 쓰기
  python3 scripts/make_alt_dataset.py --dry-run    # 선택 통계만
"""

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data' / 'processed' / 'aihub_full_grouped'
EXTRACTED = ROOT / 'data' / 'aihub' / 'extracted'
OUT = ROOT / 'data' / 'processed' / 'alt_dedup'
VAL_SAMPLE = ROOT / 'data' / 'processed' / 'alt_val2000'
TILE = (1200, 800)
NAMES = ['Plastic_Buoy', 'Rope', 'PET_Bottle', 'Net', 'Metal', 'Styrofoam_Piece', 'Glass', 'Plastic_ETC',
         'Styrofoam_Buoy', 'Plastic_Buoy_China', 'Styrofoam_Box']
# 희귀·약한 클래스(Net·Styrofoam_Box·Plastic_Buoy_China)는 서로 다른 타일(배경·잘림)로 2번 덮는다.
# 6종(+Rope·Plastic_ETC·Glass)을 2번 + 최소 이득 0 이면 19만 장(65%), 지금 기본값은 12만 장(41%)에 물체의 90~100% 를 덮음
TWICE = {'Net', 'Styrofoam_Box', 'Plastic_Buoy_China'}
MIN_GAIN = 1.5   # 가중 이득이 이 이하인 타일(흔한 물체 1개만 새로 덮음)은 고르지 않음
EDGE = 2.0      # 타일 가장자리에서 이 화소 이내면 잘린 박스
TOL = 2.0       # 같은 물체의 좌표 차 허용 (YOLO 라벨 소수 6자리 반올림)
FULL = 0.9      # 물체 면적의 90% 이상이 타일 안에 있으면 그 타일이 물체를 '온전히' 담음
# 타일 사이 이동량 후보 (|dx| < 1200, |dy| < 800): 400·500 px 간격의 배수만 — 격자 밖 이동량은 우연 일치였음
GRID_X = (0, 400, -400, 500, -500, 800, -800, 1000, -1000)
GRID_Y = (0, 400, -400, 500, -500)


# ---------------------------------------------------------------- 1. 색인

def build_index(path):
    """train 행 → 원본 라벨 JSON 의 time·크기. make_demo_video.test_photos 와 같은 방식 (split 만 train)."""
    stems = {}
    with (SOURCE / 'groups.csv').open(encoding='utf-8') as file:
        for row in csv.DictReader(file):
            if row['split'] == 'train':
                stems[row['bundled_name'].split('_', 1)[1].rsplit('.', 1)[0]] = row
    found, t0 = {}, time.time()
    for directory in sorted(EXTRACTED.glob('?L_*(Bbox)')):
        for folder, _, files in os.walk(directory):
            for name in files:
                row = stems.get(name[:-5]) if name.endswith('.json') else None
                if row is None:
                    continue
                try:
                    data = json.loads(Path(folder, name).read_text(encoding='utf-8-sig'))
                except ValueError:
                    continue
                found[row['bundled_name']] = (row['group'], data.get('time') or '', data.get('imageWidth'),
                                              data.get('imageHeight'))
        print(f'  색인 {directory.name}: 누적 {len(found)}/{len(stems)} ({time.time() - t0:.0f}s)', flush=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['bundled_name', 'group', 'time', 'width', 'height'])
        for row in stems.values():
            group, when, width, height = found.get(row['bundled_name'], (row['group'], '', '', ''))
            writer.writerow([row['bundled_name'], group, when, width, height])
    tmp.replace(path)
    print(f'색인 완료: {len(found)}/{len(stems)} 장 JSON 찾음 → {path}')


def read_index(path):
    with path.open(encoding='utf-8') as file:
        return list(csv.DictReader(file))


# ---------------------------------------------------------------- 2. 사진별 타일 위치 (라벨만으로)

def read_boxes(name, size):
    """YOLO 라벨 → [(class, x1, y1, x2, y2)] 화소 좌표."""
    w, h = size
    label = SOURCE / 'labels' / 'train' / f'{Path(name).stem}.txt'
    boxes = []
    for line in label.read_text(encoding='utf-8').splitlines():
        if line.strip():
            c, cx, cy, bw, bh = line.split()[:5]
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            boxes.append((int(c), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return boxes


def clipped(box, size):
    return box[1] <= EDGE or box[2] <= EDGE or box[3] >= size[0] - EDGE or box[4] >= size[1] - EDGE


def snap(value, grid):
    """타일 간격은 400(Phantom 계열)·500(Mavic 계열) px 의 배수 — 화소 대조로 확인. 그 격자에서 TOL 안이면 격자값."""
    for g in grid:
        if abs(value - g) <= TOL + 1:
            return g
    return None


def free_edges(box):
    """타일 가장자리에 잘리지 않은 변: (x 변 [(종류, 값)], y 변 [(종류, 값)])."""
    _, x1, y1, x2, y2 = box
    xs = [(k, v) for k, v, ok in (('x1', x1, x1 > EDGE), ('x2', x2, x2 < TILE[0] - EDGE)) if ok]
    ys = [(k, v) for k, v, ok in (('y1', y1, y1 > EDGE), ('y2', y2, y2 < TILE[1] - EDGE)) if ok]
    return xs, ys


def tile_offsets(tiles):
    """타일 쌍 (i, j) → j 원점의 i 기준 위치 (dx, dy).
    후보: 같은 클래스 박스 쌍에서 양쪽 다 잘리지 않은 같은 종류의 변(x1·x2 / y1·y2)이 가리키는 이동량
    (물체가 타일 경계에 잘려도 반대쪽 변은 그대로라 후보가 나온다). 검증: 겹친 영역으로 자른 두 타일의 박스가
    거의 다 짝지어져야 채택 (check_overlap) — 화소 대조로 확인한 결과 채택된 이동량은 실제 원본 위치와 일치."""
    by_class = defaultdict(list)
    for i, boxes in enumerate(tiles):
        for box in boxes:
            by_class[box[0]].append((i, box, free_edges(box)))
    candidates = defaultdict(Counter)
    for items in by_class.values():
        if len(items) > 400:   # 한 사진에 같은 클래스가 아주 많으면 후보가 폭발 → 앞쪽만 (검증이 걸러냄)
            items = items[:400]
        for a in range(len(items)):
            i, _, (pxs, pys) = items[a]
            for b in range(len(items)):
                j, _, (qxs, qys) = items[b]
                if i >= j:
                    continue
                dxs = {snap(p - q, GRID_X) for kp, p in pxs for kq, q in qxs if kp == kq} - {None}
                dys = {snap(p - q, GRID_Y) for kp, p in pys for kq, q in qys if kp == kq} - {None}
                for dx in dxs:
                    for dy in dys:
                        if (dx, dy) != (0, 0):
                            candidates[i, j][dx, dy] += 1
    offsets = {}
    for (i, j), votes in candidates.items():
        for (dx, dy), _ in votes.most_common(4):
            support = check_overlap(tiles[i], tiles[j], (dx, dy))
            if support:
                offsets[i, j] = ((dx, dy), support)
                break
    return offsets


def check_overlap(a, b, shift):
    """b 를 a 기준 shift 에 놓았을 때 겹친 영역 안의 박스(겹친 영역으로 자름)가 서로 거의 다 짝지어지는지."""
    dx, dy = shift
    region = (max(0, dx), max(0, dy), min(TILE[0], dx + TILE[0]), min(TILE[1], dy + TILE[1]))
    cut = lambda box, ox, oy: clip_box((box[0], box[1] + ox, box[2] + oy, box[3] + ox, box[4] + oy), region)
    in_a = [c for c in (cut(box, 0, 0) for box in a) if c]
    in_b = [c for c in (cut(box, dx, dy) for box in b) if c]
    if not in_a or not in_b:
        return False
    same = lambda p, q: p[0] == q[0] and max(abs(p[k] - q[k]) for k in range(1, 5)) <= 3 * TOL
    matched = sum(any(same(p, q) for q in in_b) for p in in_a)
    # 겹친 영역에 아주 얇게 걸친 박스는 한쪽 타일에서 빠졌을 수 있어 80% 로 본다. 1:1 이면 그 1개가 정확히 같아야 함
    # 반환: 짝지어진 박스 수 (= 근거의 세기, 0 이면 기각)
    return matched if matched >= 1 and matched >= 0.8 * max(len(in_a), len(in_b)) else 0


def clip_box(box, region):
    x1, y1, x2, y2 = max(box[1], region[0]), max(box[2], region[1]), min(box[3], region[2]), min(box[4], region[3])
    return (box[0], x1, y1, x2, y2) if x2 - x1 > 1 and y2 - y1 > 1 else None


def place(n, offsets):
    """오프셋 그래프 → 연결 성분별 위치 {i: (x, y)}. 근거가 센 쌍부터 최대 신장 트리로 위치를 정하고(우연 일치는
    대개 박스 1개짜리 약한 근거), 트리 밖 쌍과 어긋나는 비율이 10% 를 넘으면 그 성분은 모순으로 보고 전부 유지."""
    parent = list(range(n))

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    tree = defaultdict(list)
    for (i, j), ((dx, dy), _) in sorted(offsets.items(), key=lambda item: -item[1][1]):
        if find(i) != find(j):
            parent[find(i)] = find(j)
            tree[i].append((j, (dx, dy)))
            tree[j].append((i, (-dx, -dy)))
    seen, components = set(), []
    for start in range(n):
        if start in seen:
            continue
        positions, stack = {start: (0, 0)}, [start]
        while stack:
            i = stack.pop()
            for j, (dx, dy) in tree[i]:
                if j not in positions:
                    positions[j] = (positions[i][0] + dx, positions[i][1] + dy)
                    stack.append(j)
        seen |= positions.keys()
        edges = [((i, j), d) for (i, j), (d, _) in offsets.items() if i in positions]
        bad = sum(abs(positions[j][0] - positions[i][0] - dx) + abs(positions[j][1] - positions[i][1] - dy) > 4 * TOL
                  for (i, j), (dx, dy) in edges)
        components.append((positions, bad <= 0.1 * max(1, len(edges))))
    return components


# ---------------------------------------------------------------- 3. 물체 묶기 + 탐욕 덮개

def objects_of(tiles, positions):
    """한 성분의 타일 박스를 사진 좌표로 옮겨 같은 물체끼리 묶는다 → [(class, 사진 박스, {타일: 보이는 비율})]."""
    boxes = []  # (tile, class, photo box, visible fraction)
    for i, (x, y) in positions.items():
        for c, x1, y1, x2, y2 in tiles[i]:
            boxes.append((i, c, (x1 + x, y1 + y, x2 + x, y2 + y)))
    parent = list(range(len(boxes)))

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def region(i):
        x, y = positions[i]
        return (x, y, x + TILE[0], y + TILE[1])

    by_class = defaultdict(list)
    for k, (i, c, box) in enumerate(boxes):
        by_class[c].append(k)
    for ks in by_class.values():
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                (i, _, p), (j, _, q) = boxes[ks[a]], boxes[ks[b]]
                if i == j:
                    continue
                common = intersect(region(i), region(j))
                if not common:
                    continue
                p, q = intersect(p, common), intersect(q, common)
                inter = intersect(p, q) if p and q else None
                if inter and area(inter) / (area(p) + area(q) - area(inter)) >= 0.5:
                    parent[find(ks[a])] = find(ks[b])
    groups = defaultdict(list)
    for k in range(len(boxes)):
        groups[find(k)].append(boxes[k])
    objects = []
    for members in groups.values():
        c = members[0][1]
        full = (min(m[2][0] for m in members), min(m[2][1] for m in members),
                max(m[2][2] for m in members), max(m[2][3] for m in members))
        seen = {}
        for i, _, _ in members:
            visible = intersect(full, region(i))
            seen[i] = area(visible) / max(area(full), 1e-6) if visible else 0.0
        objects.append((c, full, seen))
    return objects


def intersect(a, b):
    box = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return box if box[0] < box[2] and box[1] < box[3] else None


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def greedy_cover(names, objects, weights, twice=TWICE, min_gain=0.0):
    """물체마다 '온전히 담은' 타일(보이는 비율 ≥ FULL, 없으면 가장 많이 보이는 타일)로 목표 횟수만큼 덮는다."""
    covers = defaultdict(set)   # tile → 물체 번호
    need = {}
    for k, (c, _, seen) in enumerate(objects):
        good = [i for i, v in seen.items() if v >= FULL] or [max(seen, key=seen.get)]
        for i in good:
            covers[i].add(k)
        need[k] = min(len(good), 2 if NAMES[c] in twice else 1)
    chosen = []
    while True:
        gain = {i: sum(weights[objects[k][0]] for k in ks if need[k] > 0) for i, ks in covers.items() if i not in chosen}
        if not gain:
            break
        best = max(gain, key=lambda i: (gain[i], -len(covers[i]), names[i]))
        if gain[best] <= min_gain:   # 남은 타일이 새로 덮는 물체가 이보다 적으면 그만 (흔한 물체 1개짜리 타일 생략)
            break
        chosen.append(best)
        for k in covers[best]:
            need[k] -= 1
    return chosen


# ---------------------------------------------------------------- 4. 폴더 쓰기

def link(target, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists():
        path.unlink()
    os.symlink(os.path.relpath(target, path.parent), path)


def write_dataset(selected):
    """선택 train (파일별 링크) + val/test (디렉터리 링크). 라벨 캐시(*.cache)는 이 폴더의 labels/ 에 생긴다."""
    for sub in ('images', 'labels'):
        base = OUT / sub
        if base.exists():
            for split in ('val', 'test'):
                if (base / split).is_symlink():
                    (base / split).unlink()
            if (base / 'train').is_dir() and not (base / 'train').is_symlink():
                shutil.rmtree(base / 'train')
        base.mkdir(parents=True, exist_ok=True)
        for split in ('val', 'test'):
            link(SOURCE / sub / split, base / split)
    for name in selected:
        link(os.path.realpath(SOURCE / 'images' / 'train' / name), OUT / 'images' / 'train' / name)
        link(SOURCE / 'labels' / 'train' / f'{Path(name).stem}.txt', OUT / 'labels' / 'train' / f'{Path(name).stem}.txt')
    keep = set(selected)
    with (SOURCE / 'groups.csv').open(encoding='utf-8') as src, (OUT / 'groups.csv').open('w', newline='', encoding='utf-8') as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if row['split'] != 'train' or row['bundled_name'] in keep:
                writer.writerow(row)
    text = (SOURCE / 'dataset.yaml').read_text(encoding='utf-8')
    lines = [f'path: {json.dumps(OUT.as_posix(), ensure_ascii=False)}' if line.startswith('path:') else line
             for line in text.splitlines()]
    (OUT / 'dataset.yaml').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_val_sample():
    """진단에 쓴 고정 2,000장 val 표본 (runs/marine_waste_full_splits/val.txt 를 Random(0) 으로 섞은 앞 2,000장)을
    별도 폴더 data/processed/alt_val2000 에 링크로 만든다 → 라벨 캐시가 원본·alt_dedup 의 val.cache 와 섞이지 않음."""
    import random
    lines = [l for l in (ROOT / 'runs' / 'marine_waste_full_splits' / 'val.txt').read_text(encoding='utf-8').split('\n')
             if l.strip()]
    random.Random(0).shuffle(lines)
    base = VAL_SAMPLE
    listing = []
    for line in lines[:2000]:
        name = Path(line).name
        link(os.path.realpath(SOURCE / 'images' / 'val' / name), base / 'images' / 'val' / name)
        link(SOURCE / 'labels' / 'val' / f'{Path(name).stem}.txt', base / 'labels' / 'val' / f'{Path(name).stem}.txt')
        listing.append((base / 'images' / 'val' / name).as_posix())
    (base / 'val_sample2000.txt').write_text('\n'.join(listing) + '\n', encoding='utf-8')
    text = (SOURCE / 'dataset.yaml').read_text(encoding='utf-8')
    (base / 'dataset.yaml').write_text('\n'.join(f'path: {json.dumps(base.as_posix(), ensure_ascii=False)}'
                                                 if line.startswith('path:') else line for line in text.splitlines()) + '\n',
                                       encoding='utf-8')
    print(f'WROTE {base} (val 표본 {len(listing)}장)')


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.dry_run and not (VAL_SAMPLE / 'val_sample2000.txt').is_file():
        write_val_sample()
    index_path = OUT / 'photo_index.csv'
    if not index_path.is_file():
        print('원본 라벨 JSON 색인 (처음 한 번, 수 분)')
        build_index(index_path)
    rows = read_index(index_path)
    photos = defaultdict(list)
    singles = []
    for row in rows:
        if row['time'] and (row['width'], row['height']) == tuple(map(str, TILE)):
            photos[row['group'], row['time']].append(row['bundled_name'])
        else:
            singles.append(row['bundled_name'])   # 휴대폰 사진 등 타일이 아님 / JSON 못 찾음 → 그대로 유지
    t0 = time.time()
    tiles_cache = {}
    class_freq = Counter()
    for names in photos.values():
        for name in names:
            tiles_cache[name] = read_boxes(name, TILE)
            class_freq.update(b[0] for b in tiles_cache[name])
    median = statistics.median(class_freq.values())
    twice = set(args.twice.split(',')) - {''}
    assert twice <= set(NAMES), twice
    weights = {c: min(3.0, max(1.0, math.sqrt(median / max(1, class_freq[c])))) * (1.5 if NAMES[c] in twice else 1.0)
               for c in range(len(NAMES))}
    print(f'라벨 읽기 {time.time() - t0:.0f}s, 사진 {len(photos)} (타일 {sum(map(len, photos.values()))}), 단독 {len(singles)}')
    print('클래스 가중치', {NAMES[c]: round(w, 2) for c, w in weights.items()})

    selected, stats = list(singles), Counter()
    inst_before, inst_after, objects_by_class, covered = Counter(), Counter(), Counter(), Counter()
    for (group, when), names in sorted(photos.items()):
        names = sorted(names)
        tiles = [tiles_cache[name] for name in names]
        for boxes in tiles:
            inst_before.update(b[0] for b in boxes)
        if len(names) == 1:
            selected.append(names[0])
            stats['photo_single_tile'] += 1
            continue
        offsets = tile_offsets(tiles)
        for positions, consistent in place(len(names), offsets):
            if len(positions) == 1 or not consistent:
                selected.extend(names[i] for i in positions)
                stats['component_kept_all' if len(positions) > 1 else 'isolated_tile'] += len(positions)
                continue
            local = {i: positions[i] for i in positions}
            objects = objects_of(tiles, local)
            objects_by_class.update(o[0] for o in objects)
            chosen = greedy_cover(names, objects, weights, twice, args.min_gain)
            picked = set(chosen)
            covered.update(c for c, _, seen in objects if any(v >= 0.5 for i, v in seen.items() if i in picked))
            selected.extend(names[i] for i in chosen)
            stats['component_tiles'] += len(positions)
            stats['component_chosen'] += len(chosen)
            stats['component_objects'] += len(objects)
    sel = set(selected)
    for name in sel:
        inst_after.update(b[0] for b in (tiles_cache.get(name) or []))
    report = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'source': str(SOURCE.relative_to(ROOT)), 'train_images_before': len(rows), 'train_images_after': len(sel),
        'kept_ratio': round(len(sel) / len(rows), 4), 'photos': len(photos), 'non_tile_images_kept': len(singles),
        'stats': dict(stats), 'class_weights': {NAMES[c]: round(w, 3) for c, w in weights.items()},
        'cover_twice': sorted(twice), 'min_gain': args.min_gain,
        'unique_objects_in_placed_photos': {NAMES[c]: objects_by_class[c] for c in range(len(NAMES))},
        'objects_half_visible_in_selected': {NAMES[c]: round(covered[c] / max(1, objects_by_class[c]), 3)
                                             for c in range(len(NAMES))},
        'instances_before_tiles_of_photos': {NAMES[c]: inst_before[c] for c in range(len(NAMES))},
        'instances_after_selected_tiles': {NAMES[c]: inst_after[c] for c in range(len(NAMES))},
        'seconds': round(time.time() - t0, 1),
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.dry_run:
        return
    write_dataset(sorted(sel))
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'WROTE {OUT} (train {len(sel)} / val·test 링크)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dry-run', action='store_true', help='선택 통계만 (폴더를 쓰지 않음)')
    parser.add_argument('--twice', default=','.join(sorted(TWICE)), help='2번 덮을 클래스 (쉼표, 빈 값이면 없음)')
    parser.add_argument('--min-gain', type=float, default=MIN_GAIN,
                        help='타일을 더 고를 최소 가중 이득 (0 = 모든 물체를 덮을 때까지; 1.5 = 흔한 물체 1개만 새로 덮는 타일은 생략)')
    main(parser.parse_args())
