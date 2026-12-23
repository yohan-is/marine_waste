"""test split 타일을 원본 사진으로 다시 이어 붙여 드론이 지나가는 듯한 시연 영상(mp4)을 만든다.

AI Hub 드론 타일(1200×800)은 원본 사진을 400px(Phantom)·500px(Mavic) 간격으로 겹쳐 자른 것이다. 타일 위치는
파일명·라벨 JSON 에 없지만, 같은 촬영 그룹·시각(time)의 타일끼리 SIFT 로 평행이동을 찾고 겹친 영역 화소가
같을 때만(평균 차 < 8, 실제 0~4) 이어 붙이면 원본 사진(예: 5200×3600)이 그대로 복원된다. 쓰레기가 없어
타일이 없던 빈칸은 1/8 해상도 inpaint 로 흐리게 메운다 (물체를 지어내지 않음).
카메라는 모자이크를 대각선으로 한 번 지나간다 → 물체마다 화면에 한 번 들어왔다 나가므로 추적 고유 개수를
정답(타일 라벨을 모자이크 좌표로 옮겨 중복 제거)과 비교할 수 있다. 학습에 쓰지 않은 test split 만 쓴다.

출력: demo/flyover.mp4, demo/flyover.json (사진·그룹·타일 위치·경로·화면에 다 들어온 정답 개수),
      demo/flyover_mosaic.jpg (복원한 원본 사진)

사용법
  python scripts/make_demo_video.py                     # 타일이 가장 많은 test 사진 자동 선택, 30초
  python scripts/make_demo_video.py --list 15           # 후보 사진 목록만
  python scripts/make_demo_video.py --photo 'coastal|2021-10-05|Mavic2Pro|11:10:17' --seconds 20 --out demo/sand.mp4
  python scripts/make_demo_video.py --self-test
"""

import argparse
import csv
import itertools
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from track_demo import VideoWriter

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data' / 'processed' / 'aihub_full_grouped'
EXTRACTED = ROOT / 'data' / 'aihub' / 'extracted'
TILE = (1200, 800)
MAX_DIFF = 8  # 같은 사진에서 잘린 타일이면 겹친 영역 평균 화소차가 JPEG 오차 수준(0~4)


# ---------------------------------------------------------------- 타일 찾기

def class_names(dataset):
    names = {}
    for line in (dataset / 'dataset.yaml').read_text(encoding='utf-8').splitlines():
        match = re.fullmatch(r'\s+(\d+):\s*(\S+)', line)
        if match:
            names[int(match[1])] = match[2]
    return names


def test_photos(dataset, group=None):
    """test split 드론 타일 → {(그룹, 촬영 시각): [bundled_name, ...]}. 시각은 원본 라벨 JSON 에서 읽는다."""
    stems = {}
    with (dataset / 'groups.csv').open(encoding='utf-8') as file:
        for row in csv.DictReader(file):
            if row['split'] == 'test' and (group is None or row['group'] == group):
                stems[row['bundled_name'].split('_', 1)[1].rsplit('.', 1)[0]] = row
    photos = defaultdict(list)
    for directory in sorted(EXTRACTED.glob('?L_*(Bbox)')):
        for folder, _, files in os.walk(directory):
            for name in files:
                row = stems.get(name[:-5]) if name.endswith('.json') else None
                if row:
                    data = json.loads(Path(folder, name).read_text(encoding='utf-8-sig'))
                    if (data['imageWidth'], data['imageHeight']) == TILE:  # 휴대폰 사진(3024×3024)은 타일이 아님
                        photos[row['group'], data['time']].append(row['bundled_name'])
    return photos


# ---------------------------------------------------------------- 스티칭

def features(image, sift):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    points, descriptors = sift.detectAndCompute(cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), None)
    return np.float32([p.pt for p in points]).reshape(-1, 2) * 2, descriptors


def offset(a, b, matcher):
    """타일 a 기준 타일 b 원점 (dx, dy): 매칭점 차이 중 가장 많이 모인 평행이동. 근거가 약하면 None."""
    (points_a, desc_a), (points_b, desc_b) = a, b
    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        return None
    good = [m[0] for m in matcher.knnMatch(desc_a, desc_b, k=2) if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]
    if len(good) < 10:
        return None
    shifts = points_a[[m.queryIdx for m in good]] - points_b[[m.trainIdx for m in good]]
    votes = (np.linalg.norm(shifts[:, None] - shifts[None], axis=2) < 4).sum(1)
    inliers = np.linalg.norm(shifts - shifts[votes.argmax()], axis=1) < 4
    if inliers.sum() < 10:
        return None
    return tuple(int(round(float(v))) for v in shifts[inliers].mean(0))


def overlap_diff(a, b, dx, dy):
    """b 를 a 기준 (dx, dy) 에 놓았을 때 겹친 영역의 평균 화소차. 겹침이 32px 미만이면 None."""
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(a.shape[1], dx + b.shape[1]), min(a.shape[0], dy + b.shape[0])
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None
    return float(cv2.absdiff(a[y0:y1, x0:x1], b[y0 - dy:y1 - dy, x0 - dx:x1 - dx]).mean())


def stitch(images):
    """같은 사진에서 잘린 타일 → 가장 큰 연결 성분의 위치 {타일 번호: (x, y)}, 좌상단 = (0, 0).
    검증된 쌍(겹친 화소가 같음)끼리만 잇고, 위치가 서로 안 맞으면 ValueError (다른 사진이 섞임)."""
    sift, matcher = cv2.SIFT_create(1500), cv2.BFMatcher(cv2.NORM_L2)
    feats = [features(image, sift) for image in images]
    neighbors = defaultdict(list)
    for i, j in itertools.combinations(range(len(images)), 2):
        shift = offset(feats[i], feats[j], matcher)
        diff = overlap_diff(images[i], images[j], *shift) if shift else None
        if diff is not None and diff < MAX_DIFF:
            neighbors[i].append((j, shift))
            neighbors[j].append((i, (-shift[0], -shift[1])))
    best, seen = {}, set()
    for start in range(len(images)):
        if start in seen:
            continue
        positions, stack = {start: (0, 0)}, [start]
        while stack:
            i = stack.pop()
            for j, (dx, dy) in neighbors[i]:
                if j not in positions:
                    positions[j] = (positions[i][0] + dx, positions[i][1] + dy)
                    stack.append(j)
        seen |= positions.keys()
        best = max(best, positions, key=len)
    for i in best:
        for j, (dx, dy) in neighbors[i]:
            if abs(best[j][0] - best[i][0] - dx) + abs(best[j][1] - best[i][1] - dy) > 2:
                raise ValueError(f'타일 {i}·{j} 위치가 서로 맞지 않음')
    x0, y0 = min(x for x, _ in best.values()), min(y for _, y in best.values())
    return {i: (x - x0, y - y0) for i, (x, y) in best.items()}


def mosaic(images, positions):
    """타일을 제자리에 붙이고 빈칸은 1/8 해상도 inpaint 로 메운다 → (모자이크, 타일이 덮은 비율)."""
    width = max(x + images[i].shape[1] for i, (x, y) in positions.items())
    height = max(y + images[i].shape[0] for i, (x, y) in positions.items())
    canvas = np.zeros((height, width, 3), np.uint8)
    covered = np.zeros((height, width), np.uint8)
    for i, (x, y) in positions.items():
        h, w = images[i].shape[:2]
        canvas[y:y + h, x:x + w] = images[i]
        covered[y:y + h, x:x + w] = 255
    if not covered.all():
        small_size = (max(1, width // 8), max(1, height // 8))
        hole = cv2.dilate(cv2.resize(255 - covered, small_size, interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
        small = cv2.inpaint(cv2.resize(canvas, small_size, interpolation=cv2.INTER_AREA), hole, 5, cv2.INPAINT_TELEA)
        filled = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
        canvas[covered == 0] = filled[covered == 0]
    return canvas, float(covered.mean() / 255)


# ---------------------------------------------------------------- 정답 박스

def tile_boxes(label, x, y, size=TILE):
    """YOLO 라벨 → 모자이크 좌표 [(class, x1, y1, x2, y2, 타일 영역 (x1, y1, x2, y2))]."""
    w, h = size
    boxes = []
    for line in label.read_text(encoding='utf-8').splitlines():
        c, cx, cy, bw, bh = line.split()
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        boxes.append((int(c), cx - bw / 2 + x, cy - bh / 2 + y, cx + bw / 2 + x, cy + bh / 2 + y, (x, y, x + w, y + h)))
    return boxes


def intersect(a, b):
    box = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return box if box[0] < box[2] and box[1] < box[3] else None


def merge_boxes(boxes, threshold=0.5):
    """겹친 타일에 중복으로 실린 같은 물체 → 하나 (박스 합집합).
    타일 라벨은 원본 사진 박스를 타일로 자른 것이라, 같은 물체면 두 타일이 겹친 영역 안에서는 박스가 같다
    → 같은 클래스 두 박스를 두 타일의 공통 영역으로 잘랐을 때 IoU ≥ threshold 면 같은 물체."""
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    for i, j in itertools.combinations(range(len(boxes)), 2):
        (class_a, *a, tile_a), (class_b, *b, tile_b) = boxes[i], boxes[j]
        common = intersect(tile_a, tile_b)
        if class_a != class_b or not common:
            continue
        a, b = intersect(a, common), intersect(b, common)
        inter = intersect(a, b) if a and b else None
        if inter and area(inter) / (area(a) + area(b) - area(inter)) >= threshold:
            parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, box in enumerate(boxes):
        groups[find(i)].append(box)
    return sorted((g[0][0], min(b[1] for b in g), min(b[2] for b in g), max(b[3] for b in g), max(b[4] for b in g))
                  for g in groups.values())


# ---------------------------------------------------------------- 카메라 경로

def camera_path(mosaic_size, view, frames, path='diagonal'):
    """프레임별 보기 창 좌상단 (x, y). 직선으로 한 방향만 가고 시작·끝은 smoothstep 으로 천천히
    → 볼록한 창이 직선으로 움직이므로 어떤 물체도 화면에 두 번 들어오지 않는다."""
    (width, height), (w, h) = mosaic_size, view
    assert width >= w and height >= h, '모자이크가 화면보다 작음 (--zoom 을 키울 것)'
    middle = (height - h) / 2
    start, end = ((0, 0), (width - w, height - h)) if path == 'diagonal' else ((0, middle), (width - w, middle))
    t = np.linspace(0, 1, frames)
    s = t * t * (3 - 2 * t)
    return np.stack([start[0] + (end[0] - start[0]) * s, start[1] + (end[1] - start[1]) * s], axis=1)


def visibility(objects, positions, view):
    """물체별 (화면에 완전히 들어온 [첫, 끝] 프레임 또는 None, 일부라도 보인 [첫, 끝] 또는 None)."""
    w, h = view
    boxes = np.array([o[1:5] for o in objects], dtype=float).reshape(-1, 4)
    x, y = positions[None, :, 0], positions[None, :, 1]
    x1, y1, x2, y2 = (boxes[:, k:k + 1] for k in range(4))
    full = (x1 >= x) & (y1 >= y) & (x2 <= x + w) & (y2 <= y + h)
    part = (x2 > x) & (y2 > y) & (x1 < x + w) & (y1 < y + h)
    span = lambda row: [int(np.argmax(row)), int(len(row) - 1 - np.argmax(row[::-1]))] if row.any() else None
    return [(span(f), span(p)) for f, p in zip(full, part)]


# ---------------------------------------------------------------- 실행

def main(args):
    cv2.setNumThreads(4)
    dataset, out = Path(args.dataset), Path(args.out)
    names = class_names(dataset)
    started = time.time()
    photos = test_photos(dataset, args.photo.rsplit('|', 1)[0] if args.photo else None)
    ranked = sorted(photos, key=lambda key: (-len(photos[key]), key))
    print(f'test split 드론 사진 {len(photos)}장 (타일 {sum(map(len, photos.values()))}개, {time.time() - started:.0f}s)')
    if args.list:
        for key in ranked[:args.list]:
            print(f'{len(photos[key]):4d}  {"|".join(key)}')
        return
    if args.photo:
        key = tuple(args.photo.rsplit('|', 1))
        assert key in photos, f'test split 에 없는 사진: {args.photo} (--list 로 확인)'
        candidates = [key]
    else:
        candidates = ranked[:args.tries]
    for key in candidates:
        tiles = sorted(photos[key])
        images = [cv2.imread(str(dataset / 'images' / 'test' / name)) for name in tiles]
        try:
            positions = stitch(images)
        except ValueError as error:
            print(f'건너뜀 {"|".join(key)}: {error}')
            continue
        canvas, coverage = mosaic(images, positions)
        print(f'{"|".join(key)}: 타일 {len(positions)}/{len(tiles)} 연결, {canvas.shape[1]}×{canvas.shape[0]}, '
              f'타일이 덮은 비율 {coverage:.3f} ({time.time() - started:.0f}s)')
        if args.photo or (len(positions) >= 0.9 * len(tiles) and coverage >= 0.9):
            break
    else:
        raise SystemExit('타일 90% 연결·덮은 비율 90% 를 만족하는 사진이 없음 → --photo 로 지정')

    boxes = [box for i, (x, y) in positions.items()
             for box in tile_boxes(dataset / 'labels' / 'test' / (Path(tiles[i]).stem + '.txt'), x, y)]
    objects = merge_boxes(boxes)
    view = (args.size[0] / args.zoom, args.size[1] / args.zoom)
    frames = round(args.seconds * args.fps)
    path = camera_path((canvas.shape[1], canvas.shape[0]), view, frames, args.path)
    seen = visibility(objects, path, view)

    writer = VideoWriter(out, args.size, args.fps)
    for x, y in path:
        matrix = np.float32([[args.zoom, 0, -x * args.zoom], [0, args.zoom, -y * args.zoom]])
        writer.write(cv2.warpAffine(canvas, matrix, args.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    writer.close()
    mosaic_path = out.with_name(out.stem + '_mosaic.jpg')
    cv2.imwrite(str(mosaic_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])

    by_class = lambda keep: {names[c]: n for c, n in sorted(Counter(o[0] for o, s in zip(objects, seen) if keep(s)).items())}
    length = float(np.linalg.norm(path[-1] - path[0]))
    report = {
        'photo': '|'.join(key), 'group': key[0], 'time': key[1], 'split': 'test', 'dataset': str(dataset),
        'mosaic_size': [canvas.shape[1], canvas.shape[0]], 'tile_coverage': round(coverage, 4),
        'tiles': [{'name': tiles[i], 'x': x, 'y': y} for i, (x, y) in sorted(positions.items(), key=lambda kv: kv[1][::-1])],
        'tiles_not_connected': [name for i, name in enumerate(tiles) if i not in positions],
        'video': {'path': str(out), 'size': list(args.size), 'fps': args.fps, 'frames': frames, 'seconds': args.seconds,
                  'zoom': args.zoom, 'path': args.path, 'start': [round(float(v), 1) for v in path[0]],
                  'end': [round(float(v), 1) for v in path[-1]], 'mean_speed_px_per_s': round(length / args.seconds, 1)},
        'gt_note': '타일 라벨을 모자이크 좌표로 옮겨 중복 제거한 근사 정답. fully_visible = 어느 프레임에서든 박스 전체가 화면 안',
        'gt_label_boxes': len(boxes), 'gt_objects_in_mosaic': len(objects),
        'gt_fully_visible': by_class(lambda s: s[0]),
        'gt_partially_visible_only': by_class(lambda s: s[1] and not s[0]),
        'gt_fully_visible_total': sum(1 for s in seen if s[0]),
        'objects': [{'class': names[o[0]], 'box': [round(v, 1) for v in o[1:]], 'fully_visible_frames': s[0],
                     'visible_frames': s[1]} for o, s in zip(objects, seen)],
    }
    out.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'WROTE {out} ({frames} frames, {args.seconds}s, 평균 {report["video"]["mean_speed_px_per_s"]} px/s), '
          f'{out.with_suffix(".json")}, {mosaic_path}')
    print(f'정답 물체 {len(objects)}개 (라벨 박스 {len(boxes)}개 중복 제거), 화면에 다 들어온 것 '
          f'{report["gt_fully_visible_total"]}개: {report["gt_fully_visible"]}')


# ---------------------------------------------------------------- self-test

def self_test():
    """합성 사진을 400px 간격 타일로 잘라 (JPEG 재압축·섞기·빈칸·다른 사진 타일 포함) 위치 복원·정답 중복 제거·경로 점검."""
    rng = np.random.default_rng(0)
    texture = lambda: cv2.GaussianBlur(cv2.resize(rng.integers(0, 256, (400, 500, 3), np.uint8), (2000, 1600),
                                                  interpolation=cv2.INTER_CUBIC), (0, 0), 1.5)
    photo, other = texture(), texture()
    truth = {(x, y) for x in (0, 400, 800) for y in (0, 400, 800)} - {(800, 800)}  # 오른쪽 아래 타일 없음 → 빈칸
    jpeg = lambda image: cv2.imdecode(cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
    tiles = [((x, y), jpeg(photo[y:y + 800, x:x + 1200])) for x, y in sorted(truth)]
    tiles.append((None, jpeg(other[0:800, 0:1200])))  # 같은 시각 다른 사진의 타일 → 이어지면 안 됨
    order = rng.permutation(len(tiles))
    images = [tiles[i][1] for i in order]
    positions = stitch(images)
    assert {tiles[order[i]][0]: p for i, p in positions.items()} == {p: p for p in truth}, positions
    canvas, coverage = mosaic(images, positions)
    assert canvas.shape == photo.shape and abs(coverage - (1 - 400 * 400 / (2000 * 1600))) < 1e-6, coverage
    assert cv2.absdiff(canvas[:1200, :1600], photo[:1200, :1600]).mean() < MAX_DIFF  # JPEG 오차 수준

    with tempfile.TemporaryDirectory() as tmp:
        label = Path(tmp) / 'tile.txt'
        label.write_text('2 0.5 0.5 0.1 0.1\n', encoding='utf-8')
        boxes = tile_boxes(label, 400, 0)
    assert boxes == [(2, 940.0, 360.0, 1060.0, 440.0, (400, 0, 1600, 800))], boxes
    a, b, d, e = (0, 0, 1200, 800), (400, 0, 1600, 800), (1600, 0, 2800, 800), (1200, 0, 2400, 800)  # 타일 영역
    objects = merge_boxes([
        (2, 500, 100, 560, 140, a), (2, 500, 100, 560, 140, b),            # 두 타일에 같은 박스
        (2, 1150, 300, 1200, 340, a), (2, 1150, 300, 1230, 340, b),        # 타일 a 경계에서 잘린 박스 + 온전한 박스
        (5, 500, 100, 560, 140, a),                                        # 같은 자리 다른 클래스 → 따로
        (2, 600, 500, 640, 540, a), (2, 630, 530, 670, 570, a),            # 살짝 겹친 다른 물체 → 따로
        (2, 900, 600, 1200, 700, a), (2, 900, 600, 1600, 700, b),          # 타일 넷에 걸친 긴 밧줄 → 하나
        (2, 1200, 600, 2000, 700, e), (2, 1600, 600, 2000, 700, d)])
    assert objects == [(2, 500, 100, 560, 140), (2, 600, 500, 640, 540), (2, 630, 530, 670, 570),
                       (2, 900, 600, 2000, 700), (2, 1150, 300, 1230, 340), (5, 500, 100, 560, 140)], objects

    view = (640, 360)
    path = camera_path((2000, 1600), view, 120)
    assert np.allclose(path[0], (0, 0)) and np.allclose(path[-1], (1360, 1240))
    assert (np.diff(path, axis=0) >= 0).all(), '한 방향으로만 움직여야 함'
    seen = visibility([(0, 900, 750, 960, 800), (0, 1900, 10, 1950, 60), (0, 0, 300, 50, 380)], path, view)
    assert seen[0][0] and seen[0][1][0] <= seen[0][0][0], seen   # 가운데 물체는 다 보임
    assert seen[1] == (None, None), seen                          # 오른쪽 위 구석은 대각선 경로에서 안 보임
    assert seen[2][0] is None and seen[2][1] == [0, seen[2][1][1]], seen  # 화면 아래 걸친 물체는 일부만
    heavy = {'torch', 'ultralytics'} & set(sys.modules)
    assert not heavy, f'self-test 가 무거운 모듈을 불러옴: {heavy}'
    print(f'SELF-TEST OK: 타일 {len(positions)}/{len(images)} 복원 (다른 사진 타일 제외), 덮은 비율 {coverage:.3f}, '
          f'정답 박스 11개 → 물체 {len(objects)}개')


if __name__ == '__main__':
    size = lambda text: tuple(int(v) for v in text.lower().split('x'))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dataset', default=str(DATASET))
    parser.add_argument('--photo', help="'그룹|시각' 예: 'coastal|2021-10-12|Phantom4Pro|12:13:13' (기본: 자동 선택)")
    parser.add_argument('--list', type=int, default=0, help='타일이 많은 후보 사진 N개만 출력')
    parser.add_argument('--tries', type=int, default=5, help='자동 선택 시 시도할 후보 수')
    parser.add_argument('--out', default=str(ROOT / 'demo' / 'flyover.mp4'))
    parser.add_argument('--size', type=size, default=(1280, 720), help='영상 크기 WxH')
    parser.add_argument('--fps', type=float, default=30.0)
    parser.add_argument('--seconds', type=float, default=30.0)
    parser.add_argument('--zoom', type=float, default=1.0, help='모자이크 1px 당 영상 px (1 = 원본 해상도, 학습 타일과 같은 축척)')
    parser.add_argument('--path', choices=['diagonal', 'horizontal'], default='diagonal')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        main(args)
