"""실시간 추적 시연: 영상·웹캠·이미지 묶음 → YOLO + ByteTrack 으로 쓰레기를 추적해 물체마다 한 번만 센다.

트랙이 화면 가장자리에 닿지 않고 온전히 보인 프레임이 --min-hits(기본 3) 이상이어야 센다. 한두 프레임 깜빡인
오탐을 거르고, 화면 밖으로 나가며 잘린 물체가 새 ID 로 다시 잡혀 두 번 세지는 것도 막는다.
트랙의 클래스는 프레임마다 받은 클래스의 신뢰도 합이 가장 큰 것. 클래스 이름은 항상 model.names 에서 읽는다.
화면: 클래스·ID 박스, 클래스별 누적 고유 개수·합계·FPS. OpenCV putText 는 한글을 못 그려서 글자는 PIL 과
시스템 한글 글꼴(fc-list :lang=ko)로 그리고, 글꼴이 없으면 영문 클래스명을 쓴다.
출력: --save 주석 영상(mp4, ffmpeg 가 있으면 H.264), --show 실시간 창(화면이 없으면 건너뜀),
      요약 JSON(--json, 기본 = 저장 영상 옆 .json 또는 demo/track_summary.json) + 한 줄 요약 출력.

사용법
  python scripts/make_demo_video.py                     # 시연 영상 demo/flyover.mp4 먼저 만들기
  python scripts/track_demo.py --source demo/flyover.mp4 --show --realtime --half --save demo/flyover_tracked.mp4
  python scripts/track_demo.py --source 0 --show        # 웹캠
  python scripts/track_demo.py --source 'frames/*.jpg' --fps 5 --save out.mp4   # 이미지 묶음 (파일명 자연 정렬)
  python scripts/track_demo.py --self-test              # 모델·GPU 없이 개수 세기·글꼴·그리기·영상 쓰기 점검
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FINAL_WEIGHTS = ROOT / 'models' / 'marine_waste_full_final.pt'
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
WINDOW = 'marine waste tracking'
# build_dashboard.KO 와 같음
KO = {'Glass': '유리류', 'Metal': '금속류', 'Net': '폐그물·통발', 'PET_Bottle': 'PET병',
      'Plastic_Buoy': '플라스틱 부표', 'Plastic_Buoy_China': '중국기인 부표',
      'Plastic_ETC': '기타 플라스틱', 'Rope': '밧줄', 'Styrofoam_Box': '스티로폼 상자',
      'Styrofoam_Buoy': '스티로폼 부표', 'Styrofoam_Piece': '스티로폼 파편'}
TEXT = {'ko': {'title': '해양쓰레기 실시간 추적', 'total': '합계', 'frame': '프레임',
               'note': '{n}프레임 이상 온전히 보인 물체만 집계'},
        'en': {'title': 'Marine debris tracking', 'total': 'Total', 'frame': 'frame',
               'note': 'counted after {n}+ frames fully in view'}}
# 클래스 번호별 색 (BGR)
COLORS = [(0, 140, 255), (0, 215, 255), (255, 255, 0), (60, 200, 60), (255, 120, 40), (203, 102, 255),
          (170, 230, 0), (255, 0, 200), (235, 235, 235), (40, 40, 255), (180, 80, 140)]


def color(class_id):
    return COLORS[class_id % len(COLORS)]


# ---------------------------------------------------------------- 개수 세기 (순수 로직)

class TrackCounter:
    """트랙 ID 별 기록. 박스가 화면 가장자리 edge px 안에 닿지 않은 프레임(inside) 수가 min_hits 이상인 트랙만 센다.
    가장자리 조건이 없으면 화면 밖으로 나가며 잘린 물체가 새 ID 로 몇 프레임 다시 잡혀 두 번 세진다."""

    def __init__(self, min_hits=3, edge=4):
        self.min_hits, self.edge = min_hits, edge
        self.tracks = {}

    def update(self, frame, detections, size=None):
        """detections: 한 프레임의 [(track_id, class_id, conf, (x1, y1, x2, y2)), ...], size: 프레임 (폭, 높이)."""
        for track_id, class_id, conf, box in detections:
            track = self.tracks.setdefault(track_id, {'first': frame, 'last': frame, 'hits': 0, 'inside': 0,
                                                      'votes': Counter(), 'max_conf': 0.0, 'best': (False, -1.0)})
            x1, y1, x2, y2 = box
            inside = size is None or (x1 >= self.edge and y1 >= self.edge and
                                      x2 <= size[0] - self.edge and y2 <= size[1] - self.edge)
            track['last'] = frame
            track['hits'] += 1
            track['inside'] += inside
            track['votes'][class_id] += conf
            track['max_conf'] = max(track['max_conf'], conf)
            if (inside, conf) > track['best']:  # 대표 박스: 온전히 보인 프레임 중 신뢰도가 가장 높은 것
                track['best'], track['best_frame'], track['best_box'] = (inside, conf), frame, [float(v) for v in box]

    def class_of(self, track_id):
        return self.tracks[track_id]['votes'].most_common(1)[0][0]

    def counted(self, track_id):
        return self.tracks[track_id]['inside'] >= self.min_hits

    def counts(self):
        """{class_id: 고유 개수} — 센 트랙만."""
        return Counter(self.class_of(i) for i in self.tracks if self.counted(i))

    def summary(self, names):
        counts = self.counts()
        tracks = [{'id': i, 'class': names[self.class_of(i)], 'class_id': self.class_of(i), 'counted': self.counted(i),
                   'first_frame': t['first'], 'last_frame': t['last'], 'hits': t['hits'], 'inside_hits': t['inside'],
                   'max_conf': round(t['max_conf'], 4), 'best_frame': t['best_frame'],
                   'best_box': [round(v, 1) for v in t['best_box']]}
                  for i, t in sorted(self.tracks.items())]
        return {'counts': {name: counts[class_id] for class_id, name in names.items()},
                'total': sum(counts.values()), 'tracks_seen': len(tracks),
                'tracks_not_counted': sum(not t['counted'] for t in tracks), 'tracks': tracks}


# ---------------------------------------------------------------- 입력

def natural_key(path):
    """'f2.jpg' < 'f10.jpg'. 폴더가 달라도 파일 이름 순서가 먼저."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', Path(path).name)], str(path)


def read_capture(capture):
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame
    finally:
        capture.release()


def read_images(files):
    for path in files:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f'WARN 이미지를 못 읽어 건너뜀: {path}')
            continue
        yield frame


def open_source(source, fps):
    """→ (프레임 iterator, fps, 프레임 수 또는 0). 숫자 = 웹캠, 폴더·글롭 = 이미지 묶음, 나머지 = 영상 파일."""
    if source.isdigit():
        capture = cv2.VideoCapture(int(source))
        assert capture.isOpened(), f'웹캠 {source} 을 열 수 없음'
        return read_capture(capture), capture.get(cv2.CAP_PROP_FPS) or fps, 0
    path = Path(source)
    if path.is_dir() or any(c in source for c in '*?['):
        files = path.iterdir() if path.is_dir() else map(Path, glob.glob(source))
        files = sorted((f for f in files if f.suffix.lower() in IMAGE_SUFFIXES), key=natural_key)
        assert files, f'이미지가 없음: {source}'
        return read_images(files), fps, len(files)
    assert path.is_file(), f'입력 없음: {source}'
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), f'영상을 열 수 없음: {source}'
    return read_capture(capture), capture.get(cv2.CAP_PROP_FPS) or fps, int(capture.get(cv2.CAP_PROP_FRAME_COUNT))


def default_weights():
    """models/marine_waste_full_final.pt, 없으면 models/*.pt·runs/*/weights/best.pt 중 가장 최근 것."""
    if FINAL_WEIGHTS.is_file():
        return FINAL_WEIGHTS
    found = list((ROOT / 'models').glob('*.pt')) + list((ROOT / 'runs').glob('*/weights/best.pt'))
    assert found, '가중치를 찾지 못함 (--weights 로 지정)'
    return max(found, key=lambda p: p.stat().st_mtime)


# ---------------------------------------------------------------- 출력

class VideoWriter:
    """ffmpeg 가 있으면 H.264(yuv420p, 브라우저·PPT 재생 가능), 없으면 OpenCV mp4v. 크기가 다른 프레임은 맞춰 줄인다."""

    def __init__(self, path, size, fps):
        self.path, self.size = Path(path), size
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.process = self.writer = None
        if shutil.which('ffmpeg'):
            command = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                       '-s', f'{size[0]}x{size[1]}', '-r', f'{fps:.3f}', '-i', '-', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                       '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
                       '-movflags', '+faststart', '-threads', '4', str(self.path)]
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE)
        else:
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
            assert self.writer.isOpened(), f'영상을 쓸 수 없음: {self.path}'

    def write(self, frame):
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        if self.process:
            self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.writer.write(frame)

    def close(self):
        if self.process:
            self.process.stdin.close()
            assert self.process.wait() == 0, f'ffmpeg 실패: {self.path}'
        else:
            self.writer.release()


def find_font(path=None):
    """한글 글꼴 (경로, ttc 번호). --font > fc-list :lang=ko (KR·Sans·Bold 우선) > Windows·macOS 기본. 없으면 None."""
    if path:
        return str(path), 0
    try:
        listing = subprocess.run(['fc-list', ':lang=ko', '--format', '%{file}|%{index}|%{family}|%{style}\n'],
                                 capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        listing = ''
    fonts = [line.split('|') for line in listing.splitlines() if line.count('|') == 3]
    if fonts:
        file, index, family, style = max(fonts, key=lambda f: ('KR' in f[2], 'Sans' in f[2] and 'Mono' not in f[2],
                                                                'Bold' in f[3], f[0]))
        return file, int(index or 0)
    for candidate in ('C:/Windows/Fonts/malgunbd.ttf', 'C:/Windows/Fonts/malgun.ttf',
                      '/System/Library/Fonts/AppleSDGothicNeo.ttc'):
        if Path(candidate).is_file():
            return candidate, 0
    return None


class Overlay:
    """박스·ID·클래스별 누적 고유 개수·합계·FPS 를 그린다. 박스는 OpenCV, 글자는 PIL (BGR 배열에 BGR 색 그대로)."""

    def __init__(self, names, min_hits, font=None):
        self.names, self.min_hits = names, min_hits
        self.font_file = find_font(font)
        self.korean = self.font_file is not None
        self.labels = {i: KO.get(n, n) if self.korean else n for i, n in names.items()}
        self.text = TEXT['ko' if self.korean else 'en']
        self.fonts = {}

    def font(self, size):
        if size not in self.fonts:
            self.fonts[size] = (ImageFont.truetype(self.font_file[0], size, index=self.font_file[1]) if self.korean
                                else ImageFont.load_default(size))
        return self.fonts[size]

    def draw(self, frame, tracked, counter, fps, frame_index):
        height, width = frame.shape[:2]
        s = height / 720
        for track_id, class_id, conf, box in tracked:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color(class_id), max(1, round((3 if counter.counted(track_id) else 1) * s)))
        tag, body, title = self.font(round(17 * s)), self.font(round(21 * s)), self.font(round(23 * s))
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        for track_id, class_id, conf, box in tracked:
            text = f'{self.labels.get(class_id, class_id)} #{track_id}'
            x1, y1, y2 = int(box[0]), int(box[1]), int(box[3])
            w, h = draw.textlength(text, font=tag) + 8 * s, 22 * s
            top = y1 - h if y1 - h >= 0 else y2
            fill = color(class_id)
            draw.rectangle([x1, top, x1 + w, top + h], fill=fill)
            ink = (0, 0, 0) if sum(fill) > 380 else (255, 255, 255)
            draw.text((x1 + 4 * s, top + h / 2), text, fill=ink, font=tag, anchor='lm')
        frame = np.array(image)

        # 왼쪽 위 패널: 박스·라벨 위에 덮어 그린다 (패널 영역만 PIL 로 다시 그림)
        rows = sorted(counter.counts().items(), key=lambda kv: (-kv[1], kv[0]))
        line, pad = round(28 * s), round(12 * s)
        panel_width, panel_height = min(width, round(310 * s)), min(height, pad * 2 + line * (len(rows) + 4))
        panel = Image.fromarray((frame[:panel_height, :panel_width] * 0.3).astype(np.uint8))
        draw = ImageDraw.Draw(panel)
        y = pad + line / 2
        draw.text((pad, y), self.text['title'], fill=(255, 255, 255), font=title, anchor='lm')
        for class_id, count in rows:
            y += line
            draw.rectangle([pad, y - 7 * s, pad + 14 * s, y + 7 * s], fill=color(class_id))
            draw.text((pad + 24 * s, y), self.labels.get(class_id, str(class_id)), fill=(255, 255, 255), font=body, anchor='lm')
            draw.text((panel_width - pad, y), str(count), fill=(255, 255, 255), font=body, anchor='rm')
        y += line
        total = sum(count for _, count in rows)
        draw.text((pad, y), self.text['total'], fill=(0, 255, 255), font=title, anchor='lm')
        draw.text((panel_width - pad, y), str(total), fill=(0, 255, 255), font=title, anchor='rm')
        y += line
        draw.text((pad, y), f'FPS {fps:.1f} · {self.text["frame"]} {frame_index}', fill=(200, 200, 200), font=body, anchor='lm')
        y += line
        draw.text((pad, y), self.text['note'].format(n=self.min_hits), fill=(170, 170, 170), font=tag, anchor='lm')
        frame[:panel_height, :panel_width] = np.asarray(panel)
        return frame


def can_show():
    """리눅스에서 DISPLAY 없이 cv2.imshow 를 부르면 Qt 가 프로세스를 abort 시킨다 → 미리 확인."""
    return not sys.platform.startswith('linux') or bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))


# ---------------------------------------------------------------- 실행

def run(args):
    import torch
    from ultralytics import YOLO

    weights = Path(args.weights) if args.weights else default_weights()
    assert weights.is_file(), f'가중치 없음: {weights}'
    device = args.device or ('0' if torch.cuda.is_available() else 'cpu')
    model = YOLO(str(weights))
    names = {int(i): n for i, n in model.names.items()}
    frames, fps, frame_count = open_source(args.source, args.fps)
    print(f'weights {weights} | device {device} | source {args.source} ({frame_count or "?"} frames, {fps:.1f} fps)')

    counter = TrackCounter(args.min_hits, args.edge)
    overlay = Overlay(names, args.min_hits, args.font)
    if not overlay.korean:
        print('WARN 한글 글꼴이 없어 영문 클래스명으로 표시 (--font 로 지정 가능)')
    show = args.show and can_show()
    if args.show and not show:
        print('WARN 화면(DISPLAY)이 없어 --show 를 건너뜀')
    json_path = Path(args.json) if args.json else (Path(args.save).with_suffix('.json') if args.save
                                                    else ROOT / 'demo' / 'track_summary.json')
    writer, size, fps_ema, times, done = None, None, 0.0, [], 0
    precision = {'quantize': 16} if args.half else {}  # ultralytics 8.4 는 half 대신 quantize (CPU 에선 FP32)
    started_at = datetime.now().astimezone().isoformat(timespec='seconds')
    last = time.perf_counter()
    try:
        for index, frame in enumerate(frames):
            if args.max_frames and index >= args.max_frames:
                break
            if args.width and frame.shape[1] != args.width:
                frame = cv2.resize(frame, (args.width, round(frame.shape[0] * args.width / frame.shape[1])),
                                   interpolation=cv2.INTER_AREA)
            size = size or (frame.shape[1], frame.shape[0])
            result = model.track(frame, persist=True, tracker=args.tracker, imgsz=args.imgsz, conf=args.conf,
                                 device=device, rect=False, verbose=False, **precision)[0]
            boxes, tracked = result.boxes, []
            if boxes is not None and boxes.id is not None:  # 추적이 아직 없으면 id 가 없음 → 그리지도 세지도 않음
                tracked = list(zip(boxes.id.int().tolist(), boxes.cls.int().tolist(), boxes.conf.tolist(),
                                   boxes.xyxy.tolist()))
            counter.update(index, tracked, size=(frame.shape[1], frame.shape[0]))
            frame = overlay.draw(frame, tracked, counter, fps_ema, index)
            if args.save:
                writer = writer or VideoWriter(args.save, size, fps)
                writer.write(frame)
            if show:
                try:
                    if index == 0:
                        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    cv2.imshow(WINDOW, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error as error:
                    print(f'WARN 창을 띄울 수 없어 --show 를 끔: {error}')
                    show = False
            elapsed = time.perf_counter() - last  # 읽기·추론·추적·그리기·쓰기·표시 (실시간 맞춤 대기는 제외)
            if index:  # 첫 프레임은 모델 준비 시간이 섞여 평균에서 뺀다
                times.append(elapsed)
            fps_ema = 1 / elapsed if fps_ema == 0 else 0.9 * fps_ema + 0.1 / elapsed
            done += 1
            if args.realtime and fps and elapsed < 1 / fps:
                time.sleep(1 / fps - elapsed)
            last = time.perf_counter()
    except KeyboardInterrupt:
        print('중단 — 지금까지 결과를 저장')
    finally:
        if writer:
            writer.close()
        if show:
            cv2.destroyAllWindows()

    summary = {'source': args.source, 'weights': str(weights), 'model_version': weights.stem, 'names': names,
               'device': device, 'half': args.half, 'imgsz': args.imgsz, 'conf': args.conf, 'tracker': args.tracker,
               'min_hits': args.min_hits, 'edge': args.edge, 'started_at': started_at, 'frames': done,
               'frame_size': list(size) if size else None, 'source_fps': round(fps, 3),
               'mean_fps': round(len(times) / sum(times), 2) if times else None,
               'saved_video': args.save, **counter.summary(names)}
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    counts = ' '.join(f'{n}={c}' for n, c in sorted(summary['counts'].items(), key=lambda kv: -kv[1]) if c)
    print(f'SUMMARY frames={done} mean_fps={summary["mean_fps"]} total={summary["total"]} '
          f'(tracks {summary["tracks_seen"]}, not counted {summary["tracks_not_counted"]}) {counts} -> {json_path}')
    return summary


# ---------------------------------------------------------------- self-test

def self_test():
    """개수 세기·최소 길이·클래스 투표·자연 정렬·한글 글꼴·그리기·영상 쓰기 점검 (모델·GPU 불필요)."""
    counter = TrackCounter(min_hits=3)
    box = (10, 10, 50, 50)
    history = []
    for frame in range(10):
        detections = [(1, 2, 0.9, box)]                       # 10프레임 내내 → 셈
        if frame in (3, 4):
            detections.append((2, 5, 0.3, box))               # 2프레임 깜빡임 → 안 셈
        if frame in (0, 5, 9):
            detections.append((3, 4, 0.6, box))               # 띄엄띄엄 3번 → 셈 (끊겨도 같은 ID 면 한 물체)
        if frame in (6, 7, 8):
            detections.append((4, (0, 0, 1)[frame - 6], (0.5, 0.4, 0.8)[frame - 6], box))  # 클래스 투표 0.9 vs 0.8 → 0
        counter.update(frame, detections)
        history.append(sum(counter.counts().values()))
    assert history == [0, 0, 1, 1, 1, 1, 1, 1, 2, 3], history  # 3번째로 잡힌 프레임부터 셈, 누적이라 줄지 않음
    assert counter.counts() == Counter({2: 1, 4: 1, 0: 1}), counter.counts()
    names = {i: f'c{i}' for i in range(6)}
    summary = counter.summary(names)
    assert summary['total'] == 3 and summary['tracks_seen'] == 4 and summary['tracks_not_counted'] == 1, summary
    assert summary['counts'] == {'c0': 1, 'c1': 0, 'c2': 1, 'c3': 0, 'c4': 1, 'c5': 0}
    track3 = next(t for t in summary['tracks'] if t['id'] == 3)
    assert (track3['first_frame'], track3['last_frame'], track3['hits']) == (0, 9, 3), track3
    json.dumps(summary)
    assert TrackCounter(min_hits=1).counts() == Counter()
    edge = TrackCounter(min_hits=3, edge=4)
    for frame in range(6):
        edge.update(frame, [(5, 1, 0.9, (0, 10, 30, 50)),                     # 내내 왼쪽 가장자리에 걸침 → 안 셈
                            (6, 1, 0.9, (90, 10, 100, 50) if frame < 3 else (60, 10, 90, 50)),  # 들어와 3번 온전히 → 셈
                            (7, 1, 0.9, (40, 40, 60, 60) if frame == 2 else (0, 40, 20, 60))], size=(100, 100))
        assert edge.counted(6) == (frame == 5)
    assert edge.counts() == Counter({1: 1}) and not edge.counted(5) and not edge.counted(7)  # 7: 온전히 1번뿐
    assert edge.tracks[6]['best_box'] == [60, 10, 90, 50], '대표 박스는 잘리지 않은 프레임에서'

    files = ['b/f10.jpg', 'a/f2.jpg', 'c/f1.jpg', 'a/f2_x.jpg']
    assert sorted(files, key=natural_key) == ['c/f1.jpg', 'a/f2.jpg', 'a/f2_x.jpg', 'b/f10.jpg']

    overlay = Overlay({i: n for i, n in enumerate(KO)}, 3)
    if overlay.korean:  # 진짜 한글 글리프인지 (없는 글자는 똑같은 네모로 그려짐)
        font = overlay.font(24)
        assert np.asarray(font.getmask('가')).tobytes() != np.asarray(font.getmask('나')).tobytes(), overlay.font_file
    frame = np.full((360, 640, 3), 90, np.uint8)
    before = frame.copy()
    tracked = [(1, 3, 0.9, (100, 120, 220, 200)), (7, 0, 0.5, (400, 5, 470, 60))]
    counter.update(10, tracked)
    drawn = overlay.draw(frame, tracked, counter, 12.3, 10)
    assert drawn.shape == before.shape and drawn.dtype == np.uint8 and (drawn != before).any()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / '영상 test.mp4'
        writer = VideoWriter(path, (64, 48), 10)
        for i in range(5):
            writer.write(np.full((48, 64, 3), i * 40, np.uint8))
        writer.write(np.zeros((96, 128, 3), np.uint8))  # 크기가 달라도 맞춰 씀
        writer.close()
        frames, _, count = open_source(str(path), 30)
        assert len(list(frames)) == 6, count
        for value in (10, 2, 1):  # 이미지 묶음은 자연 정렬 순서로 읽는다
            cv2.imwrite(str(Path(tmp) / f'f{value}.png'), np.full((8, 8, 3), value, np.uint8))
        frames, _, count = open_source(str(Path(tmp) / 'f*.png'), 30)
        assert count == 3 and [int(f[0, 0, 0]) for f in frames] == [1, 2, 10]
    heavy = {'torch', 'ultralytics'} & set(sys.modules)
    assert not heavy, f'self-test 가 무거운 모듈을 불러옴: {heavy}'
    print(f'SELF-TEST OK: 누적 개수 {history}, 글꼴 {overlay.font_file or "없음(영문)"}, '
          f'영상 쓰기 {"ffmpeg H.264" if shutil.which("ffmpeg") else "OpenCV mp4v"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--source', help='영상 파일, 웹캠 번호(0), 이미지 폴더 또는 글롭(따옴표로)')
    parser.add_argument('--weights', help=f'기본: {FINAL_WEIGHTS.relative_to(ROOT)}, 없으면 가장 최근 best.pt')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--conf', type=float, default=0.1, help='ByteTrack 은 0.1~0.25 저신뢰 박스로 트랙을 잇는다')
    parser.add_argument('--device', help='기본: CUDA 가 있으면 0, 없으면 cpu')
    parser.add_argument('--half', action='store_true', help='FP16 (GPU 만)')
    parser.add_argument('--tracker', default='bytetrack.yaml')
    parser.add_argument('--min-hits', type=int, default=3, help='온전히 보인 프레임이 이 수 이상인 트랙만 센다')
    parser.add_argument('--edge', type=int, default=4, help='화면 가장자리 이 px 안에 닿은 박스는 온전히 보인 것으로 안 침 (0 = 끔)')
    parser.add_argument('--fps', type=float, default=30.0, help='이미지 묶음·fps 를 모르는 입력의 fps')
    parser.add_argument('--width', type=int, default=0, help='입력 프레임을 이 폭으로 줄임 (0 = 그대로)')
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--save', help='주석 영상 경로 (.mp4)')
    parser.add_argument('--json', help='요약 JSON 경로')
    parser.add_argument('--show', action='store_true', help='실시간 창 (q·ESC 로 종료)')
    parser.add_argument('--realtime', action='store_true', help='원본 fps 보다 빨리 돌면 기다려 원래 속도로 재생')
    parser.add_argument('--font', help='한글 글꼴 파일')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        assert args.source, '--source 가 필요함'
        run(args)
