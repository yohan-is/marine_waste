"""외부 공개 데이터로 도메인 밖(out-of-domain) 일반화 평가.

AI Hub 해안 오염물질로만 학습한 모델을 data/external 의 공개 데이터셋에 돌려 세 가지를 잰다.
  1) 클래스 무관 '쓰레기 vs 배경' 탐지: 모든 유효 GT·모든 예측을 한 클래스로 보고 AP50, conf 0.25 의 P/R·오탐/장
  2) 매핑 클래스 지표: 외부 클래스 → 우리 클래스(또는 합친 상위 클래스)로 겹치는 부분만 AP50·P/R
  3) 하드 네거티브: 객체 없는 장면의 오탐/장, BeachLitter 마스크 영역(자연 표착물·생물·모래·바다 등)별 오탐/장
외부 라벨은 data/external_eval/<이름>/ 에 YOLO 형식(images/ 심볼릭 링크, labels/, ignore/, data.yaml,
manifest.json)으로 바꾼다. 무시 영역·상위 클래스·예측 재매핑은 ultralytics val 이 지원하지 않으므로 매칭·AP 는
이 파일에서 계산한다 (AP 보간은 ultralytics compute_ap 와 같음).

data/external 은 내려받은 신뢰할 수 없는 데이터다: 읽기만 하고 python -I 로 실행한다.

사용법
  python -I scripts/eval_external.py --self-test           # 모델·GPU·데이터 없이 매칭·AP·변환 점검
  python -I scripts/eval_external.py --weights models/marine_waste_full_final.pt              # → runs/external_eval.*
  CUDA_VISIBLE_DEVICES= python -I scripts/eval_external.py --weights w.pt --device cpu --limit 30
      # → runs/external_eval_smoke.* (데이터셋당 30장, 최종 수치 아님)
"""

import argparse
import ast
import csv
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / 'data' / 'external'
OUT_ROOT = ROOT / 'data' / 'external_eval'
AIHUB = ROOT / 'data' / 'processed' / 'aihub_full_grouped'  # 통제군: AI Hub test 분할 원본
RUNS = ROOT / 'runs'
NAMES = ['Plastic_Buoy', 'Rope', 'PET_Bottle', 'Net', 'Metal', 'Styrofoam_Piece', 'Glass', 'Plastic_ETC',
         'Styrofoam_Buoy', 'Plastic_Buoy_China', 'Styrofoam_Box']  # 점검용. 평가 때는 model.names 를 쓴다
SEED = 2026
CONF_AP = 0.001     # AP 계산용 (ultralytics val 과 같음)
CONF_OP = 0.25      # 운영점: P/R·오탐/장 (대시보드 기준)
NMS_IOU = 0.7       # ultralytics 기본. 클래스 무관 모드는 이 값으로 클래스 무관 NMS 를 한 번 더
MAX_DET = 300
IOU_MATCH = 0.5
IGNORE_IOA = 0.5    # 예측 면적의 50% 이상이 무시 영역 안이면 TP·FP 어느 쪽에도 넣지 않음 (COCO crowd 규칙)
MIN_GT_PX = 10      # imgsz 로 줄인 뒤 짧은 변이 이보다 작은 GT 는 무시 (AI Hub 학습 박스의 하위 1% ≈ 10px)
ART_FRAC = 0.1      # BeachLitter: 박스 안 Artificial Litter 비율이 이 이상이면 쓰레기 위 예측 (오탐 아님)
BUILD_VERSION = 2
ANY = '*'           # 클래스 정보 없는 1클래스 데이터: 클래스 무관 모드만

PLASTIC_BUOYS = ('Plastic_Buoy', 'Plastic_Buoy_China')
ALL_BUOYS = ('Plastic_Buoy', 'Styrofoam_Buoy', 'Plastic_Buoy_China')
STYROFOAM = ('Styrofoam_Piece', 'Styrofoam_Buoy', 'Styrofoam_Box')
ONE = {name: (name,) for name in NAMES}


# ---------------------------------------------------------------- 외부 라벨 읽기 (정규화 xyxy)

def clip01(x1, y1, x2, y2):
    return tuple(min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))


def yaml_names(path):
    """data.yaml 의 names: 인라인 리스트, '- 이름' 목록, 'k: 이름' 사전 (PyYAML 없이)."""
    lines = path.read_text(encoding='utf-8').splitlines()
    for index, line in enumerate(lines):
        if not line.startswith('names:'):
            continue
        rest = line[len('names:'):].strip()
        if rest:
            return [str(name) for name in ast.literal_eval(rest)]
        names = []
        for item in lines[index + 1:]:
            found = re.match(r'^(?:\s*-\s*|\s+\d+:\s*)(.+?)\s*$', item)
            if not found:
                break
            names.append(found.group(1).strip('\'"'))
        return names
    raise AssertionError(f'names 없음: {path}')


def yolo_boxes(label_path, names):
    """YOLO bbox 또는 YOLO-seg 폴리곤 줄 → [(외부 클래스, x1, y1, x2, y2)]. 파일이 없으면 빈 라벨."""
    if not label_path.is_file():
        return []
    boxes = []
    for line in label_path.read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if not parts:
            continue
        values = [float(value) for value in parts[1:]]
        if len(values) == 4:
            cx, cy, w, h = values
            box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        else:
            assert len(values) >= 6 and len(values) % 2 == 0, f'알 수 없는 라벨 줄: {label_path}: {line[:60]}'
            xs, ys = values[0::2], values[1::2]
            box = (min(xs), min(ys), max(xs), max(ys))
        boxes.append((names[int(parts[0])], *clip01(*box)))
    return boxes


def coco_records(json_path, image_dir):
    """COCO json → [{image, boxes}]. file_name 은 파일 이름만 쓴다 (경로 조작 방지)."""
    data = json.loads(json_path.read_text(encoding='utf-8'))
    cats = {cat['id']: cat['name'] for cat in data['categories']}
    images = {image['id']: image for image in data['images']}
    boxes = {image_id: [] for image_id in images}
    for ann in data['annotations']:
        image = images[ann['image_id']]
        x, y, w, h = ann['bbox']
        W, H = image['width'], image['height']
        boxes[ann['image_id']].append((cats[ann['category_id']], *clip01(x / W, y / H, (x + w) / W, (y + h) / H)))
    return [{'image': image_dir / Path(image['file_name']).name, 'boxes': boxes[image_id]}
            for image_id, image in images.items()]


def hawaii_records(csv_path, image_dir, chip=640):
    """filename,xmin,ymin,xmax,ymax,class,label (640×640 칩 픽셀) → [{image, boxes}]."""
    boxes = {}
    with csv_path.open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            box = [float(row[key]) / chip for key in ('xmin', 'ymin', 'xmax', 'ymax')]
            boxes.setdefault(Path(row['filename']).name, []).append((row['label'], *clip01(*box)))
    return [{'image': image_dir / name, 'boxes': items} for name, items in boxes.items()]


def load_ucwd():
    """UCWD test 중 해변 드론 DJI*·VID* 만. CD*(AI Hub 원본)와 batch·camera·photo·GOPR(UAVVaste 도시·공원) 제외."""
    base = EXT / 'ucwd' / 'UCWD.yolo'
    names = yaml_names(base / 'data.yaml')
    return [{'image': image, 'boxes': yolo_boxes(base / 'test' / 'labels' / f'{image.stem}.txt', names)}
            for image in sorted((base / 'test' / 'images').iterdir()) if re.match(r'(DJI|VID)_', image.name)]


def aihub_ctrl_pairs():
    """UCWD CD_<id> 중 AI Hub test 분할에 있는 것 → (AI Hub 이미지, AI Hub 라벨, UCWD 라벨)."""
    base = EXT / 'ucwd' / 'UCWD.yolo'
    pairs = []
    for label in sorted(base.glob('*/labels/CD_*.txt')):
        found = re.match(r'CD_(\d+)_jpg\.rf\.', label.name)
        image = AIHUB / 'images' / 'test' / f'coastal_CD_{found.group(1)}.jpg' if found else None
        if image is not None and image.is_file():
            pairs.append((image, AIHUB / 'labels' / 'test' / f'{image.stem}.txt', label))
    assert pairs or not AIHUB.is_dir(), 'UCWD CD_* 중 AI Hub test 에 있는 이미지가 없음'
    return pairs


def load_aihub_ctrl():
    names = yaml_names(AIHUB / 'dataset.yaml')
    return [{'image': image, 'boxes': yolo_boxes(aihub, names)} for image, aihub, _ in aihub_ctrl_pairs()]


def load_ucwd_aihub_ctrl():
    names = yaml_names(EXT / 'ucwd' / 'UCWD.yolo' / 'data.yaml')
    return [{'image': image, 'boxes': yolo_boxes(ucwd, names)} for image, _, ucwd in aihub_ctrl_pairs()]


def load_tun():
    base = EXT / 'tun_med_mar_uav_litter' / 'Data'
    names = yaml_names(base / 'data.yaml')
    return [{'image': image, 'boxes': yolo_boxes(base / 'test' / 'labels' / f'{image.stem}.txt', names)}
            for image in sorted((base / 'test' / 'images').iterdir())]


def load_hawaii():
    base = EXT / 'hawaii_shoreline_debris' / 'imagery_and_labels'
    return hawaii_records(base / 'evaluation_data.csv', base / 'processed_image_chips')


def load_bepli():
    base = EXT / 'bepli_v2' / 'BePLi_dataset_v2' / 'plastic_coco'
    return coco_records(base / 'annotation' / 'test.json', base / 'images' / 'test')


def load_coxpwd():
    base = EXT / 'coxpwd2025' / 'test'
    return coco_records(base / '_annotations.coco.json', base)


def load_aqua():
    """이미지별 JSON(dal_img_instance_N.json) ↔ 원본 dal_img_N.jpg. 원본이 없는 44개 주석은 뺀다."""
    base = EXT / 'aquaplasticwaste_2026' / 'Multi-Task UAV Dataset for Floating Plastic Waste'
    image_dir = base / 'AquaPlasticWaste 2026_v1_Raw Images'
    records = []
    for path in sorted((base / 'AquaPlasticWaste 2026_5K_v1_Multitask Labels' / 'instance_segmentation' /
                        'multiclass' / 'instance_json').glob('dal_img_instance_*.json')):
        image = image_dir / path.name.replace('dal_img_instance_', 'dal_img_').replace('.json', '.jpg')
        if not image.is_file():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        W, H = data['image']['width'], data['image']['height']
        records.append({'image': image, 'boxes': [
            (item['category_name'], *clip01(item['bbox'][0] / W, item['bbox'][1] / H,
                                            (item['bbox'][0] + item['bbox'][2]) / W,
                                            (item['bbox'][1] + item['bbox'][3]) / H))
            for item in data['instances']]})
    return records


def load_fml():
    base = EXT / 'fml_floating_marine_litter' / 'fml_version2' / 'full_dataset'
    return [{'image': image, 'boxes': yolo_boxes(base / 'labels' / 'yolo_format' / 'test' / f'{image.stem}.txt',
                                                 ['garbage'])}
            for image in sorted((base / 'images' / 'test').iterdir())]


def beachlitter_labels():
    path = EXT / 'beachlitter_v2022' / 'beachlitter_dataset_2022' / 'beachlitter' / 'labels.txt'
    return [line.strip() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def load_beachlitter():
    """논문 test 목록. 목록의 이미지 확장자(.png)는 실제(.jpg)와 달라 이름만 쓴다."""
    base = EXT / 'beachlitter_v2022' / 'beachlitter_dataset_2022'
    records = []
    for line in (base / 'for_paper_MPB2022' / 'test.lst').read_text(encoding='utf-8').splitlines():
        if line.strip():
            stem = Path(line.split()[0]).stem
            records.append({'image': base / 'beachlitter' / 'images' / f'{stem}.jpg', 'boxes': [],
                            'mask': base / 'beachlitter' / 'maskpngs' / f'{stem}.png'})
    return records


# ---------------------------------------------------------------- 데이터셋 정의 (매핑 = 외부 클래스 → 평가 클래스 | None=무시)
# 평가 클래스(groups)는 우리 클래스의 묶음이며 데이터셋 안에서 서로 겹치지 않는다. 우리 예측 클래스가 어느 묶음에도
# 없으면 그 데이터셋의 매핑 지표에서는 판정하지 않는다 (예: UCWD 에는 로프·부표·스티로폼 클래스가 없음).

UCWD_MAP = {'Plastic bottle': 'PET_Bottle', 'Metal': 'Metal', 'Glass': 'Glass', 'Packet': 'Plastic_ETC',
            'Plastic bag': 'Plastic_ETC', 'Plastic container': 'Plastic_ETC', 'Plastic fragment': 'Plastic_ETC'}
UCWD_GROUPS = {key: ONE[key] for key in ('PET_Bottle', 'Plastic_ETC', 'Metal', 'Glass')}

SPECS = {
    'ucwd': dict(
        role='ood', load=load_ucwd, title='UCWD v1 해변 드론(DJI·VID)',
        view='드론 연직·고고도(원본 1200~5472px, 객체가 매우 작음). 홍해 등 해변',
        split='test 500장 중 DJI*·VID* (CD*=AI Hub 원본, batch·camera·photo·GOPR=UAVVaste 도시·공원 장면 제외)',
        map=UCWD_MAP, groups=UCWD_GROUPS,
        note='스티로폼·로프·그물·부표 클래스 없음 → 이 종류 예측은 매핑 지표에서 판정 안 함. VID*는 연속 프레임'),
    'tun_med_mar_uav_litter': dict(
        role='ood', load=load_tun, title='TUN-MED-MAR-UAV-LITTER',
        view='드론 연직 저고도 3~7m(객체 큼), 640×640. 튀니지 지중해 해변', split='test',
        map={'Plastic': 'Plastic(PET+ETC)', 'Glass': 'Glass', 'Metal': 'Metal', 'Other': None,
             'Fabrics': None, 'Cardboar': None, 'Wood': None},
        groups={'Plastic(PET+ETC)': ('PET_Bottle', 'Plastic_ETC'), 'Glass': ONE['Glass'], 'Metal': ONE['Metal']},
        note='Plastic 은 병과 기타 플라스틱이 한 클래스 → PET_Bottle+Plastic_ETC 합침. Other(로프 포함)·섬유·판지·목재 무시'),
    'hawaii_shoreline_debris': dict(
        role='ood', load=load_hawaii, title='Hawaiʻi shoreline debris (NOAA 2015)',
        view='유인 항공기 연직, GSD 2cm, 640×640 칩. 하와이 해안', split='evaluation_data.csv',
        map={'buoy': 'Buoy(3종)', 'net cloth': 'Net', 'line fragment': 'Rope', 'metal': 'Metal',
             'unidentified object': None, 'processed wood': None, 'tire': None, 'vessel': None},
        groups={'Buoy(3종)': ALL_BUOYS, 'Net': ONE['Net'], 'Rope': ONE['Rope'], 'Metal': ONE['Metal']},
        note='buoy 는 재질 구분이 없어 부표 3종 합침. net cloth 에는 천이 섞임. 가장 많은 unidentified object 는 무시'),
    'bepli_v2': dict(
        role='ood', load=load_bepli, title='BePLi v2 (야마가타 해변)',
        view='지상 사선(사람 눈높이) 해변 사진, 일본 야마가타(동해). 작은 객체 다수', split='test',
        map={'pet_bottle': 'PET_Bottle', 'other_bottle': 'Plastic_ETC', 'plastic_bag': 'Plastic_ETC',
             'box_shaped_case': 'Plastic_ETC', 'other_container': 'Plastic_ETC', 'rope': 'Rope',
             'other_string': None, 'fishing_net': 'Net', 'buoy': 'Plastic_Buoy(2종)',
             'other_fishing_gear': None, 'styrene_foam': 'Styrofoam(3종)', 'others': None, 'fragment': None},
        groups={'PET_Bottle': ONE['PET_Bottle'], 'Plastic_ETC': ONE['Plastic_ETC'], 'Rope': ONE['Rope'],
                'Net': ONE['Net'], 'Plastic_Buoy(2종)': PLASTIC_BUOYS, 'Styrofoam(3종)': STYROFOAM},
        note='모든 객체가 플라스틱으로 정의 → buoy 는 경질 부표 2종, styrene_foam 은 스티로폼 3종 합침. '
             'fragment(중앙 77px²)·others·끈·기타 어구 무시'),
    'coxpwd2025': dict(
        role='ood', load=load_coxpwd, title="CoxPWD 2025 (Cox's Bazar)",
        view='스마트폰·DSLR 손 촬영 1m·6m, 근접 640×640. 방글라데시 해변', split='test',
        map={'bottle': 'PET_Bottle', 'rope': 'Rope', 'net': 'Net', 'packet': 'Plastic_ETC',
             'polythene': 'Plastic_ETC', 'bag': 'Plastic_ETC', 'straw': 'Plastic_ETC', 'spoon': 'Plastic_ETC',
             'bottle_cap': 'Plastic_ETC', 'toy': 'Plastic_ETC', 'cup': None, 'sunglass': None,
             'fishing_item': None, 'others': None},
        groups={'PET_Bottle': ONE['PET_Bottle'], 'Plastic_ETC': ONE['Plastic_ETC'], 'Rope': ONE['Rope'],
                'Net': ONE['Net']},
        note='cup(종이·스티로폼·플라스틱 혼재)·sunglass·fishing_item·others 무시'),
    'aquaplasticwaste_2026': dict(
        role='ood', load=load_aqua, title='AquaPlasticWaste 2026 (Dal Lake)',
        view='드론 사선·연직, 민물 호수 수면 부유물·수초, 2048×1024. 인도 카슈미르',
        split='전체 (공식 분할 없음, 원본 이미지가 있는 주석)',
        map={'bottle': 'PET_Bottle', 'wrapper': 'Plastic_ETC', 'polythene': 'Plastic_ETC', 'cap': 'Plastic_ETC',
             'foam': 'Styrofoam(3종)', 'shoe': None},
        groups={'PET_Bottle': ONE['PET_Bottle'], 'Plastic_ETC': ONE['Plastic_ETC'], 'Styrofoam(3종)': STYROFOAM},
        note='민물 호수. 연속 촬영이라 유효 표본은 장수보다 적다. shoe 무시'),
    'fml_floating_marine_litter': dict(
        role='ood', load=load_fml, title='Floating Marine Litter v2',
        view='USV 수면 높이 1인칭, 1920×1080. 크로아티아 연안·해수풀(인위 배치 다수)', split='full_dataset test',
        map={'garbage': ANY}, groups={},
        note='1클래스 → 클래스 무관 모드와 빈 장면 오탐만. 시점이 학습 데이터와 가장 멀다'),
    'aihub_ctrl': dict(
        role='control', load=load_aihub_ctrl, title='통제군: AI Hub test (원 라벨)',
        view='AI Hub 해안 test 분할 원본(드론·스마트폰) — 도메인 안 기준선',
        split='UCWD CD_* 와 같은 이미지 중 AI Hub test 분할에 있는 것',
        map={name: name for name in NAMES}, groups=dict(ONE),
        note='모델이 학습하지 않은 AI Hub test 이미지. 아래 ucwd_aihub_ctrl 과 이미지가 같고 라벨만 다르다'),
    'ucwd_aihub_ctrl': dict(
        role='control', load=load_ucwd_aihub_ctrl, title='통제군: 같은 이미지, UCWD 라벨',
        view='AI Hub 해안 test 원본 — UCWD 가 AI Hub 박스를 7클래스로 변환·보완한 라벨',
        split='aihub_ctrl 과 같은 이미지', map=UCWD_MAP, groups=UCWD_GROUPS,
        note='aihub_ctrl 과의 차이 = 분류 체계·라벨 관행 차이만의 효과 (스티로폼·로프·부표 라벨이 빠짐)'),
    'beachlitter_v2022': dict(
        role='probe', load=load_beachlitter, title='BeachLitter v2022 (야마가타)',
        view='지상 사선 해변 사진 — 의미 분할 마스크라 오탐 탐침에만 사용', split='for_paper_MPB2022/test.lst',
        map={}, groups={}, note='박스 안 Artificial Litter 10% 미만인 예측을 오탐으로 보고 가장 많은 영역으로 분류'),
}
EXCLUDED = {
    'uavvaste': '도시·공원·도로 장면이 대부분(해양 아님)이고 772장 중 762장이 UCWD 에 이미 들어 있다',
    'sukno_floating_plastic_uav': '라벨이 없다 (README: 주석은 추후 공개) — 정량 평가 불가',
}
ROLE_KO = {'ood': '도메인 밖', 'control': '통제군', 'probe': '오탐 탐침'}


# ---------------------------------------------------------------- 평가 세트 변환 (data/external_eval/<이름>/)

def build_key(spec):
    return json.dumps({'v': BUILD_VERSION, 'map': spec['map'], 'groups': spec['groups'], 'split': spec['split']},
                      ensure_ascii=False, sort_keys=True)


def label_names(spec):
    return list(spec['groups']) or ['debris']


def build(name, spec, out_root=OUT_ROOT, rebuild=False):
    """이미지 심볼릭 링크 + labels/(평가 클래스 YOLO) + ignore/(무시 박스 cx cy w h) + data.yaml + manifest.json.

    같은 매핑으로 만든 세트가 있으면 그대로 쓴다. 로더가 빈 목록을 주면 None (예: AI Hub 데이터 없음).
    """
    out = out_root / name
    manifest_path = out / 'manifest.json'
    if not rebuild and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('key') == build_key(spec):
            return manifest
    records = sorted(spec['load'](), key=lambda record: record['image'].name)
    if not records:
        return None
    stems = Counter(record['image'].stem for record in records)
    assert max(stems.values()) == 1, f'{name}: 이미지 이름 중복 {stems.most_common(1)}'
    assert out.parent == out_root, out
    if out.exists():
        shutil.rmtree(out)
    for sub in ('images', 'labels', 'ignore') + (('masks',) if 'mask' in records[0] else ()):
        (out / sub).mkdir(parents=True)

    names = label_names(spec)
    ext_counts, missing = Counter(), 0
    for record in records:
        if not record['image'].is_file():
            missing += 1
            continue
        (out / 'images' / record['image'].name).symlink_to(os.path.abspath(record['image']))
        if 'mask' in record:
            (out / 'masks' / f'{record["image"].stem}.png').symlink_to(os.path.abspath(record['mask']))
        labels, ignores = [], []
        for ext, x1, y1, x2, y2 in record['boxes']:
            assert ext in spec['map'], f'{name}: 매핑에 없는 외부 클래스 {ext!r}'
            ext_counts[ext] += 1
            xywh = f'{(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}'
            target = spec['map'][ext]
            if target is None:
                ignores.append(xywh)
            else:
                labels.append(f'{names.index("debris" if target == ANY else target)} {xywh}')
        (out / 'labels' / f'{record["image"].stem}.txt').write_text(''.join(f'{line}\n' for line in labels),
                                                                    encoding='utf-8')
        (out / 'ignore' / f'{record["image"].stem}.txt').write_text(''.join(f'{line}\n' for line in ignores),
                                                                    encoding='utf-8')
    assert missing <= 0.01 * len(records), f'{name}: 이미지 없음 {missing}/{len(records)}'
    images = sorted(path.name for path in (out / 'images').iterdir())
    (out / 'data.yaml').write_text(
        f'# eval_external.py 가 만든 평가 세트. ignore/ 의 무시 영역은 ultralytics val 에 반영되지 않는다.\n'
        f'path: "{out}"\ntrain: images\nval: images\nnames:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(names)),
        encoding='utf-8')
    manifest = {'name': name, 'key': build_key(spec), 'built': datetime.now().isoformat(timespec='seconds'),
                'names': names, 'images': images, 'missing_images': missing,
                'ext_counts': dict(sorted(ext_counts.items(), key=lambda item: -item[1]))}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    return manifest


def read_xywh(path):
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines() if path.is_file() else []:
        *head, cx, cy, w, h = line.split()
        rows.append((*head, (float(cx) - float(w) / 2, float(cy) - float(h) / 2,
                             float(cx) + float(w) / 2, float(cy) + float(h) / 2)))
    return rows


def load_items(name, manifest, out_root=OUT_ROOT, limit=None):
    """평가 세트 → [{name, path, gt: [(평가 클래스, 정규화 xyxy)], ign: [정규화 xyxy], mask}]. limit 은 seed 고정 표본."""
    out = out_root / name
    images = manifest['images']
    if limit and limit < len(images):
        images = sorted(random.Random(SEED).sample(images, limit))
    items = []
    for image in images:
        stem = Path(image).stem
        mask = out / 'masks' / f'{stem}.png'
        items.append({'name': image, 'path': out / 'images' / image,
                      'gt': [(manifest['names'][int(row[0])], row[-1])
                             for row in read_xywh(out / 'labels' / f'{stem}.txt')],
                      'ign': [row[-1] for row in read_xywh(out / 'ignore' / f'{stem}.txt')],
                      'mask': mask if mask.is_symlink() else None})
    return items


# ---------------------------------------------------------------- 매칭·AP (순수 numpy)

def overlaps(a, b):
    """(IoU, a 면적 기준 IoA) 행렬. a·b 는 xyxy (n,4)·(m,4)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).clip(0).prod(1)[:, None]
    area_b = (b[:, 2:] - b[:, :2]).clip(0).prod(1)[None, :]
    return inter / (area_a + area_b - inter + 1e-9), inter / (area_a + 1e-9)


def nms(boxes, conf, iou=NMS_IOU):
    """클래스 무관 탐욕 NMS → 남길 인덱스 (conf 내림차순)."""
    order, keep = np.argsort(-np.asarray(conf), kind='stable'), []
    while order.size:
        keep.append(order[0])
        order = order[1:][overlaps(boxes[order[:1]], boxes[order[1:]])[0][0] <= iou]
    return np.array(keep, dtype=int)


def match(boxes, conf, gt, ign, iou_thr=IOU_MATCH, ioa_thr=IGNORE_IOA):
    """conf 내림차순 탐욕 매칭 → 예측별 1=TP, 0=FP, -1=무시 (입력 순서).

    아직 짝이 없는 유효 GT 중 IoU 가 가장 큰 것과 IoU ≥ 0.5 이면 TP. 아니면 예측 면적의 50% 이상이 무시 박스 하나
    안에 있을 때 무시(중복 예측도 무시 영역 안이면 무시), 그 밖은 FP. 무시 박스는 여러 예측을 흡수할 수 있다.
    """
    status = np.zeros(len(boxes), dtype=int)
    iou, _ = overlaps(boxes, gt)
    _, ioa = overlaps(boxes, ign)
    used = np.zeros(iou.shape[1], dtype=bool)
    for i in np.argsort(-np.asarray(conf), kind='stable'):
        if used.size:
            candidates = np.where(used, -1.0, iou[i])
            j = int(candidates.argmax())
            if candidates[j] >= iou_thr:
                used[j], status[i] = True, 1
                continue
        if ioa.shape[1] and ioa[i].max() >= ioa_thr:
            status[i] = -1
    return status


def average_precision(conf, tp, n_gt):
    """ultralytics compute_ap 와 같은 101점 보간 (그래서 완벽해도 0.995). 무시된 예측은 빼고 넘긴다."""
    if n_gt == 0:
        return None
    if len(conf) == 0:
        return 0.0
    tp = np.asarray(tp, float)[np.argsort(-np.asarray(conf), kind='stable')]
    tpc, fpc = np.cumsum(tp), np.cumsum(1 - tp)
    recall, precision = tpc / n_gt, tpc / (tpc + fpc)
    mrec = np.concatenate(([0.0], recall, [recall[-1]], [1.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate(([1.0], precision, [0.0], [0.0])))))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def new_tally():
    return {'conf': [], 'tp': [], 'gt': 0}


def score(tally, boxes, conf, gt, ign):
    status = match(boxes, conf, gt, ign)
    kept = status >= 0
    tally['conf'] += list(np.asarray(conf)[kept])
    tally['tp'] += list(status[kept])
    tally['gt'] += len(gt)


def summarize(tally):
    conf, tp = np.array(tally['conf'], float), np.array(tally['tp'], float)
    op = conf >= CONF_OP
    tp_op, fp_op = int(tp[op].sum()), int(op.sum() - tp[op].sum())
    return {'gt': tally['gt'], 'ap50': average_precision(conf, tp, tally['gt']),
            'precision': tp_op / (tp_op + fp_op) if tp_op + fp_op else None,
            'recall': tp_op / tally['gt'] if tally['gt'] else None, 'tp': tp_op, 'fp': fp_op}


# ---------------------------------------------------------------- 데이터셋 집계

def new_acc(groups):
    return {'images': 0, 'tally': {key: new_tally() for key in ['*', *groups]}, 'ignored_class': 0,
            'ignored_small': 0, 'gt_px': [], 'clean': {'images': 0, 'fp': 0, 'with_fp': 0},
            'regions': Counter(), 'on_litter': 0, 'preds_op': 0}


def to_px(box, W, H):
    return box[0] * W, box[1] * H, box[2] * W, box[3] * H


def add_image(acc, item, pred, groups, imgsz, min_px):
    """한 이미지의 예측을 클래스 무관·매핑 클래스·빈 장면 집계에 더한다.

    pred = {size: (W, H), boxes: (n,4) xyxy px, conf: (n,), cls: [우리 클래스 이름]}
    """
    W, H = pred['size']
    scale = imgsz / max(W, H)  # predict 의 letterbox 와 같은 축척
    ign = [to_px(box, W, H) for box in item['ign']]
    gt, gt_groups = [], []
    for group, box in item['gt']:
        box = to_px(box, W, H)
        short = min(box[2] - box[0], box[3] - box[1]) * scale
        if short < min_px:
            ign.append(box)
            acc['ignored_small'] += 1
        else:
            gt.append(box)
            gt_groups.append(group)
            acc['gt_px'].append(short)
    acc['ignored_class'] += len(item['ign'])
    acc['images'] += 1
    gt, ign = np.array(gt, float).reshape(-1, 4), np.array(ign, float).reshape(-1, 4)
    boxes, conf = np.asarray(pred['boxes'], float).reshape(-1, 4), np.asarray(pred['conf'], float)

    keep = nms(boxes, conf)
    score(acc['tally']['*'], boxes[keep], conf[keep], gt, ign)
    for group, members in groups.items():  # 합친 클래스 안의 중복(예: Plastic_Buoy+Styrofoam_Buoy)도 NMS 로 합친다
        mine = np.flatnonzero([name in members for name in pred['cls']])
        mine = mine[nms(boxes[mine], conf[mine])]
        theirs = np.array([g == group for g in gt_groups], dtype=bool)
        score(acc['tally'][group], boxes[mine], conf[mine], gt[theirs], ign)
    if not item['gt'] and not item['ign']:  # 라벨이 하나도 없는 장면 = 깨끗한 장면
        n_fp = int((conf[keep] >= CONF_OP).sum())
        acc['clean']['images'] += 1
        acc['clean']['fp'] += n_fp
        acc['clean']['with_fp'] += n_fp > 0


def add_probe(acc, mask, pred, labels):
    """BeachLitter: conf 0.25 예측(클래스 무관 NMS 후)을 마스크 영역으로 분류. mask 는 (H,W) 라벨 인덱스."""
    W, H = pred['size']
    assert mask.shape == (H, W), f'마스크 크기 {mask.shape} ≠ 이미지 {(H, W)}'
    boxes, conf = np.asarray(pred['boxes'], float).reshape(-1, 4), np.asarray(pred['conf'], float)
    keep = nms(boxes, conf)
    art, ignore = labels.index('Artificial Litter'), labels.index('_ignore_')
    acc['images'] += 1
    for x1, y1, x2, y2 in boxes[keep][conf[keep] >= CONF_OP]:
        region = mask[int(max(y1, 0)):int(np.ceil(min(y2, H))), int(max(x1, 0)):int(np.ceil(min(x2, W)))]
        counts = np.bincount(region.ravel(), minlength=len(labels))[:len(labels)]
        acc['preds_op'] += 1
        if counts[art] >= ART_FRAC * max(region.size, 1):
            acc['on_litter'] += 1
            continue
        counts[art] = counts[ignore] = 0
        acc['regions'][labels[int(counts.argmax())] if counts.any() else '_ignore_'] += 1


def finish(acc, spec):
    images = max(acc['images'], 1)
    out = {'images_eval': acc['images']}
    if spec['role'] == 'probe':
        fp = sum(acc['regions'].values())
        return out | {'preds_op': acc['preds_op'], 'on_litter': acc['on_litter'], 'fp': fp,
                      'fp_per_image': fp / images,
                      'regions': {key: {'fp': n, 'fp_per_image': n / images}
                                  for key, n in acc['regions'].most_common()}}
    agnostic = summarize(acc['tally']['*'])
    mapped = {group: summarize(acc['tally'][group]) for group in spec['groups']}
    aps = [row['ap50'] for row in mapped.values() if row['ap50'] is not None]
    clean = acc['clean']
    return out | {
        'gt': {'valid': len(acc['gt_px']), 'ignored_class': acc['ignored_class'], 'ignored_small': acc['ignored_small'],
               'median_px': statistics.median(acc['gt_px']) if acc['gt_px'] else None},
        'agnostic': agnostic | {'fp_per_image': agnostic['fp'] / images},
        'mapped': mapped, 'map50': sum(aps) / len(aps) if aps else None,
        'clean': clean | {'fp_per_image': clean['fp'] / clean['images'] if clean['images'] else None}}


# ---------------------------------------------------------------- 모델 실행

def load_model(weights):
    config_dir = ROOT / '.ultralytics'
    config_dir.mkdir(exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(config_dir))
    import torch
    import ultralytics
    from ultralytics import YOLO
    model = YOLO(str(weights))
    versions = {'ultralytics': ultralytics.__version__, 'torch': torch.__version__}
    return model, versions


def predict(model, items, args, cache):
    """item 이름 → 예측. 같은 원본(통제군 두 세트)은 cache 로 한 번만 돌린다."""
    todo = [item for item in items if os.path.realpath(item['path']) not in cache]
    # 경로 list 를 통째로 주면 ultralytics 가 전부 메모리에 올려 한 배치로 돌린다(RAM·GPU OOM) → 한 장씩
    for item in todo:
        result = model.predict(source=str(item['path']), imgsz=args.imgsz, conf=CONF_AP, iou=NMS_IOU,
                               max_det=MAX_DET, device=args.device, rect=False, verbose=False)[0]
        boxes = result.boxes
        cache[os.path.realpath(item['path'])] = {
            'size': (result.orig_shape[1], result.orig_shape[0]),
            'boxes': boxes.xyxy.cpu().numpy().astype(float), 'conf': boxes.conf.cpu().numpy().astype(float),
            'cls': [result.names[int(c)] for c in boxes.cls.tolist()]}
    missing = [item['name'] for item in items if os.path.realpath(item['path']) not in cache]
    assert not missing, f'예측 없는 이미지 {len(missing)}장 (예: {missing[0]})'
    return {item['name']: cache[os.path.realpath(item['path'])] for item in items}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def rel(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def main(args):
    datasets = args.datasets or list(SPECS)
    for name in datasets:
        assert name not in EXCLUDED, f'{name} 은 평가에서 제외: {EXCLUDED[name]}'
        assert name in SPECS, f'알 수 없는 데이터셋 {name!r} (가능: {", ".join(SPECS)})'
    weights = Path(args.weights).resolve()
    assert weights.is_file(), weights
    if args.device is None:
        import torch
        args.device = '0' if torch.cuda.is_available() else 'cpu'
    out = Path(args.out) if args.out else RUNS / ('external_eval_smoke' if args.limit else 'external_eval')

    model, versions = load_model(weights)
    names = list(model.names.values())
    for name in datasets:
        unknown = {c for members in SPECS[name]['groups'].values() for c in members} - set(names)
        assert not unknown, f'{name}: 모델에 없는 클래스 {unknown} (model.names={names})'
    print('READY', json.dumps(versions | {'device': args.device, 'weights': rel(weights)}, ensure_ascii=False))

    report = {'created': datetime.now().isoformat(timespec='seconds'), 'weights': rel(weights),
              'weights_sha256': sha256(weights), 'model_names': names, 'imgsz': args.imgsz, 'device': args.device,
              'limit': args.limit, 'seed': SEED, 'label': args.label, 'versions': versions,
              'rules': {'conf_ap': CONF_AP, 'conf_op': CONF_OP, 'nms_iou': NMS_IOU, 'iou_match': IOU_MATCH,
                        'ignore_ioa': IGNORE_IOA, 'min_gt_px': args.min_gt_px, 'art_frac': ART_FRAC},
              'excluded': EXCLUDED, 'datasets': {}}
    cache = {}
    for name in datasets:
        spec = SPECS[name]
        manifest = build(name, spec, rebuild=args.rebuild)
        if manifest is None:
            print(f'[{name}] 건너뜀: 원본 데이터 없음')
            continue
        items = load_items(name, manifest, limit=args.limit)
        started = time.time()
        preds = predict(model, items, args, cache)
        acc = new_acc(spec['groups'])
        if spec['role'] == 'probe':
            from PIL import Image
            labels = beachlitter_labels()
            for item in items:
                add_probe(acc, np.array(Image.open(item['mask'])), preds[item['name']], labels)
        else:
            for item in items:
                add_image(acc, item, preds[item['name']], spec['groups'], args.imgsz, args.min_gt_px)
        seconds = time.time() - started
        result = {key: spec[key] for key in ('role', 'title', 'view', 'split', 'note', 'map', 'groups')}
        result |= {'eval_set': rel(OUT_ROOT / name), 'images_split': len(manifest['images']),
                   'ext_counts_split': manifest['ext_counts'], 'seconds': round(seconds, 1)} | finish(acc, spec)
        report['datasets'][name] = result
        headline = result.get('agnostic', {}).get('ap50')
        print(f'[{name}] {len(items)}/{len(manifest["images"])}장 {seconds:.0f}s '
              f'({seconds / max(len(items), 1):.2f}s/장) 클래스 무관 AP50={fmt(headline)}', flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float),
                                        encoding='utf-8')
    out.with_suffix('.md').write_text(markdown(report), encoding='utf-8')
    print(f'저장: {rel(out.with_suffix(".json"))}, {rel(out.with_suffix(".md"))}')


# ---------------------------------------------------------------- 보고서

def fmt(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


CAVEATS = [
    '모델은 AI Hub 해안 오염물질(한국 연안)만으로 학습했다. 아래 외부 데이터는 학습·선택에 쓰지 않았다.',
    'UCWD 의 CD_* 966장은 AI Hub 원본 이미지이고 라벨도 AI Hub 박스를 7클래스로 바꾼 것이다(942장이 AI Hub 분할에 있음). '
    '도메인 밖 평가에서 빼고 AI Hub test 분할에 든 것만 통제군으로 쓴다.',
    '클래스 무관 정밀도는 하한이다: 외부 분류 체계에 없는 종류(예: UCWD·TUN 의 로프·부표·스티로폼)를 맞게 찾아도 '
    '라벨이 없으면 오탐으로 센다. 통제군 두 줄(같은 이미지, 라벨만 다름)의 차이가 이 효과의 크기다.',
    '라벨 관행 차이: 덩어리를 한 박스로 묶는지, 박스를 얼마나 꽉 그리는지가 데이터마다 달라 IoU 0.5 매칭이 실패할 수 '
    '있다. 그래서 AP50 만 보고 AP50-95 는 쓰지 않는다.',
    '시점 차이가 크다: TUN 은 3~7m 저고도, Hawaiʻi 는 유인 항공기, BePLi·CoxPWD 는 지상 사선·근접, FML 은 수면 높이 '
    '1인칭이다. AI Hub 는 드론 0~30m·스마트폰·CCTV.',
    '표본 수가 작다: TUN test 179장, Hawaiʻi 420장. VID·AquaPlasticWaste·FML 은 연속 프레임이라 유효 표본은 더 적다.',
    'BePLi v2·BeachLitter 는 CC BY-NC-SA 4.0(비영리 연구 한정). 발표 자료에 출처(DOI)를 표기한다.',
    '예측은 model.predict(rect=False, 정사각 여백) 경로(대시보드와 같음)로 만든다. 기본값 rect=True 는 상자가 세로로 늘어나 AP50-95 가 크게 떨어져(val 300장 0.438 → 0.545) 쓰지 않는다. ultralytics val 은 rect 배치에 반 stride 여백(960→992)을 '
    '두어 같은 이미지에서 AP50 이 더 높게 나올 수 있다(AI Hub test 30장에서 클래스 무관 0.745 → 0.791, rect=False 면 '
    '0.744). 그래서 train_local.py 의 AI Hub test 점수와 직접 비교하지 말고 같은 경로로 잰 통제군 줄과 비교한다.',
]


def markdown(report):
    rows = report['datasets']
    smoke = report['limit']
    lines = ['# 외부 공개 데이터 일반화 평가' + (' (스모크 테스트 — 최종 수치 아님)' if smoke else ''), '']
    if smoke:
        lines += [f'> **주의:** 데이터셋당 최대 {smoke}장 표본으로 코드가 끝까지 도는지 확인한 결과다. '
                  '발표용 수치로 쓰지 않는다.', '']
    rules = report['rules']
    lines += [f'- 모델: {report["label"]}'] if report.get('label') else []
    lines += [f'- 생성: {report["created"]} · 가중치: `{report["weights"]}` (sha256 {report["weights_sha256"][:12]})',
              f'- imgsz {report["imgsz"]} · 장치 {report["device"]} · 표본 '
              + (f'데이터셋당 최대 {smoke}장 (seed {report["seed"]})' if smoke else '분할 전체'),
              f'- 규칙: IoU {rules["iou_match"]} 매칭, AP 는 conf {rules["conf_ap"]}부터, 정밀도·재현율·오탐/장은 '
              f'conf {rules["conf_op"]}. 무시 영역(매핑 불가 클래스·{rules["min_gt_px"]}px 미만 GT) 안의 예측'
              f'(예측 면적 {int(rules["ignore_ioa"] * 100)}% 이상)은 TP·FP 어느 쪽에도 넣지 않는다. 클래스 무관 모드는 '
              f'클래스 무관 NMS(IoU {rules["nms_iou"]})로 같은 물체의 다른 클래스 중복 예측을 합친다.', '']

    lines += ['## 1. 클래스 무관 탐지 (쓰레기 vs 배경)', '',
              '| 데이터셋 | 구분 | 시점·고도 | 평가 이미지 (분할) | 유효 GT | 무시 GT (매핑 불가 / 크기 미달) | '
              'GT 중앙 크기(px) | AP50 | 정밀도 | 재현율 | 오탐/장 |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in rows.items():
        if row['role'] == 'probe':
            continue
        gt, ag = row['gt'], row['agnostic']
        lines.append(f'| {name} | {ROLE_KO[row["role"]]} | {row["view"]} | '
                     f'{row["images_eval"]} ({row["images_split"]}) | '
                     f'{gt["valid"]} | {gt["ignored_class"]} / {gt["ignored_small"]} | {fmt(gt["median_px"], 0)} | '
                     f'{fmt(ag["ap50"])} | {fmt(ag["precision"])} | {fmt(ag["recall"])} | '
                     f'{fmt(ag["fp_per_image"], 2)} |')

    lines += ['', '## 2. 매핑 클래스 지표 (겹치는 클래스만)', '',
              '| 데이터셋 | 평가 클래스 | 우리 클래스 | 외부 클래스 | GT | AP50 | 정밀도 | 재현율 |',
              '|---|---|---|---|---:|---:|---:|---:|']
    for name, row in rows.items():
        if not row.get('mapped'):
            continue
        for group, metric in row['mapped'].items():
            sources = ', '.join(ext for ext, target in row['map'].items() if target == group)
            members = ', '.join(row['groups'][group])
            lines.append(f'| {name} | {group} | {members} | {sources} | {metric["gt"]} | {fmt(metric["ap50"])} | '
                         f'{fmt(metric["precision"])} | {fmt(metric["recall"])} |')
        lines.append(f'| {name} | **평균(mAP50)** | | | | **{fmt(row["map50"])}** | | |')

    lines += ['', f'## 3. 하드 네거티브 (conf {rules["conf_op"]})', '', '### 3.1 라벨이 하나도 없는 장면', '',
              '| 데이터셋 | 시점·장면 | 이미지 | 오탐/장 | 오탐 1개 이상인 이미지 |', '|---|---|---:|---:|---:|']
    for name, row in rows.items():
        clean = row.get('clean')
        if clean and clean['images']:
            lines.append(f'| {name} | {row["view"]} | {clean["images"]} | {fmt(clean["fp_per_image"], 2)} | '
                         f'{clean["with_fp"]} ({clean["with_fp"] / clean["images"]:.0%}) |')
    for name, row in rows.items():
        if row['role'] != 'probe':
            continue
        lines += ['', f'### 3.2 {row["title"]} 영역별 오탐', '',
                  f'이미지 {row["images_eval"]}장, conf {rules["conf_op"]} 예측 {row["preds_op"]}개 중 '
                  f'{row["on_litter"]}개는 Artificial Litter 위(박스의 {int(rules["art_frac"] * 100)}% 이상)라 제외, '
                  f'나머지 {row["fp"]}개(장당 {fmt(row["fp_per_image"], 2)})를 박스 안에서 가장 많은 영역으로 분류했다.', '',
                  '| 영역 | 오탐 | 오탐/장 |', '|---|---:|---:|']
        for region, metric in row['regions'].items():
            lines.append(f'| {region} | {metric["fp"]} | {fmt(metric["fp_per_image"], 2)} |')

    lines += ['', '## 4. 데이터셋·분할·매핑', '']
    for name, row in rows.items():
        lines += [f'### {name} — {row["title"]} ({ROLE_KO[row["role"]]})', '',
                  f'- 평가 세트: `{row["eval_set"]}` · 분할: {row["split"]}', f'- 시점: {row["view"]}',
                  f'- 비고: {row["note"]}']
        if row['map']:
            lines += ['', '| 외부 클래스 | 분할 내 수 | → 평가 클래스 (우리 클래스) |', '|---|---:|---|']
            for ext, target in row['map'].items():
                count = row['ext_counts_split'].get(ext, 0)
                to = ('무시' if target is None else '쓰레기(클래스 무관만)' if target == ANY
                      else f'{target} ({", ".join(row["groups"][target])})')
                lines.append(f'| {ext} | {count} | {to} |')
        lines.append('')

    lines += ['## 5. 제외한 데이터셋', '', '| 데이터셋 | 이유 |', '|---|---|']
    lines += [f'| {name} | {reason} |' for name, reason in report['excluded'].items()]
    caveats = CAVEATS + [f'짧은 변이 {rules["min_gt_px"]:g}px(@imgsz) 미만인 GT 는 무시했다(AI Hub 학습 박스의 '
                         '하위 1% ≈ 10px). 무시한 수는 1절 표에 적었다.']
    lines += ['', '## 6. 해석할 때 주의', ''] + [f'- {text}' for text in caveats]
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- 자체 점검

def self_test():
    """모델·GPU·실데이터 없이: 매칭·무시 영역·AP·NMS·집계·변환·탐침·매핑 정의를 손계산과 대조."""
    # 1) 매칭: 최고 IoU GT 우선, 중복은 FP, 무시 영역 안은 -1, 유효 GT 매칭이 무시보다 먼저
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)
    ign = np.array([[50, 50, 100, 100]], float)
    boxes = np.array([[0, 0, 10, 10],       # TP (GT0)
                      [1, 0, 11, 10],       # GT0 중복 → FP
                      [60, 60, 70, 70],     # 무시 영역 안 → -1
                      [45, 45, 70, 70],     # 면적 625 중 400 만 무시 영역 (IoA 0.64) → -1
                      [20, 0, 30, 10],      # TP (GT1), conf 가 낮아도 매칭
                      [200, 200, 210, 210]], float)  # FP
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.5])
    assert match(boxes, conf, gt, ign).tolist() == [1, 0, -1, -1, 1, 0], match(boxes, conf, gt, ign)
    assert match(np.array([[30, 30, 90, 90]], float), [0.9], gt, ign).tolist() == [0], 'IoA 0.44 → FP'
    assert match(np.array([[0, 0, 10, 10]], float), [0.5], np.zeros((0, 4)), np.zeros((0, 4))).tolist() == [0]
    assert match(np.zeros((0, 4)), [], gt, ign).tolist() == []
    # 낮은 conf 예측이 더 맞는 GT 를 먼저 가져가지 않는다 (conf 순서)
    two = np.array([[0, 0, 10, 10], [0, 0, 10, 12]], float)
    assert match(two, [0.4, 0.9], gt[:1], np.zeros((0, 4))).tolist() == [0, 1]

    # 2) AP: 완벽=0.995(ultralytics 와 같은 끝점 처리), 전부 FP=0, 손계산 (TP .9, FP .8, TP .7 / GT 2) ≈ 0.5 + 0.5·(2/3)
    assert abs(average_precision([0.9, 0.8], [1, 1], 2) - 0.995) < 1e-9
    assert average_precision([0.9], [0], 3) == 0.0 and average_precision([], [], 3) == 0.0
    assert average_precision([0.9], [1], 0) is None
    ap = average_precision([0.9, 0.8, 0.7], [1, 0, 1], 2)
    assert abs(ap - (0.5 + 0.5 * 2 / 3)) < 0.01, ap
    assert abs(average_precision([0.9], [1], 2) - 0.5) < 0.01  # 재현율 0.5 에서 끊김

    # 3) NMS: 다른 클래스 중복은 합치고 떨어진 박스는 남긴다
    keep = nms(np.array([[0, 0, 10, 10], [0, 0, 10, 10.5], [20, 20, 30, 30]], float), np.array([0.5, 0.9, 0.3]))
    assert keep.tolist() == [1, 2], keep

    # 4) 집계: 클래스 무관·매핑·크기 하한·빈 장면
    groups = {'PET_Bottle': ('PET_Bottle',), 'Buoy': ALL_BUOYS}
    acc = new_acc(groups)
    item = {'gt': [('PET_Bottle', (0.0, 0.0, 0.1, 0.1)), ('Buoy', (0.5, 0.5, 0.6, 0.6)),
                   ('Buoy', (0.9, 0.9, 0.905, 0.905))],                  # 마지막은 960 기준 4.8px → 무시
            'ign': [(0.3, 0.3, 0.4, 0.4)]}
    pred = {'size': (1000, 1000), 'conf': np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4]),
            'boxes': np.array([[0, 0, 100, 100], [0, 0, 100, 101],         # 병 + 같은 자리 Rope(중복)
                               [500, 500, 600, 600], [310, 310, 390, 390],  # 부표(Styrofoam_Buoy) + 무시 영역
                               [900, 900, 905, 905], [700, 700, 800, 800]], float),  # 작은 GT 위 + 진짜 FP
            'cls': ['PET_Bottle', 'Rope', 'Styrofoam_Buoy', 'Plastic_ETC', 'Plastic_Buoy', 'Metal']}
    add_image(acc, item, pred, groups, 960, MIN_GT_PX)
    add_image(acc, {'gt': [], 'ign': []}, {'size': (640, 480), 'conf': np.array([0.3, 0.1]),
                                           'boxes': np.array([[0, 0, 5, 5], [9, 9, 20, 20]], float),
                                           'cls': ['Rope', 'Rope']}, groups, 960, MIN_GT_PX)
    result = finish(acc, {'role': 'ood', 'groups': groups})
    ag = result['agnostic']
    assert result['gt'] == {'valid': 2, 'ignored_class': 1, 'ignored_small': 1, 'median_px': 96.0}, result['gt']
    # 클래스 무관: Rope 중복은 NMS 로 사라짐 → TP 2, FP = Metal + 빈 장면 0.3 = 2, 무시 2
    assert (ag['gt'], ag['tp'], ag['fp']) == (2, 2, 2), ag
    assert abs(ag['precision'] - 0.5) < 1e-9 and ag['recall'] == 1.0 and ag['fp_per_image'] == 1.0
    assert result['mapped']['PET_Bottle']['tp'] == 1 and result['mapped']['PET_Bottle']['fp'] == 0
    buoy = result['mapped']['Buoy']  # Styrofoam_Buoy → 부표 TP, 작은 GT 위 Plastic_Buoy → 무시
    assert (buoy['gt'], buoy['tp'], buoy['fp']) == (1, 1, 0) and abs(buoy['ap50'] - 0.995) < 1e-9, buoy
    assert result['clean'] == {'images': 1, 'fp': 1, 'with_fp': 1, 'fp_per_image': 1.0}, result['clean']
    assert abs(result['map50'] - 0.995) < 1e-9

    # 5) BeachLitter 탐침: 쓰레기 위 예측 제외, 나머지는 다수 영역으로
    labels = ['_ignore_', 'Artificial Litter', 'Background', 'Living', 'Sea', 'Natural Litter', 'Sky', 'Sand Beach',
              'Non Living']
    mask = np.full((100, 200), 7, dtype=np.uint8)
    mask[:30] = 6
    mask[50:60, 50:60] = 1
    mask[70:100, 150:200] = 5
    probe = new_acc({})
    add_probe(probe, mask, {'size': (200, 100), 'conf': np.array([0.9, 0.8, 0.7, 0.1]),
                            'boxes': np.array([[45, 45, 65, 65], [150, 70, 200, 100], [0, 0, 40, 20],
                                               [100, 40, 120, 60]], float)}, labels)
    probe = finish(probe, {'role': 'probe'})
    assert (probe['preds_op'], probe['on_litter'], probe['fp']) == (3, 1, 2), probe
    assert {k: v['fp'] for k, v in probe['regions'].items()} == {'Natural Litter': 1, 'Sky': 1}

    # 6) 라벨 파싱·평가 세트 변환 왕복 (공백·한글 경로)
    with tempfile.TemporaryDirectory(prefix='marine waste 외부 ') as tmp:
        tmp = Path(tmp)
        (tmp / 'data.yaml').write_text("nc: 2\nnames: ['Glass', 'Plastic bottle']\n", encoding='utf-8')
        (tmp / 'list.yaml').write_text('names:\n- Cardboar\n- Plastic\nnc: 2\n', encoding='utf-8')
        (tmp / 'dict.yaml').write_text('path: x\nnames:\n  0: Plastic_Buoy\n  1: Rope\n', encoding='utf-8')
        assert yaml_names(tmp / 'data.yaml') == ['Glass', 'Plastic bottle']
        assert yaml_names(tmp / 'list.yaml') == ['Cardboar', 'Plastic']
        assert yaml_names(tmp / 'dict.yaml') == ['Plastic_Buoy', 'Rope']
        (tmp / 'a.txt').write_text('1 0.5 0.5 0.2 0.4\n0 0.1 0.2 0.3 0.2 0.2 0.6\n', encoding='utf-8')
        boxes = yolo_boxes(tmp / 'a.txt', ['Glass', 'Plastic bottle'])
        assert [b[0] for b in boxes] == ['Plastic bottle', 'Glass']
        assert np.allclose(boxes[0][1:], (0.4, 0.3, 0.6, 0.7)) and np.allclose(boxes[1][1:], (0.1, 0.2, 0.3, 0.6))
        assert yolo_boxes(tmp / 'none.txt', []) == []
        (tmp / 'c.json').write_text(json.dumps({
            'categories': [{'id': 1, 'name': 'bottle'}, {'id': 2, 'name': 'cup'}],
            'images': [{'id': 0, 'file_name': '../../x.jpg', 'width': 200, 'height': 100},
                       {'id': 1, 'file_name': 'y.jpg', 'width': 10, 'height': 10}],
            'annotations': [{'image_id': 0, 'category_id': 1, 'bbox': [20, 10, 40, 50]},
                            {'image_id': 0, 'category_id': 2, 'bbox': [190, 90, 20, 20]}]}), encoding='utf-8')
        records = coco_records(tmp / 'c.json', tmp / 'img')
        assert records[0]['image'] == tmp / 'img' / 'x.jpg', '경로 조작 방지'
        assert np.allclose(records[0]['boxes'][0][1:], (0.1, 0.1, 0.3, 0.6))
        assert np.allclose(records[0]['boxes'][1][1:], (0.95, 0.9, 1.0, 1.0)) and records[1]['boxes'] == []
        (tmp / 'h.csv').write_text('filename,xmin,ymin,xmax,ymax,class,label\nc.jpg,64,0,128,320,5,metal\n',
                                   encoding='utf-8')
        assert hawaii_records(tmp / 'h.csv', tmp)[0]['boxes'] == [('metal', 0.1, 0.0, 0.2, 0.5)]

        (tmp / 'img').mkdir()
        for name in ('x.jpg', 'y.jpg'):
            (tmp / 'img' / name).write_bytes(b'')
        spec = {'load': lambda: records, 'map': {'bottle': 'PET_Bottle', 'cup': None}, 'split': 'test',
                'groups': {'PET_Bottle': ('PET_Bottle',)}}
        out_root = tmp / 'external_eval'
        manifest = build('syn', spec, out_root)
        assert manifest['images'] == ['x.jpg', 'y.jpg'] and manifest['ext_counts'] == {'bottle': 1, 'cup': 1}
        assert (out_root / 'syn' / 'images' / 'x.jpg').resolve() == (tmp / 'img' / 'x.jpg').resolve()
        assert 'val: images' in (out_root / 'syn' / 'data.yaml').read_text(encoding='utf-8')
        items = load_items('syn', manifest, out_root)
        assert items[0]['gt'][0][0] == 'PET_Bottle' and np.allclose(items[0]['gt'][0][1], (0.1, 0.1, 0.3, 0.6))
        assert np.allclose(items[0]['ign'][0], (0.95, 0.9, 1.0, 1.0)) and items[1]['gt'] == items[1]['ign'] == []
        assert build('syn', spec, out_root)['built'] == manifest['built'], '같은 매핑이면 다시 만들지 않음'
        spec['map'] = {'bottle': 'PET_Bottle'}
        _expect_assert(lambda: build('syn', spec, out_root), "매핑에 없는 외부 클래스 'cup'")
        fml = {'load': lambda: records[:1], 'map': {'bottle': ANY, 'cup': ANY}, 'split': 't', 'groups': {}}
        manifest = build('fml', fml, out_root)
        assert manifest['names'] == ['debris'] and len(load_items('fml', manifest, out_root)[0]['gt']) == 2
        assert len(load_items('syn', build('syn', dict(spec, map={'bottle': 'PET_Bottle', 'cup': None}), out_root),
                              out_root, limit=1)) == 1

    # 7) 매핑 정의: 묶음은 우리 클래스만, 데이터셋 안에서 서로 겹치지 않고, 매핑 대상은 정의된 묶음
    for name, spec in SPECS.items():
        members = [c for group in spec['groups'].values() for c in group]
        assert set(members) <= set(NAMES), (name, set(members) - set(NAMES))
        assert len(members) == len(set(members)), f'{name}: 평가 클래스끼리 겹침'
        assert {t for t in spec['map'].values() if t not in (None, ANY)} <= set(spec['groups']), name
        assert spec['role'] in ROLE_KO and not set(spec) - {'role', 'load', 'title', 'view', 'split', 'map',
                                                             'groups', 'note'}
    assert not set(EXCLUDED) & set(SPECS)

    heavy = {'torch', 'ultralytics', 'cv2'} & set(sys.modules)
    assert not heavy, f'self-test 가 무거운 모듈을 불러옴: {heavy}'
    print(f'SELF-TEST OK: 매칭·AP·NMS·집계·탐침·변환 왕복, 데이터셋 정의 {len(SPECS)}개 (제외 {len(EXCLUDED)}개)')


def _expect_assert(call, text):
    try:
        call()
    except AssertionError as error:
        assert text in str(error), error
        return
    raise RuntimeError(f'막지 못함: {text}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--weights', help='평가할 가중치 (.pt)')
    parser.add_argument('--datasets', nargs='+', help=f'기본: 전부 ({", ".join(SPECS)})')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--device', help='기본: GPU 가 있으면 0, 없으면 cpu')
    parser.add_argument('--limit', type=int, help='데이터셋당 이미지 수 (seed 고정 표본). 주면 기본 출력이 *_smoke')
    parser.add_argument('--min-gt-px', type=float, default=MIN_GT_PX, help='imgsz 기준 짧은 변이 이보다 작은 GT 는 무시')
    parser.add_argument('--out', help='출력 경로 접두어 (.json/.md). 기본: runs/external_eval (--limit 이면 _smoke)')
    parser.add_argument('--rebuild', action='store_true', help='data/external_eval/<이름>/ 을 다시 만든다')
    parser.add_argument('--label', help='보고서에 적을 모델 설명 (예: "최종 모델, AI Hub 전체 N epoch")')
    parser.add_argument('--self-test', action='store_true', help='모델·GPU·데이터 없이 순수 로직 점검')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        assert args.weights, '--weights 가 필요합니다'
        main(args)
