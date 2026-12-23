"""라벨/모델추론 → dashboard_data.json → index.html 까지 한 번에.

원본 dashboard/scripts/{build_filelist,shard,union_samp,build_data,add_official}.py 를
로컬 경로 기준으로 통합한 것. 원본은 존재하지 않는 샌드박스 경로를 가리켜 실행 불가였다.

입력 두 가지 — 집계 로직은 동일:
  --source labels       AI Hub 정답 라벨 JSON (기본값, 모델 없이 플로우 검증용)
  --source predictions  모델 추론 결과, schema A (dashboard/schema/model_output_schema.md)

사용법
  python scripts/build_dashboard.py                       # 정답 라벨로 빌드
  python scripts/build_dashboard.py --source predictions --pred-dir dashboard/predictions/test_predictions.json
  python scripts/build_dashboard.py --self-test

출력
  dashboard/dashboard_data.json
  dashboard/index.html          (template.html + 데이터 인라인)
  dashboard/deploy/index.html   (동일 파일 사본)
"""

import argparse
import collections
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / 'dashboard'
TEMPLATE = DASH / 'scripts' / 'template.html'
DATA_JSON = DASH / 'dashboard_data.json'      # 기준선(정답 라벨·테스트 추론). 업로드가 덮어쓰지 않는다.
UPLOAD_JSON = DASH / 'upload_data.json'       # 로컬 업로드 분석 결과 (git 미추적)
LABEL_SOURCES = [
    ('float', ROOT / 'data' / 'floating_waste' / 'labels_bbox'),
    ('coast', ROOT / 'data' / 'coastal_waste' / 'TL1'),
]

MIN_SESSION_IMAGES = 20  # 이 미만 세션은 권역으로 승격하지 않음 (원본 build_data.py 기준)
CONF_THRES = 25.0        # schema A confidence 는 0~100 스케일

KO = {'Glass': '유리류', 'Metal': '금속류', 'Net': '폐그물·통발', 'PET_Bottle': 'PET병',
      'Plastic_Buoy': '플라스틱 부표', 'Plastic_Buoy_China': '중국기인 부표',
      'Plastic_ETC': '기타 플라스틱', 'Rope': '밧줄', 'Styrofoam_Box': '스티로폼 상자',
      'Styrofoam_Buoy': '스티로폼 부표', 'Styrofoam_Piece': '스티로폼 파편'}
RECY = {'PET_Bottle': 1, 'Metal': 1, 'Glass': 1, 'Plastic_Buoy': 1, 'Plastic_Buoy_China': 1,
        'Plastic_ETC': 1, 'Styrofoam_Box': 1, 'Styrofoam_Buoy': 1,
        'Net': 0, 'Rope': 0, 'Styrofoam_Piece': 0}
HAZ = {'Glass': 'high', 'Metal': 'high', 'Net': 'high', 'Rope': 'high',
       'Plastic_Buoy': 'mid', 'Plastic_Buoy_China': 'mid', 'Styrofoam_Buoy': 'mid', 'Styrofoam_Box': 'mid',
       'PET_Bottle': 'low', 'Plastic_ETC': 'low', 'Styrofoam_Piece': 'low'}
HAZW = {'high': 1.0, 'mid': 0.5, 'low': 0.15}
MAT = {'PET_Bottle': ('PET·플라스틱 용기', '물질 재활용'),
       'Plastic_ETC': ('기타 플라스틱', '물질 재활용'),
       'Plastic_Buoy': ('플라스틱 부표', '재생 PE·PP 펠릿'),
       'Plastic_Buoy_China': ('플라스틱 부표', '재생 PE·PP 펠릿'),
       'Styrofoam_Buoy': ('스티로폼 부표·상자', '감용·재생원료(EPS)'),
       'Styrofoam_Box': ('스티로폼 부표·상자', '감용·재생원료(EPS)'),
       'Styrofoam_Piece': ('스티로폼 파편', '전문처리·소각'),
       'Net': ('폐어망·밧줄', '재생 나일론·PP 펠릿'),
       'Rope': ('폐어망·밧줄', '재생 나일론·PP 펠릿'),
       'Metal': ('금속·어구 부속', '고철 재자원화'),
       'Glass': ('유리류', '컬렛 재자원화')}
BRANCH = {'물질 재활용': '물질 재활용', '재생 PE·PP 펠릿': '물질 재활용',
          '감용·재생원료(EPS)': '물질 재활용', '재생 나일론·PP 펠릿': '물질 재활용',
          '고철 재자원화': '물질 재활용', '컬렛 재자원화': '물질 재활용',
          '전문처리·소각': '소각·최종처리'}
ORIGIN_KO = {'coast': '해안', 'fishing': '어업', 'aquafarm': '양식장', 'foreign': '국외기인',
             'NA': '미지정', 'none': '미지정'}
GT_KO = {'sand': '모래', 'gravel': '자갈', 'mud': '갯벌', 'Blue': '해수면', 'Brown': '혼탁수면',
         'image-coast': '해안(이미지 업로드)', 'video-coast': '해안(영상 업로드)',
         'image-float': '해수면(이미지 업로드)', 'video-float': '해수면(영상 업로드)'}

# lat/lon 이 원본에 전부 null 이라 세션을 전남 연안 지명에 임의 배정한다 (시연용).
REGIONS = [('신안 임자·증도', 35.0724, 126.0812), ('진도 조도면', 34.3441, 126.1338),
           ('완도 노화·보길', 34.2372, 126.6103), ('여수 금오도', 34.5296, 127.7714),
           ('고흥 나로도', 34.4713, 127.4864), ('영광 법성포', 35.3527, 126.4405),
           ('무안 해제반도', 35.1256, 126.3211), ('목포 삼학·율도', 34.7847, 126.3762),
           ('장흥 회진', 34.4381, 126.9034), ('해남 땅끝', 34.2985, 126.5211),
           ('보성 벌교', 34.7645, 127.3402), ('강진 마량', 34.3592, 126.8221)]

# AI Hub 데이터설명서 p.2 공식 구축 통계 — 모델 출력과 무관한 고정값
OFF_COAST = {'Glass': 120912, 'Metal': 290598, 'Net': 24075, 'PET_Bottle': 576247,
             'Plastic_Buoy': 100633, 'Plastic_Buoy_China': 22805, 'Plastic_ETC': 265922,
             'Rope': 121245, 'Styrofoam_Box': 15523, 'Styrofoam_Buoy': 86515, 'Styrofoam_Piece': 151767}
OFF_FLOAT = {'Glass': 13742, 'Metal': 21918, 'Net': 19149, 'PET_Bottle': 41287,
             'Plastic_Buoy': 107386, 'Plastic_Buoy_China': 6017, 'Plastic_ETC': 10656,
             'Rope': 34565, 'Styrofoam_Box': 2733, 'Styrofoam_Buoy': 4099, 'Styrofoam_Piece': 14506}
OFF_IMG = {'coast_bbox': 356726, 'float_bbox': 48120, 'coast_poly': 18800, 'float_poly': 2600, 'total': 426246}


# ── 입력 정규화 ───────────────────────────────────────────────────────────────

def _rect(points):
    """points 를 (x1,y1,x2,y2) 로. 폴리곤은 외접 사각형으로 근사."""
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
    else:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def _record(doc, cat, shapes):
    cls = collections.Counter()
    origins = collections.Counter()
    rects = []
    for shape in shapes:
        label = shape.get('label')
        if label not in KO:      # 11종 외 라벨은 집계에서 제외 (스펙 2장)
            continue
        cls[label] += 1
        origins[shape.get('origin') or 'NA'] += 1
        points = shape.get('points') or []
        if len(points) >= 2:
            rects.append(_rect(points))
    return {
        'cat': cat,
        'f': doc.get('imagePath') or '',
        'w': doc.get('imageWidth') or 1200,
        'h': doc.get('imageHeight') or 800,
        'date': doc.get('date'),
        'dev': doc.get('device') or 'NA',
        'alt': doc.get('altitude'),   # None = 고도 미입력 (0m 로 세지 않는다)
        'gtype': doc.get('gtype') or 'NA',
        'site_id': doc.get('site_id'),
        'site_name': doc.get('site_name'),
        'lat': doc.get('lat'),
        'lon': doc.get('lon'),
        'model_version': doc.get('model_version'),
        'n': sum(cls.values()),
        'cls': dict(cls),
        'origins': dict(origins),
        'rects': rects,
    }


def load_labels():
    records = []
    for cat, base in LABEL_SOURCES:
        assert base.is_dir(), f'라벨 디렉터리 없음: {base}'
        for path in sorted(base.rglob('*.json')):
            doc = json.loads(path.read_text(encoding='utf-8'))
            records.append(_record(doc, cat, doc.get('shapes') or []))
    assert records, 'no label records loaded'
    return records


def load_predictions(pred_dir, conf_thres):
    """schema A. 이미지당 1 JSON, 또는 배열이 담긴 단일 JSON 모두 허용."""
    pred_dir = Path(pred_dir)
    assert pred_dir.exists(), f'예측 경로 없음: {pred_dir}'
    docs = []
    for path in ([pred_dir] if pred_dir.is_file() else sorted(pred_dir.rglob('*.json'))):
        loaded = json.loads(path.read_text(encoding='utf-8'))
        docs.extend(loaded if isinstance(loaded, list) else [loaded])
    assert docs, f'{pred_dir} 에서 예측 JSON을 찾지 못함'

    records = []
    for doc in docs:
        cat = doc.get('dataset') or ('float' if doc.get('gtype') in ('Blue', 'Brown') else 'coast')
        kept = [d for d in doc.get('detections') or [] if float(d.get('confidence', 0)) >= conf_thres]
        records.append(_record(doc, cat, kept))
    return records


# ── 집계 ──────────────────────────────────────────────────────────────────────

def union_area(rects):
    """bbox 합집합 면적. 겹친 박스 중복 계산 방지 (PRD 8.3)."""
    if not rects:
        return 0.0
    xs = sorted({x for r in rects for x in (r[0], r[2])})
    total = 0.0
    for index in range(len(xs) - 1):
        x0, x1 = xs[index], xs[index + 1]
        width = x1 - x0
        if width <= 0:
            continue
        spans = sorted((r[1], r[3]) for r in rects if r[0] <= x0 and r[2] >= x1)
        cursor, height = float('-inf'), 0.0
        for low, high in spans:
            if high <= cursor:
                continue
            height += high - max(low, cursor)
            cursor = high
        total += width * height
    return total


def normalizer(values):
    low, high = min(values), max(values)
    return lambda value: 0.0 if high == low else (value - low) / (high - low)


def build_sites(records):
    sessions = collections.defaultdict(lambda: {
        'imgs': 0, 'obj': 0, 'union': 0.0, 'px': 0.0, 'cls': collections.Counter(),
        'gt': collections.Counter(), 'org': collections.Counter(), 'dev': collections.Counter(),
        'dates': set(), 'cat': collections.Counter(), 'names': collections.Counter(),
        'coords': [], 'explicit_site': False})
    for record in records:
        # site_id 가 채워져 있으면 그것으로, 아니면 (날짜·기체·배경) 세션 키로 묶는다.
        key = record['site_id'] or (str(record['date']), record['dev'], record['gtype'])
        session = sessions[key]
        session['explicit_site'] = session['explicit_site'] or bool(record['site_id'])
        session['imgs'] += 1
        session['obj'] += record['n']
        session['union'] += union_area(record['rects'])
        session['px'] += record['w'] * record['h']
        session['cls'].update(record['cls'])
        session['gt'][record['gtype']] += 1
        session['org'].update(record['origins'])
        session['dev'][record['dev']] += 1
        if record['site_name']:
            session['names'][record['site_name']] += 1
        if record['lat'] is not None and record['lon'] is not None:
            session['coords'].append((float(record['lat']), float(record['lon'])))
        if record['date']:
            session['dates'].add(str(record['date']))
        session['cat'][record['cat']] += 1

    # 추론 표본(수백 장)은 세션당 20장을 못 채우므로 기준을 전체 이미지의 2% 로 낮춘다
    min_images = min(MIN_SESSION_IMAGES, max(1, len(records) // 50))
    items = []
    for key, session in sessions.items():
        if (session['imgs'] < min_images and not session['explicit_site']) or not session['obj']:
            continue
        items.append({
            'key': key, 's': session,
            'dens': session['obj'] / session['imgs'],
            'ratio': session['union'] / session['px'] if session['px'] else 0.0,
            'haz': sum(HAZW[HAZ[k]] * v for k, v in session['cls'].items()) / session['obj'],
            'recy': sum(v for k, v in session['cls'].items() if RECY[k]) / session['obj'],
            'fresh_raw': int(max(session['dates']).replace('-', '')) if session['dates'] else 0,
        })
    assert items, f'세션 이미지 {min_images}장 기준을 넘는 권역이 없음'

    if len(items) == 1:
        # 단일 업로드에는 상대 순위가 없으므로 중립점수로 표시한다.
        n_dens = n_ratio = n_haz = n_recy = n_fresh = lambda _: 0.5
    else:
        n_dens = normalizer([i['dens'] for i in items])
        n_ratio = normalizer([i['ratio'] for i in items])
        n_haz = normalizer([i['haz'] for i in items])
        n_recy = normalizer([i['recy'] for i in items])
        n_fresh = normalizer([i['fresh_raw'] for i in items])

    for item in items:
        item['pollution'] = round((0.5 * n_dens(item['dens']) + 0.5 * n_ratio(item['ratio'])) * 100, 1)
        item['haz_s'] = round(n_haz(item['haz']) * 100, 1)
        item['recy_s'] = round(n_recy(item['recy']) * 100, 1)
        item['fresh_s'] = round(n_fresh(item['fresh_raw']) * 100, 1)
        # 대시보드는 가중치 슬라이더로 이 식을 반올림된 하위점수에서 다시 계산한다.
        # 같은 입력에서 재계산해야 JSON 값과 화면 값이 어긋나지 않는다.
        item['score'] = round((item['pollution'] * 35 + item['haz_s'] * 30
                               + item['recy_s'] * 20 + item['fresh_s'] * 15) / 100, 1)
    items.sort(key=lambda item: -item['score'])

    sites = []
    for index, item in enumerate(items):
        region = REGIONS[index % len(REGIONS)]
        jitter = int(hashlib.md5(str(item['key']).encode()).hexdigest()[:6], 16)
        session = item['s']
        score = item['score']
        real_coord = bool(session['coords'])
        if real_coord:
            lat = round(sum(point[0] for point in session['coords']) / len(session['coords']), 6)
            lon = round(sum(point[1] for point in session['coords']) / len(session['coords']), 6)
            region_name = session['names'].most_common(1)[0][0] if session['names'] else '사용자 입력 위치'
        else:
            lat = round(region[1] + ((jitter % 1000) / 1000 - 0.5) * 0.09, 4)
            lon = round(region[2] + ((jitter // 1000 % 1000) / 1000 - 0.5) * 0.09, 4)
            region_name = region[0]
        # 좌표 없는 업로드(site_id)는 지명을 지어내지 않는다. 지도에는 시연 좌표에 임시로 둔다.
        no_loc = session['explicit_site'] and not real_coord
        if no_loc:
            name = session['names'].most_common(1)[0][0] if session['names'] else ''
            region_name = f'{name} (위치 정보 없음)' if name else '위치 정보 없음'
        sites.append({
            'id': f'SN-{index + 1:02d}', 'region': region_name,
            'lat': lat, 'lon': lon, 'demo': not real_coord, 'no_loc': no_loc,
            'date': max(session['dates']) if session['dates'] else '-',
            'device': session['dev'].most_common(1)[0][0],
            'gtype': GT_KO.get(session['gt'].most_common(1)[0][0], session['gt'].most_common(1)[0][0]),
            'origin': ORIGIN_KO.get(session['org'].most_common(1)[0][0], '-') if session['org'] else '-',
            'cat': session['cat'].most_common(1)[0][0],
            'imgs': session['imgs'], 'obj': session['obj'],
            'dens': round(item['dens'], 2),
            'ratio': round(item['ratio'] * 100, 2),
            'ratio_n': session['imgs'],   # 표본이 아니라 세션 전수 실측
            'score': score, 'pollution': item['pollution'],
            'haz': item['haz_s'], 'recyS': item['recy_s'], 'fresh': item['fresh_s'],
            'recy_pct': round(sum(v for k, v in session['cls'].items() if RECY[k]) / session['obj'] * 100, 1),
            'eta': 'D+1' if score >= 75 else 'D+3' if score >= 55 else 'D+5' if score >= 40 else 'D+7',
            'top': [{'ko': KO[k], 'n': v} for k, v in session['cls'].most_common(3)],
            'cls': {KO[k]: v for k, v in session['cls'].most_common()},
        })
    return sites, len(sessions)


def build_data(records, source_label):
    total_images = len(records)
    cls_all = collections.Counter()
    cls_by_ds = {'coast': collections.Counter(), 'float': collections.Counter()}
    months, origins, gtypes, devices = (collections.Counter() for _ in range(4))
    alt_band, hist_band = collections.Counter(), collections.Counter()
    union_total = pixel_total = 0.0

    for record in records:
        cls_all.update(record['cls'])
        cls_by_ds[record['cat']].update(record['cls'])
        origins.update(record['origins'])
        if record['date']:
            months[str(record['date'])[:7]] += 1
        gtypes[record['gtype']] += 1
        devices[record['dev']] += 1
        altitude = record['alt']
        alt_band['미상' if altitude is None else '0-5m' if altitude <= 5 else '5-10m' if altitude <= 10
                 else '10-20m' if altitude <= 20 else '20m+'] += 1
        count = record['n']
        if count:   # 탐지 0건 이미지는 '1-2' 구간에 넣지 않는다
            hist_band['1-2' if count <= 2 else '3-5' if count <= 5 else '6-10' if count <= 10
                      else '11-20' if count <= 20 else '21+'] += 1
        union_total += union_area(record['rects'])
        pixel_total += record['w'] * record['h']

    total_objects = sum(cls_all.values())
    assert total_objects, 'no detections in any record'

    sites, session_count = build_sites(records)

    kpi = {
        'images': total_images, 'objects': total_objects, 'classes': len(cls_all),
        'obj_per_img': round(total_objects / total_images, 2),
        'recycle_rate': round(sum(v for k, v in cls_all.items() if RECY[k]) / total_objects * 100, 1),
        'hazard_rate': round(sum(v for k, v in cls_all.items() if HAZ[k] == 'high') / total_objects * 100, 1),
        'area_ratio': round(union_total / pixel_total * 100, 2),
        'area_ratio_method': f'bbox 합집합 · 보유 {total_images:,}장 전수 실측',
        'sessions': session_count,
    }

    classes = [{'code': code, 'ko': KO[code], 'n': cls_all[code],
                'pct': round(cls_all[code] / total_objects * 100, 2),
                'recy': RECY[code], 'haz': HAZ[code], 'mat': MAT[code][0], 'route': MAT[code][1],
                'coast': cls_by_ds['coast'][code], 'float': cls_by_ds['float'][code]}
               for code in sorted(KO, key=lambda value: (-cls_all[value], value))]

    def top_table(counter, limit=6):
        total = sum(counter.values())
        denominator = total or 1
        return {'total': total,
                'rows': [{'code': k, 'ko': KO[k], 'n': v, 'pct': round(v / denominator * 100, 1)}
                         for k, v in counter.most_common(limit)]}

    materials = collections.OrderedDict()
    for code, count in cls_all.items():
        name, route = MAT[code]
        entry = materials.setdefault(name, {'mat': name, 'route': route, 'n': 0, 'recy_n': 0, 'classes': []})
        entry['n'] += count
        entry['recy_n'] += count if RECY[code] else 0
        entry['classes'].append(KO[code])
    material_rows = sorted(materials.values(), key=lambda row: -row['n'])
    for row in material_rows:
        row['pct'] = round(row['n'] / total_objects * 100, 1)
        row['recy_rate'] = round(row['recy_n'] / row['n'] * 100, 1)

    branch = collections.Counter()
    for code, count in cls_all.items():
        name = BRANCH[MAT[code][1]]
        if not RECY[code] and name == '물질 재활용':
            name = '선별·전문처리'
        branch[name] += count

    return {
        'meta': {
            'source': source_label,
            'images': total_images, 'objects': total_objects,
            'period': f'{min(months)} ~ {max(months)}' if months else '-',
            'note': ('입력한 위도·경도를 지도에 반영했습니다.'
                     if all(not site['demo'] for site in sites)
                     else '위치 정보가 없는 업로드는 지도에 임시(시연) 좌표로 표시합니다.'
                     if any(site['no_loc'] for site in sites)
                     else '위도·경도가 없는 권역은 촬영 세션을 전남 연안 권역에 매핑한 시연용 좌표입니다.'),
        },
        'kpi': kpi,
        'classes': classes,
        'coast_top': top_table(cls_by_ds['coast']),
        'float_top': top_table(cls_by_ds['float']),
        'materials': material_rows,
        'branch': [{'name': k, 'n': v, 'pct': round(v / total_objects * 100, 1)} for k, v in branch.most_common()],
        'sites': sites,
        'hist': [{'b': b, 'n': hist_band.get(b, 0)} for b in ['1-2', '3-5', '6-10', '11-20', '21+']],
        'months': [{'m': k, 'n': v} for k, v in sorted(months.items())],
        'origins': [{'k': ORIGIN_KO.get(k, k), 'n': v, 'pct': round(v / sum(origins.values()) * 100, 1)}
                    for k, v in origins.most_common()] if origins else [],
        'gtypes': [{'k': GT_KO.get(k, k), 'n': v} for k, v in gtypes.most_common()],
        'devices': [{'k': k, 'n': v} for k, v in devices.most_common(6)],
        'alt': [{'k': k, 'n': alt_band.get(k, 0)} for k in ['0-5m', '5-10m', '10-20m', '20m+']]
               + ([{'k': '미상', 'n': alt_band['미상']}] if alt_band['미상'] else []),
    }


def add_official(data):
    """공식 통계 대비 표본 편차 블록. 원본 add_official.py 이식."""
    coast_total, float_total = sum(OFF_COAST.values()), sum(OFF_FLOAT.values())
    grand_total = coast_total + float_total
    sample_coast = sum(c['coast'] for c in data['classes'])
    sample_float = sum(c['float'] for c in data['classes'])
    coast_denominator = sample_coast or 1
    float_denominator = sample_float or 1

    for row in data['classes']:
        code = row['code']
        row['off_coast'], row['off_float'] = OFF_COAST[code], OFF_FLOAT[code]
        row['off_n'] = OFF_COAST[code] + OFF_FLOAT[code]
        row['off_pct'] = round(row['off_n'] / grand_total * 100, 2)
        row['off_coast_pct'] = round(OFF_COAST[code] / coast_total * 100, 2)
        row['off_float_pct'] = round(OFF_FLOAT[code] / float_total * 100, 2)
        row['smp_coast_pct'] = round(row['coast'] / coast_denominator * 100, 2)
        row['smp_float_pct'] = round(row['float'] / float_denominator * 100, 2)
        row['dev_coast'] = round(row['smp_coast_pct'] - row['off_coast_pct'], 2)
        row['dev_float'] = round(row['smp_float_pct'] - row['off_float_pct'], 2)

    grouped = {}
    for row in data['classes']:
        grouped.setdefault(row['mat'], {'route': row['route'], 'codes': []})['codes'].append(row)
    official_materials = []
    for name, entry in grouped.items():
        count = sum(c['off_n'] for c in entry['codes'])
        recyclable = sum(c['off_n'] for c in entry['codes'] if c['recy'])
        official_materials.append({'mat': name, 'route': entry['route'], 'n': count,
                                   'pct': round(count / grand_total * 100, 1),
                                   'recy_rate': round(recyclable / count * 100, 1),
                                   'classes': [c['ko'] for c in entry['codes']]})
    official_materials.sort(key=lambda row: -row['n'])

    branch = collections.Counter()
    for row in data['classes']:
        name = '물질 재활용' if row['recy'] else ('소각·최종처리' if row['mat'] == '스티로폼 파편' else '선별·전문처리')
        branch[name] += row['off_n']

    def official_top(field, pct_field, sample_field, dev_field, total):
        return {'total': total, 'rows': sorted(
            [{'code': c['code'], 'ko': c['ko'], 'n': c[field], 'pct': c[pct_field],
              'smp': c[sample_field], 'dev': c[dev_field]} for c in data['classes']],
            key=lambda row: -row['n'])[:6]}

    data['official'] = {
        'doc': '데이터설명서.pdf p.2 데이터셋 통계 (구축 규모 및 분포)',
        'images': OFF_IMG, 'coast_obj': coast_total, 'float_obj': float_total, 'total_obj': grand_total,
        'recycle_rate': round(sum(c['off_n'] for c in data['classes'] if c['recy']) / grand_total * 100, 1),
        'hazard_rate': round(sum(c['off_n'] for c in data['classes'] if c['haz'] == 'high') / grand_total * 100, 1),
        'materials': official_materials,
        'branch': [{'name': k, 'n': v, 'pct': round(v / grand_total * 100, 1)} for k, v in branch.most_common()],
        'coast_top': official_top('off_coast', 'off_coast_pct', 'smp_coast_pct', 'dev_coast', coast_total),
        'float_top': official_top('off_float', 'off_float_pct', 'smp_float_pct', 'dev_float', float_total),
    }

    coast_img_s = data['_img_by_cat']['coast']
    float_img_s = data['_img_by_cat']['float']
    ratio = lambda sample, total: {'s': sample, 't': total, 'p': round(sample / total * 100, 1)}
    data['coverage'] = {
        'coast_img': ratio(coast_img_s, OFF_IMG['coast_bbox']),
        'float_img': ratio(float_img_s, OFF_IMG['float_bbox']),
        'all_img': ratio(coast_img_s + float_img_s, OFF_IMG['coast_bbox'] + OFF_IMG['float_bbox']),
        'coast_obj': ratio(sample_coast, coast_total),
        'float_obj': ratio(sample_float, float_total),
        'max_dev_coast': max(abs(c['dev_coast']) for c in data['classes']),
        'max_dev_float': max(abs(c['dev_float']) for c in data['classes']),
    }
    coverage = data['coverage']
    real_sites = sum(not site['demo'] for site in data['sites'])
    no_loc_sites = sum(site['no_loc'] for site in data['sites'])
    coordinate_limit = (
        ['실좌표 입력', f'전체 {len(data["sites"]):,}개 권역에 입력한 위도·경도를 적용했습니다.']
        if real_sites == len(data['sites'])
        else ['위치 정보 없음', f'업로드 {no_loc_sites:,}개 권역에 위도·경도가 없어 지도에는 임시(시연) 좌표로 표시합니다. '
              '업로드할 때 위도·경도를 입력하면 실제 위치에 표시됩니다.']
        if no_loc_sites
        else ['좌표 일부 결측', f'전체 {len(data["sites"]):,}개 권역 중 {real_sites:,}개는 실좌표, '
              '나머지는 전남 연안 권역에 배정한 시연용 좌표입니다.']
        if real_sites
        else ['좌표 결측', f"설명서상 lat·lon은 필수(Y) 항목이나 보유 라벨 {data['meta']['images']:,}건 전부 null. "
              '지도 좌표는 촬영 세션을 전남 연안 권역에 배정한 시연용 값입니다.']
    )
    data['limits'] = [
        coordinate_limit,
        ['표본 범위', f"보유분은 바운딩박스 전체 {OFF_IMG['coast_bbox'] + OFF_IMG['float_bbox']:,}장 중 "
                   f"{coverage['all_img']['s']:,}장({coverage['all_img']['p']}%). "
                   f"해안 {coverage['coast_img']['p']}% / 부유 {coverage['float_img']['p']}%."],
        ['표본 대표성', f"클래스 구성비가 공식 통계 대비 해안 최대 {coverage['max_dev_coast']}%p, "
                    f"부유 최대 {coverage['max_dev_float']}%p 벗어납니다."],
        ['면적비 산출', f"탐지 면적비는 bbox 합집합 기준(PRD 8.3). 보유 {data['meta']['images']:,}장 전수 실측이며 "
                    '단순 합산 대비 겹침 중복을 제거한 값입니다.'],
        ['중량 미산출', '설명서·라벨에 중량·부피 근거가 없어 톤 단위 환산은 제공하지 않음 (PRD 8.3).'],
    ]
    del data['_img_by_cat']
    return data


def inline_json(data):
    """<script> 안에 넣을 JSON. '<' 를 이스케이프해 </script>·<!-- 로 태그가 깨지지 않게 한다."""
    return json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')


def render_html(data, deploy=True):
    """deploy=False 면 로컬 서버가 쓰는 index.html 만 갱신한다 (업로드 결과가 배포본에 섞이지 않게)."""
    template = TEMPLATE.read_text(encoding='utf-8')
    assert '__DATA__' in template, f'{TEMPLATE} 에 __DATA__ 자리표시자가 없음'
    html = template.replace('__DATA__', inline_json(data))
    targets = [DASH / 'index.html']
    if deploy:
        targets += [DASH / 'deploy' / 'index.html', DASH / 'marine_debris_dashboard.html']
        shutil.copy2(DASH / 'upload.html', DASH / 'deploy' / 'upload.html')
    for target in targets:
        target.write_text(html, encoding='utf-8')
    return DASH / 'index.html'


def model_kpi(data):
    return {
        'images': data['meta']['images'],
        'objects': data['meta']['objects'],
        'classes': sum(row['n'] > 0 for row in data['classes']),
        'obj_per_img': data['kpi']['obj_per_img'],
        'recycle_rate': data['kpi']['recycle_rate'],
        'hazard_rate': data['kpi']['hazard_rate'],
    }


def reset_dashboard(images=0, ready=False, source='분석할 이미지나 영상을 업로드하세요.', conf=None):
    """기준선 차트는 유지하고 업로드 KPI만 초기화한다. 기준선 파일과 배포본은 건드리지 않는다."""
    assert DATA_JSON.is_file(), f'기준 대시보드 데이터 없음: {DATA_JSON}'
    data = json.loads(DATA_JSON.read_text(encoding='utf-8'))
    data['meta']['source'] = source
    if conf is not None:
        data['meta']['conf'] = conf
    data['meta']['analysis_ready'] = ready
    data['meta']['model_kpi'] = {
        'images': images, 'objects': 0, 'classes': 0, 'obj_per_img': 0,
        'recycle_rate': 0, 'hazard_rate': 0,
    }
    return render_html(data, deploy=False)


def build(source, pred_dir, conf_thres, upload=False):
    """upload=True 면 기준선(dashboard_data.json)·배포본 대신 upload_data.json·index.html 만 쓴다."""
    if source == 'labels':
        records = load_labels()
        label = 'AI Hub 해안 오염물질 데이터 정답 라벨 (해안쓰레기 Bbox + 부유쓰레기 Bbox) · 모델 미적용 기준선'
    else:
        records = load_predictions(pred_dir, conf_thres)
        versions = sorted({r['model_version'] for r in records if r['model_version']})
        label = f'{", ".join(versions) or "MarineWaste"} 모델 추론 결과 · confidence ≥ {conf_thres:g}'

    data = build_data(records, label)
    data['_img_by_cat'] = {'coast': sum(1 for r in records if r['cat'] == 'coast'),
                           'float': sum(1 for r in records if r['cat'] == 'float')}
    data = add_official(data)
    data['meta']['analysis_ready'] = True
    data['meta']['model_kpi'] = model_kpi(data)
    if source == 'predictions':
        data['meta']['conf'] = conf_thres   # 화면의 'confidence ≥' 표기

    data_json = UPLOAD_JSON if upload else DATA_JSON
    data_json.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
    if not upload:
        # 실좌표 CSV 템플릿 — 대시보드의 '실좌표 CSV 적용' 버튼에 그대로 넣는 파일
        template_csv = 'site_id,lat,lon\n' + ''.join(f'{s["id"]},,\n' for s in data['sites'])
        for target in [DASH / 'real_coords_template.csv', DASH / 'deploy' / 'real_coords_template.csv']:
            target.write_text(template_csv, encoding='utf-8')
    out = render_html(data, deploy=not upload)
    print(f'images={data["meta"]["images"]:,} objects={data["meta"]["objects"]:,} '
          f'sessions={data["kpi"]["sessions"]} sites={len(data["sites"])} '
          f'area_ratio={data["kpi"]["area_ratio"]}%')
    print(f'wrote {data_json.relative_to(ROOT)} and {out.relative_to(ROOT)}')
    for site in data['sites'][:5]:
        print(f'  {site["score"]:5.1f} {site["id"]} {site["region"]} '
              f'dens={site["dens"]} ratio={site["ratio"]}% eta={site["eta"]}')


def self_test():
    assert union_area([(0, 0, 10, 10), (5, 0, 15, 10)]) == 150.0        # 겹침 중복 제거
    assert union_area([(0, 0, 10, 10), (0, 0, 10, 10)]) == 100.0        # 완전 중복
    assert union_area([(0, 0, 10, 10), (20, 20, 30, 30)]) == 200.0      # 분리
    assert union_area([]) == 0.0
    assert _rect([[3, 4], [1, 2]]) == (1, 2, 3, 4)                      # 좌표 순서 정규화
    assert _rect([[0, 0], [10, 0], [10, 5]]) == (0, 0, 10, 5)           # 폴리곤 외접

    normalize = normalizer([0, 5, 10])
    assert (normalize(0), normalize(5), normalize(10)) == (0.0, 0.5, 1.0)
    assert normalizer([7, 7])(7) == 0.0

    def doc(name, date, gtype, labels):
        return {'imagePath': name, 'imageWidth': 100, 'imageHeight': 100, 'date': date,
                'device': 'Mavic2Pro', 'altitude': 5.0, 'gtype': gtype,
                'shapes': [{'label': l, 'points': [[0, 0], [b, b]], 'origin': 'fishing',
                            'shape_type': 'rectangle'} for l, b in labels]}

    # 세션 A: 위험 클래스 다수·최신, 세션 B: 저위험 소수·과거 → A 가 1위여야 한다.
    records = ([_record(doc(f'a{i}.jpg', '2021-10-01', 'sand',
                            [('Glass', 60), ('Net', 40), ('Metal', 30)]), 'coast',
                        doc('x', '', '', [('Glass', 60), ('Net', 40), ('Metal', 30)])['shapes'])
                for i in range(MIN_SESSION_IMAGES)]
               + [_record(doc(f'b{i}.jpg', '2021-07-01', 'Blue', [('PET_Bottle', 5)]), 'float',
                          doc('y', '', '', [('PET_Bottle', 5)])['shapes'])
                  for i in range(MIN_SESSION_IMAGES)])
    sites, sessions = build_sites(records)
    assert sessions == 2 and len(sites) == 2
    # A: 오염·위험·최신성 100 / 자원순환 0 → 80. B: 자원순환만 100 → 20.
    assert sites[0]['score'] == 80.0 and sites[1]['score'] == 20.0
    assert sites[0]['dens'] == 3.0 and sites[0]['obj'] == 3 * MIN_SESSION_IMAGES
    assert sites[0]['eta'] == 'D+1' and sites[1]['eta'] == 'D+7'
    assert sites[0]['ratio'] == 36.0        # 합집합 60²/100² — 40·30 박스는 60 박스에 삼켜짐
    assert sites[0]['recy_pct'] == 66.7     # Glass·Metal 가능, Net 불가
    assert [t['ko'] for t in sites[0]['top']] == ['유리류', '폐그물·통발', '금속류']
    solo = dict(records[0], site_id='video-test')
    solo_sites, _ = build_sites([solo])
    assert len(solo_sites) == 1 and solo_sites[0]['score'] == 50.0
    assert solo_sites[0]['no_loc'] and solo_sites[0]['region'] == '위치 정보 없음'   # 좌표 없는 업로드
    assert not sites[0]['no_loc'] and sites[0]['region'] == REGIONS[0][0]             # 기준선은 시연 지명
    real = dict(records[0], site_id='real-test', site_name='완도 시험지', lat=34.31, lon=126.75)
    real_sites, _ = build_sites([real])
    assert real_sites[0]['demo'] is False and real_sites[0]['no_loc'] is False
    small = [dict(records[0], date='2021-06-01')] * 5                     # 5장 세션
    assert len(build_sites(records + small)[0]) == 3                       # 45장 표본 → 기준 1장
    assert len(build_sites(records * 25 + small)[0]) == 2                  # 1,005장 → 기준 20장
    assert (real_sites[0]['region'], real_sites[0]['lat'], real_sites[0]['lon']) == ('완도 시험지', 34.31, 126.75)
    # score 는 화면(template.html)의 재계산식과 자릿수까지 일치해야 한다.
    for site in sites:
        recomputed = round((site['pollution'] * 35 + site['haz'] * 30
                            + site['recyS'] * 20 + site['fresh'] * 15) / 100, 1)
        assert recomputed == site['score'], (site['id'], recomputed, site['score'])

    data = build_data(records, 'self-test')
    assert data['kpi']['images'] == 2 * MIN_SESSION_IMAGES
    assert data['kpi']['obj_per_img'] == 2.0
    assert len(data['classes']) == len(KO)
    assert set(data['classes'][0]) >= {'code', 'ko', 'n', 'coast', 'float'}
    data['_img_by_cat'] = {'coast': MIN_SESSION_IMAGES, 'float': MIN_SESSION_IMAGES}
    data = add_official(data)
    assert data['official']['total_obj'] == sum(OFF_COAST.values()) + sum(OFF_FLOAT.values())
    assert sum(row['n'] for row in data['official']['materials']) == data['official']['total_obj']
    assert len(data['limits']) == 5 and 'coverage' in data
    assert model_kpi(data)['objects'] == data['meta']['objects']
    assert model_kpi(data)['classes'] == sum(row['n'] > 0 for row in data['classes'])
    assert [a['k'] for a in data['alt']] == ['0-5m', '5-10m', '10-20m', '20m+']
    no_alt = build_data(records + [dict(records[0], alt=None)], 'self-test')['alt']
    assert no_alt[-1] == {'k': '미상', 'n': 1}                              # 고도 미입력은 0m 로 세지 않는다
    empty = dict(records[0], n=0, cls={}, origins={}, rects=[])
    assert (sum(h['n'] for h in build_data(records + [empty] * 5, 'self-test')['hist'])
            == len(records))                                            # 탐지 0건은 히스토그램 제외
    assert '</script>' not in inline_json({'site_name': '</script><b>x'})
    assert json.loads(inline_json({'k': '</script>'})) == {'k': '</script>'}

    # HTML 이 참조하는 키가 전부 존재하는지
    required_top = {'meta', 'kpi', 'classes', 'materials', 'branch', 'sites', 'hist', 'months',
                    'origins', 'gtypes', 'devices', 'alt', 'official', 'coverage', 'limits'}
    assert required_top <= set(data), required_top - set(data)
    required_site = {'id', 'region', 'lat', 'lon', 'date', 'device', 'gtype', 'origin', 'cat',
                     'imgs', 'obj', 'dens', 'ratio', 'ratio_n', 'score', 'pollution', 'haz',
                     'recyS', 'fresh', 'recy_pct', 'eta', 'top', 'cls', 'demo', 'no_loc'}
    assert required_site <= set(data['sites'][0]), required_site - set(data['sites'][0])
    print('self-test OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--source', choices=['labels', 'predictions'], default='labels')
    # 기본값은 기준선 추론 파일 하나. 폴더를 주면 하위 JSON 전부(업로드 포함)를 합친다.
    parser.add_argument('--pred-dir', default=str(DASH / 'predictions' / 'test_predictions.json'))
    parser.add_argument('--conf', type=float, default=CONF_THRES, help='0~100 스케일')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        build(args.source, args.pred_dir, args.conf)
