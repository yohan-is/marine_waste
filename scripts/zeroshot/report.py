"""metrics_300.json (+ parity.json, 2,000-sample diag) -> runs/zeroshot_eval.json / .md (Korean headers)."""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMES, PROMPTS  # noqa: E402

S = Path(sys.argv[1])          # scratchpad/zs
RUNS = Path(sys.argv[2])       # repo runs/
metrics = json.loads((S / 'out' / 'metrics_300.json').read_text(encoding='utf-8'))
parity = json.loads((S / 'out' / 'parity.json').read_text()) if (S / 'out' / 'parity.json').is_file() else None
diag = json.loads((S.parent / 'diag' / 'diag.json').read_text())['ep1_best']
speed = {}
for log in ('run_zs2.log', 'run_zs5.log'):
    p = S / log
    if p.is_file():
        tag = None
        for line in p.read_text(encoding='utf-8', errors='replace').splitlines():
            m = re.match(r'\[\S+\] (\S+_300)$', line)
            if m:
                tag = m[1]
            m = re.match(r'done 300 images in (\d+)s', line)
            if m and tag:
                speed[tag] = round(int(m[1]) / 300, 2)

ROWS = [  # tag, 모델, 방식, 프롬프트/매핑
    ('ours_300', '우리 모델 YOLO26m (AI Hub 미세조정, ep1_best)', '지도학습 11종', '-'),
    ('ours_rect_300', '우리 모델 — predict 기본 레터박스(rect, 960×640)', '지도학습 11종', '-'),
    ('coco_yolo26m_300', 'YOLO26m COCO 사전학습 (그대로)', 'COCO 80종 → bottle 만 PET_Bottle 로 매핑', 'bottle→PET_Bottle'),
    ('coco_yolo26l_300', 'YOLO26l COCO 사전학습 (그대로)', 'COCO 80종 → bottle 만 매핑', 'bottle→PET_Bottle'),
    ('o365_yolo26l_300', 'YOLO26l Objects365 사전학습 (그대로)', 'Objects365 365종 → bottle 만 매핑', 'bottle→PET_Bottle'),
    ('yoloe26l_plain_300', 'YOLOE-26l-seg (개방 어휘, 텍스트 프롬프트)', '프롬프트 A: 클래스 이름', 'plain'),
    ('yoloe26l_desc_300', 'YOLOE-26l-seg (개방 어휘, 텍스트 프롬프트)', '프롬프트 B: 드론 시점 묘사', 'desc'),
    ('yoloe26l_pf_300', 'YOLOE-26l-seg-pf (프롬프트 없음, 내장 어휘 4,585종)', '내장 어휘 키워드 매핑', 'pf'),
]
rows = []
for tag, model, how, prompts in ROWS:
    if tag not in metrics:
        continue
    c, a = metrics[tag]['cls'], metrics[tag]['agnostic']
    rows.append({'tag': tag, '모델': model, '방식': how, 'mAP50': round(c['mAP50'], 4), 'mAP50-95': round(c['mAP50-95'], 4),
                 'P': round(c['P'], 4), 'R': round(c['R'], 4),
                 'PET_Bottle_AP50': round(c['per_class']['PET_Bottle']['AP50'], 4),
                 '클래스무관_AP50': round(a['mAP50'], 4), '클래스무관_최대재현율@IoU0.5': round(a['max_recall50'], 4),
                 '클래스무관_재현율@conf0.25': round(a['recall50@conf0.25'], 4),
                 '클래스무관_정밀도@conf0.25': round(a['precision50@conf0.25'], 4),
                 'CPU_s_per_img': speed.get(tag), '클래스별_AP50': {k: round(v['AP50'], 4) for k, v in c['per_class'].items()},
                 '클래스별_AP50-95': {k: round(v['AP50-95'], 4) for k, v in c['per_class'].items()}})
zs = [r for r in rows if not r['tag'].startswith('ours')]
best = max(zs, key=lambda r: r['mAP50-95'])
ours = next(r for r in rows if r['tag'] == 'ours_300')
out = {
    '작성': datetime.now().astimezone().isoformat(timespec='seconds'),
    '평가셋': '고정 val 표본 2,000장(runs/marine_waste_full_splits/val.txt 를 Random(0) 으로 섞은 앞 2,000장 = '
           'data/processed/alt_val2000) 중 앞 300장 (드론 타일 272 + 휴대폰 사진 28, GT 1,570개, 11종 모두 포함). test split 미사용.',
    '조건': 'CPU, imgsz 960 정사각 레터박스(predict rect=False), conf 0.001, IoU 0.7, max_det 300. 매칭·AP 는 ultralytics '
          'match_predictions(greedy) + ap_per_class 그대로. 11종 mAP 는 예측할 수 없는 클래스를 AP 0 으로 포함한 평균.',
    '레터박스_주의': 'ultralytics predict 기본값(rect=True: 1200×800 → INTER_LINEAR 960×640, 여백 없음)으로 넣으면 우리 모델의 박스가 '
              '세로로 늘어나 같은 300장 mAP50-95 가 val 보다 크게 낮다. 아래 "전처리별 우리 모델" 표 참고. '
              'predict_to_schema.py·dashboard_server.py·track_demo.py·eval_external.py 는 모두 predict/track 기본값을 쓴다.',
    '클래스무관': '클래스를 무시하고 모든 예측 박스(매핑 안 된 COCO/O365/어휘 클래스 포함, NMS 0.7)와 모든 GT 를 IoU 0.5 로 맞춤 — '
             '“쓰레기 위치를 찾기는 하는가”를 보는 지표.',
    '프롬프트': {name: PROMPTS[name] for name in PROMPTS},
    'prompt_free_매핑': 'buoy/float→Plastic_Buoy, rope→Rope, bottle→PET_Bottle, net/fishing net→Net, can/beer can/spray can→Metal, '
                     'foam→Styrofoam_Piece, glass/beer/wine bottle→Glass, plastic/plastic bag/bag→Plastic_ETC',
    '결과': rows,
    '우리모델_2000장_기준': {'P': round(diag['all'][0], 4), 'R': round(diag['all'][1], 4), 'mAP50': round(diag['all'][2], 4),
                       'mAP50-95': round(diag['all'][3], 4), '출처': 'ultralytics val, 같은 2,000장 표본 전체'},
    'ultralytics_val_대조(같은 300장)': ({'P': round(parity['all'][0], 4), 'R': round(parity['all'][1], 4),
                                      'mAP50': round(parity['all'][2], 4), 'mAP50-95': round(parity['all'][3], 4)}
                                     if parity else None),
    '결론': (f"그대로는 못 쓴다: 가장 나은 zero-shot({best['모델']} / {best['방식']})도 11종 mAP50-95 {best['mAP50-95']:.3f} "
           f"(mAP50 {best['mAP50']:.3f}) 로 우리 미세조정 모델 {ours['mAP50-95']:.3f} (mAP50 {ours['mAP50']:.3f}) 의 "
           f"{best['mAP50-95'] / ours['mAP50-95'] * 100:.0f}% 수준. COCO YOLO 는 bottle 하나만 겹쳐 사실상 PET 병 탐지기."),
}
RUNS.joinpath('zeroshot_eval.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')

f = lambda v: '-' if v is None else f'{v:.3f}'
md = ['# Zero-shot(그대로 쓰기) 평가 — 사전학습 모델 vs 우리 미세조정 모델', '',
      f"- 작성: {out['작성']}", f"- 평가셋: {out['평가셋']}", f"- 조건: {out['조건']}", f"- 클래스 무관 지표: {out['클래스무관']}",
      f"- 레터박스 주의: {out['레터박스_주의']}", '',
      '## 결론', '', out['결론'], '',
      '## 비교표 (같은 300장)', '',
      '| 모델 | 방식 | mAP50 (11종) | mAP50-95 (11종) | PET_Bottle AP50 | 클래스무관 AP50 | 클래스무관 최대 재현율 | 재현율@conf0.25 | 정밀도@conf0.25 | CPU 초/장 |',
      '|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    md.append(f"| {r['모델']} | {r['방식']} | {f(r['mAP50'])} | {f(r['mAP50-95'])} | {f(r['PET_Bottle_AP50'])} | "
              f"{f(r['클래스무관_AP50'])} | {f(r['클래스무관_최대재현율@IoU0.5'])} | {f(r['클래스무관_재현율@conf0.25'])} | "
              f"{f(r['클래스무관_정밀도@conf0.25'])} | {r['CPU_s_per_img'] or '-'} |")
b2 = out['우리모델_2000장_기준']
md += ['', f"참고: 우리 모델의 같은 2,000장 전체 ultralytics val = P {b2['P']:.3f} R {b2['R']:.3f} mAP50 {b2['mAP50']:.3f} "
       f"mAP50-95 {b2['mAP50-95']:.3f}."]
if parity:
    pv = out['ultralytics_val_대조(같은 300장)']
    md.append(f"이 스크립트 채점 검증: 같은 300장을 ultralytics val 로 재면 mAP50 {pv['mAP50']:.3f} / mAP50-95 {pv['mAP50-95']:.3f} "
              f"(이 표의 우리 모델 {ours['mAP50']:.3f} / {ours['mAP50-95']:.3f}).")
pre_path = S / 'out' / 'pre' / 'metrics_pre.json'
if pre_path.is_file():
    pre = json.loads(pre_path.read_text(encoding='utf-8'))
    labels = {'ours_rect_300': 'predict 기본 (rect=True, INTER_LINEAR 960×640, 여백 없음) ← 현재 추론 스크립트',
              'ours_300': 'predict(rect=False) 정사각 960×960, INTER_LINEAR',
              'ours_area_square_300': 'INTER_AREA 로 960 축소 후 정사각 레터박스',
              'ours_area_valpad_300': 'INTER_AREA 로 960 축소 + 사방 16px 회색 여백 (992×672, ultralytics val 과 같은 입력)',
              'ours_valjson_300': '(참고) ultralytics model.val 의 예측을 이 채점기로 — multi_label NMS (상자당 여러 클래스)'}
    out['전처리별_우리모델'] = {labels[k]: {m: round(v['cls'][m], 4) for m in ('P', 'R', 'mAP50', 'mAP50-95')}
                          for k, v in pre.items() if k in labels}
    md += ['', '## 전처리별 우리 모델 (같은 300장, 같은 가중치)', '', '| 입력 전처리 | P | R | mAP50 | mAP50-95 |', '|---|---|---|---|---|']
    for name, v in out['전처리별_우리모델'].items():
        md.append(f"| {name} | {v['P']:.3f} | {v['R']:.3f} | {v['mAP50']:.3f} | {v['mAP50-95']:.3f} |")
    if parity:
        pv = out['ultralytics_val_대조(같은 300장)']
        md.append(f"| (참고) ultralytics model.val 자체 출력 | {pv['P']:.3f} | {pv['R']:.3f} | {pv['mAP50']:.3f} | {pv['mAP50-95']:.3f} |")
    md += ['', '- 채점기 검증: model.val 의 예측을 이 스크립트로 채점하면 model.val 숫자와 같다 → 채점 차이는 없음.',
           '- val 과 predict 의 남은 차이(0.57 vs 0.61)는 val 이 multi_label NMS(한 상자에 여러 클래스 후보)를 써서 생기는 평가 이득으로, '
           '한 상자에 한 클래스만 내는 실제 추론에서는 얻을 수 없다. 즉 val/test mAP 는 배포 추론보다 다소 높게 나온다.',
           '- 반면 rect 기본값 → 정사각/여백 레터박스 차이(0.44 → 0.55~0.57)는 추론 코드만 바꾸면 얻는 실제 이득이다 '
           '(predict/track 호출에 rect=False 추가, 또는 INTER_AREA 축소 + 16px 여백).']
    RUNS.joinpath('zeroshot_eval.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
md += ['', '## 클래스별 AP50', '', '| 클래스 | ' + ' | '.join(r['tag'].replace('_300', '') for r in rows) + ' |',
       '|---|' + '---|' * len(rows)]
for name in NAMES:
    md.append(f'| {name} | ' + ' | '.join(f(r['클래스별_AP50'].get(name)) for r in rows) + ' |')
md += ['', '## 사용한 프롬프트 (YOLOE, 영어 텍스트; 여러 개면 같은 클래스로 합친 뒤 클래스별 NMS 0.7)', '',
       '| 클래스 | A: 이름 그대로 | B: 드론 시점 묘사 |', '|---|---|---|']
for name in NAMES:
    md.append(f"| {name} | {' / '.join(PROMPTS['plain'][name])} | {' / '.join(PROMPTS['desc'][name])} |")
md += ['', f"prompt-free 모델 어휘 매핑: {out['prompt_free_매핑']}", '',
       '## 재현', '', '`scripts/zeroshot/` (pred_ultra.py → metrics.py → report.py), CPU 전용 (`CUDA_VISIBLE_DEVICES=`).',
       '가중치: ultralytics 공식 assets (yolo26m/l.pt, yolo26l-objv1-150.pt, yoloe-26l-seg.pt, yoloe-26l-seg-pf.pt, mobileclip2_b.ts).',
       '', '시각 비교: `demo/zeroshot_compare.jpg` (정답 | 우리 모델 | COCO YOLO26m | YOLOE-26l 최적 프롬프트, conf ≥ 0.25).', '']
RUNS.joinpath('zeroshot_eval.md').write_text('\n'.join(md), encoding='utf-8')
print('\n'.join(md[:20]))
