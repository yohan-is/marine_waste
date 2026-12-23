#!/usr/bin/env bash
# 다운로드 완료 대기 → 전체/부분 데이터셋 준비 → 모델·해상도 비교 학습 (val 만 사용, test 미접촉).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
echo "[$(date '+%F %T')] 다운로드 완료 대기"
while pgrep -f download_all.sh >/dev/null; do sleep 60; done
grep -q 53255 data/aihub/.done_keys || { echo "FAIL: 해안 학습 이미지(53255) 다운로드가 끝나지 않고 종료됨"; exit 2; }
ls data/aihub/123*/01.데이터/1.Training/원천데이터/ || exit 2
sleep 150   # prepare 의 --settle(2분) 경과 대기
echo "[$(date '+%F %T')] 데이터 준비"
python3 scripts/prepare_aihub_full.py --split grouped || { echo "FAIL: prepare full"; exit 3; }
python3 scripts/prepare_aihub_full.py --split grouped --subset 20000 || { echo "FAIL: prepare subset"; exit 3; }
SUB=data/processed/aihub_subset_20000_grouped
for cfg in "m960 yolo26m.pt 960" "m1280 yolo26m.pt 1280" "l960 yolo26l.pt 960"; do
  set -- $cfg
  echo "[$(date '+%F %T')] 비교 학습 $1"
  $PY scripts/train_local.py --folds 1 --data-root "$SUB" --name "cmp_$1" --model "$2" --imgsz "$3" \
      --epochs 10 --optimizer MuSGD --skip-final > "runs/cmp_$1.log" 2>&1 || echo "FAIL: cmp_$1 (runs/cmp_$1.log)"
done
echo "[$(date '+%F %T')] 비교 결과 (epoch별 mAP50-95 최고값)"
$PY - <<'PYEOF'
import csv, glob
for f in sorted(glob.glob('runs/marine_waste_cmp_*/results.csv')):
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(f))]
    b = max(rows, key=lambda r: float(r['metrics/mAP50-95(B)']))
    print(f, 'epochs', len(rows), 'best_ep', b['epoch'], 'P', b['metrics/precision(B)'], 'R', b['metrics/recall(B)'],
          'mAP50', b['metrics/mAP50(B)'], 'mAP50-95', b['metrics/mAP50-95(B)'], 'time_s', rows[-1].get('time'))
PYEOF
