#!/usr/bin/env bash
# 비교 학습(run_compare.sh)이 끝나면 조합을 고르고 전체 데이터 본 학습 → test 평가까지 무인으로 진행한다.
# 다시 실행하면 이어서 한다 (train_local.py 가 last.pt 에서 resume). 로그: runs/full.log, runs/full_train.log
#   조합을 직접 정하려면 runs/full_choice.env 에 MODEL= IMGSZ= EPOCHS= 를 써 두면 자동 선택을 건너뛴다.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
SUB=data/processed/aihub_subset_20000_grouped
FULL=data/processed/aihub_full_grouped
CHOICE=runs/full_choice.env
BUDGET_H=${BUDGET_H:-60}      # 본 학습에 쓸 시간 (test 평가 제외)
GRACE_MIN=${GRACE_MIN:-30}    # 비교가 끝난 뒤 사람이 고른 full_choice.env 를 기다리는 시간
log() { echo "[$(date '+%F %T')] $*"; }

while pgrep -f scripts/run_compare.sh >/dev/null; do sleep 60; done
log "비교 학습 스크립트 종료 확인"

if [ ! -f "$CHOICE" ]; then
  # 비교가 중간에 끊겼으면 여기서 마저 채운다 (끝난 실행은 DONE 으로 바로 넘어감)
  for cfg in "m960 yolo26m.pt 960" "m1280 yolo26m.pt 1280" "l960 yolo26l.pt 960"; do
    set -- $cfg
    [ -f "runs/marine_waste_cmp_$1_single/DONE" ] && continue
    log "비교 학습 보충: cmp_$1"
    $PY scripts/train_local.py --folds 1 --data-root "$SUB" --name "cmp_$1" --model "$2" --imgsz "$3" \
        --epochs 10 --optimizer MuSGD --skip-final >> "runs/cmp_$1.log" 2>&1 || log "FAIL: cmp_$1 (후보에서 제외)"
  done
  for _ in $(seq "$GRACE_MIN"); do [ -f "$CHOICE" ] && break; sleep 60; done
fi

if [ ! -f "$CHOICE" ]; then
  log "자동 선택"
  BUDGET_H=$BUDGET_H python3 - > "$CHOICE.tmp" <<'PY' || { log "FAIL: 자동 선택"; exit 4; }
import csv, os, sys
from pathlib import Path
CFG = {'m960': ('yolo26m.pt', 960), 'm1280': ('yolo26m.pt', 1280), 'l960': ('yolo26l.pt', 960)}
BASE_H = 2.6    # yolo26m 960 의 전체 데이터 1 epoch 실측 (학습 2.45h + 검증)
MARGIN = 0.015  # m960 보다 epoch 수가 절반쯤 되는 조합은 mAP50-95 가 이만큼 높아야 선택
budget = float(os.environ['BUDGET_H'])
stats = {}
for key in CFG:
    path = Path(f'runs/marine_waste_cmp_{key}_single/results.csv')
    if not path.is_file():
        continue
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(path.open(encoding='utf-8'))]
    if len(rows) < 8:
        continue
    stats[key] = (max(float(r['metrics/mAP50-95(B)']) for r in rows), float(rows[-1]['time']) / len(rows))
    print(f'# {key}: best mAP50-95 {stats[key][0]:.4f}, {stats[key][1] / 60:.1f} min/epoch (subset)', file=sys.stderr)
assert stats, '비교 결과 없음'
pick = 'm960' if 'm960' in stats else max(stats, key=lambda k: stats[k][0])
for key, (score, _) in stats.items():
    bar = stats[pick][0] + (MARGIN if pick == 'm960' else 0)
    if key != pick and score > bar:
        pick = key
ref = stats.get('m960', stats[pick])[1]
hours = BASE_H * stats[pick][1] / ref
epochs = max(8, min(40, int(budget / hours)))
print(f'# pick {pick}: ~{hours:.1f} h/epoch → {epochs} epochs', file=sys.stderr)
print(f'MODEL={CFG[pick][0]}\nIMGSZ={CFG[pick][1]}\nEPOCHS={epochs}')
PY
  mv "$CHOICE.tmp" "$CHOICE"
fi
. "$CHOICE"
log "본 학습 조합: MODEL=$MODEL IMGSZ=$IMGSZ EPOCHS=$EPOCHS BATCH=${BATCH:--1}"

for try in $(seq 1 30); do
  log "본 학습 시도 $try"
  if systemd-inhibit --what=sleep:idle --why="marine waste training" \
       $PY scripts/train_local.py --folds 1 --data-root "$FULL" --name full --model "$MODEL" --imgsz "$IMGSZ" \
       --batch "${BATCH:--1}" --epochs "$EPOCHS" --no-oversample --optimizer MuSGD >> runs/full_train.log 2>&1; then
    log "DONE: 본 학습 + test 평가 완료"
    exit 0
  fi
  log "실패 (종료 코드 $?) — 3분 뒤 이어서. 마지막 로그:"
  tail -c 1500 runs/full_train.log | tr '\r' '\n' | tail -8
  sleep 180
done
log "FAIL: 30번 시도 후에도 끝나지 않음"
exit 5
