#!/usr/bin/env bash
# 대체 모델 학습: YOLO26l (Objects365 사전학습) @960 을 중복 제거 train(data/processed/alt_dedup)으로 학습하고
# 매 epoch grouped val 전체로 best.pt 를 고른 뒤 runs/alt_metrics.json 에 val 지표(전체 val + 고정 2,000장 표본)를 쓴다.
# test 는 평가하지 않는다 (train_local.py --skip-final). 같은 명령으로 다시 실행하면 끝난 단계는 건너뛰고 이어서 한다.
# GPU 를 미세조정(marine-train-persist → runs/ft_done)이 쓰는 동안에는 기다렸다가 비면 시작한다. 로그: runs/alt_train.log
#
# 실행 (저장소 루트에서. 지금 걸어 두어도 됨 — GPU 가 비는 즉시 시작, 세션이 끊겨도 계속):
#   systemd-run --user --unit=marine-alt --collect --working-directory="$PWD" bash scripts/train_alt.sh
#   진행: tail -f runs/alt_train.log      중지: systemctl --user stop marine-alt (다시 실행하면 이어서)
# 환경변수 (systemd-run 에는 -E 로 전달; 처음 시작할 때 정해지고 이어서 할 때는 runs/alt_settings.env 값을 그대로 씀):
#   ALT_MODEL    시작 가중치 (기본 yolo26l-objv1-150.pt = Objects365; COCO 는 yolo26l.pt)
#   ALT_DEADLINE 이 시각까지 학습을 끝냄 (기본 '2026-11-26 03:00') → 학습 시간 = min(ALT_HOURS, 남은 시간 - 1h)
#   ALT_HOURS    최대 학습 시간 (기본 15)
#   ALT_NO_WAIT=1  runs/ft_done 을 기다리지 않음 (GPU 가 비어 있는지는 항상 확인)
cd "$(dirname "$0")/.." || exit 1
exec >> runs/alt_train.log 2>&1
PY=.venv/bin/python
ALT=data/processed/alt_dedup
NAME=alt_l960
SETTINGS=runs/alt_settings.env
log() { echo "[$(date '+%F %T')] alt: $*"; }

# 0. GPU 가 빌 때까지 대기 (서비스·후처리가 끝나 runs/ft_done 이 생기고, GPU 계산 프로세스가 없을 때)
gpu_busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; }
waited=0
while systemctl --user is-active --quiet marine-train-persist.service || gpu_busy \
      || { [ -z "${ALT_NO_WAIT:-}" ] && [ ! -f runs/ft_done ]; }; do
  [ $waited = 0 ] && log "GPU 사용 중 (미세조정/후처리) — 비면 시작, 5분마다 확인"
  waited=1; sleep 300
done
log "GPU 비어 있음 → 시작"

# 1. 설정 고정 (이어서 할 때 train_local.py 의 split_state 와 같아야 하므로 처음 값을 저장해 재사용)
if [ ! -f $SETTINGS ]; then
  MODEL=${ALT_MODEL:-yolo26l-objv1-150.pt}
  DEADLINE=${ALT_DEADLINE:-2026-11-26 03:00}
  HOURS=$(python3 -c "
import datetime as d
left = (d.datetime.strptime('$DEADLINE', '%Y-%m-%d %H:%M') - d.datetime.now()).total_seconds() / 3600 - 1.0
print(round(max(2.0, min(float('${ALT_HOURS:-15}'), left)), 1))")
  printf 'MODEL=%s\nHOURS=%s\nDEADLINE="%s"\n' "$MODEL" "$HOURS" "$DEADLINE" > $SETTINGS
fi
. $SETTINGS
log "모델 $MODEL · 학습 시간 상한 ${HOURS}h · 마감 $DEADLINE"

# 2. 중복 제거 데이터 (한 번만; 원본은 읽기만 하고 링크로 구성)
if [ ! -f $ALT/groups.csv ] || [ ! -f data/processed/alt_val2000/val_sample2000.txt ]; then
  log "중복 제거 데이터 만들기"
  python3 scripts/make_alt_dataset.py || { log "FAIL: make_alt_dataset"; exit 2; }
fi

# 3. 학습 (train_local.py 단일 학습 = 매 epoch grouped val, best.pt 선택; --skip-final = test 미평가)
#    epochs 는 상한일 뿐 ultralytics time 모드가 첫 epoch 시간을 보고 HOURS 안에 끝나게 다시 정하고 LR 스케줄도 맞춘다.
#    마감을 넘기지 않도록 timeout 으로도 묶는다 (중간에 끊겨도 best.pt 는 매 epoch 저장됨).
TRAIN="--folds 1 --data-root $ALT --name $NAME --model $MODEL --imgsz 960 --batch -1 --epochs 30 --optimizer MuSGD
       --hyp time=$HOURS --hyp lr0=0.003 --hyp warmup_bias_lr=0.003 --hyp warmup_epochs=1 --hyp close_mosaic=2 --hyp patience=100 --skip-final"
if [ ! -f runs/marine_waste_${NAME}_single/DONE ]; then
  for try in $(seq 1 20); do
    left=$(python3 -c "import datetime as d; print(int((d.datetime.strptime('$DEADLINE', '%Y-%m-%d %H:%M') - d.datetime.now()).total_seconds()))")
    if [ "$left" -le 600 ]; then log "마감 도달 — 학습 중단, 있는 best.pt 로 평가"; break; fi
    log "학습 시도 $try (마감까지 $((left / 60))분)"
    systemd-inhibit --what=sleep:idle --why="marine waste alt training" \
      timeout -k 120 "$left" $PY scripts/train_local.py $TRAIN && break
    [ -f runs/marine_waste_${NAME}_single/weights/best.pt ] && [ "$left" -le 1800 ] && break
    log "실패/중단 — 2분 뒤 이어서"; sleep 120
  done
fi
BEST=runs/marine_waste_${NAME}_single/weights/best.pt
[ -f "$BEST" ] || { log "FAIL: best.pt 없음"; exit 3; }
mkdir -p models && cp "$BEST" models/marine_waste_${NAME}_best.pt

# 4. val 지표 → runs/alt_metrics.json (grouped val 전체 + 고정 2,000장 표본, 현재 모델 기준값과 차이)
if [ ! -f runs/alt_metrics.json ] || [ runs/alt_metrics.json -ot "$BEST" ]; then
  log "val 평가"
  $PY scripts/alt_metrics.py --name $NAME --weights "$BEST" --device 0 || { log "FAIL: alt_metrics"; exit 4; }
fi
log "DONE: runs/alt_metrics.json, models/marine_waste_${NAME}_best.pt"
python3 -c "
import json; d = json.load(open('runs/alt_metrics.json'))
for k in ('val_full', 'val_sample2000'):
    if k in d: print(k, {m: d[k][m] for m in ('P', 'R', 'mAP50', 'mAP50-95')})
print('delta', d.get('delta_vs_ft1_val_full'), d.get('delta_vs_baseline_sample2000'))"
