#!/usr/bin/env bash
# 대체 모델(YOLO26l)이 val 에서 이겨 최종 모델로 채택: test 1회 평가 → 최종 파일 교체 → 후처리 재실행. 로그: runs/adopt_alt.log
cd "$(dirname "$0")/.." || exit 1
exec >> runs/adopt_alt.log 2>&1
PY=.venv/bin/python
log() { echo "[$(date '+%F %T')] adopt: $*"; }
. runs/alt_settings.env
if [ ! -f models/marine_waste_alt_l960_final.pt ]; then
  log "test 평가"
  $PY scripts/train_local.py --folds 1 --data-root data/processed/alt_dedup --name alt_l960 --model $MODEL --imgsz 960 --batch -1 \
      --epochs 30 --optimizer MuSGD --hyp time=$HOURS --hyp lr0=0.003 --hyp warmup_bias_lr=0.003 --hyp warmup_epochs=1 \
      --hyp close_mosaic=2 --hyp patience=100 >> runs/alt_train.log 2>&1 || { log "FAIL: test 평가"; exit 6; }
fi
[ -f models/marine_waste_alt_l960_final.pt ] || { log "FAIL: final 가중치 없음"; exit 7; }
if ! grep -q alt_l960 runs/final_choice.txt; then
  for f in runs/external_eval.json runs/external_eval.md demo/flyover_tracked.mp4 demo/flyover_tracked.json; do
    [ -f "$f" ] && mv "$f" "${f%.*}_ft1.${f##*.}"
  done
  rm -f runs/dashboard_updated
  cp models/marine_waste_alt_l960_final.pt models/marine_waste_full_final.pt
  cp runs/alt_l960_metrics.json runs/final_metrics.json; cp runs/alt_l960_model_card.md runs/final_model_card.md
  echo "alt_l960 val=0.60581 vs ft1 val=0.58811" > runs/final_choice.txt
  log "최종 모델 교체 → YOLO26l"
fi
W=models/marine_waste_full_final.pt
[ -f runs/external_eval.json ] || { log "외부 평가"; $PY -I -u scripts/eval_external.py --weights $W --imgsz 960 --label "최종 모델 YOLO26l (AI Hub 전체)" > runs/external_eval.log 2>&1 || log "FAIL: 외부 평가"; }
[ -f demo/flyover_tracked.mp4 ] || { log "추적 데모"; $PY scripts/track_demo.py --source demo/flyover.mp4 --weights $W --half --save demo/flyover_tracked.mp4 > runs/track_demo.log 2>&1 || log "FAIL: 추적 데모"; }
[ -f runs/dashboard_updated ] || { log "대시보드 갱신"; bash scripts/update_dashboard.sh $W > runs/update_dashboard.log 2>&1 && touch runs/dashboard_updated || log "FAIL: 대시보드 갱신"; }
log "DONE"
