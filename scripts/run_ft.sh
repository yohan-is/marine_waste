#!/usr/bin/env bash
# 미세조정 재학습 → val 로 승자 결정(1 epoch 가중치 vs 미세조정) → test 1회 평가 → 대시보드·외부평가·데모 갱신.
# 다시 실행하면 끝난 단계는 건너뛰고 이어서 한다. 로그: runs/full.log, runs/ft_train.log
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
FULL=data/processed/aihub_full_grouped
BASE_VAL=0.58125   # 본 학습 1 epoch (models/marine_waste_full_ep1_best.pt) 의 val mAP50-95
log() { echo "[$(date '+%F %T')] ft: $*"; }
FT="--folds 1 --data-root $FULL --name ft1 --model models/marine_waste_full_ep1_best.pt --imgsz 960 --batch 6
    --epochs 5 --optimizer MuSGD --hyp lr0=0.0015 --hyp warmup_epochs=0.5 --hyp warmup_bias_lr=0.0015
    --hyp mixup=0.0 --hyp close_mosaic=2 --hyp patience=100"

if [ ! -f runs/marine_waste_ft1_single/DONE ]; then
  for try in $(seq 1 30); do
    log "미세조정 시도 $try"
    systemd-inhibit --what=sleep:idle --why="marine waste fine-tune" \
      $PY scripts/train_local.py $FT --skip-final >> runs/ft_train.log 2>&1 && break
    log "실패 — 3분 뒤 이어서"; tail -c 1200 runs/ft_train.log | tr '\r' '\n' | tail -6; sleep 180
  done
fi
[ -f runs/marine_waste_ft1_single/DONE ] || log "FAIL: 미세조정이 끝나지 않음 — 1 epoch 가중치로 진행"

FT_VAL=$(python3 -c "
import csv
try: print(max(float(r['metrics/mAP50-95(B)']) for r in ({k.strip(): v for k, v in row.items()} for row in csv.DictReader(open('runs/marine_waste_ft1_single/results.csv')))))
except Exception: print(0)")
WIN=$(python3 -c "print('ft1' if $FT_VAL > $BASE_VAL else 'full')")
log "val mAP50-95: 미세조정 $FT_VAL vs 기준 $BASE_VAL → 최종 모델 = $WIN"

if [ ! -f runs/final_choice.txt ]; then
  if [ "$WIN" = ft1 ]; then
    $PY scripts/train_local.py $FT >> runs/ft_train.log 2>&1 || { log "FAIL: ft1 test 평가"; exit 6; }
    cp models/marine_waste_ft1_final.pt models/marine_waste_full_final.pt
    cp runs/ft1_metrics.json runs/final_metrics.json; cp runs/ft1_model_card.md runs/final_model_card.md
  else
    touch runs/marine_waste_full_single/DONE   # 18 epoch 를 다 돌지 않았지만 여기서 확정 (best.pt = 1 epoch)
    $PY scripts/train_local.py --folds 1 --data-root $FULL --name full --model yolo26m.pt --imgsz 960 --batch -1 \
        --epochs 18 --no-oversample --optimizer MuSGD >> runs/full_train.log 2>&1 || { log "FAIL: full test 평가"; exit 6; }
    cp runs/full_metrics.json runs/final_metrics.json; cp runs/full_model_card.md runs/final_model_card.md
  fi
  echo "$WIN ft_val=$FT_VAL base_val=$BASE_VAL" > runs/final_choice.txt
  log "test 평가 완료 → models/marine_waste_full_final.pt"
fi

# 후처리 (실패해도 다음 단계로)
W=models/marine_waste_full_final.pt
[ -f runs/external_eval.json ] || { log "외부 데이터 평가"; $PY -I scripts/eval_external.py --weights $W --imgsz 960 --label "최종 모델 (AI Hub 전체)" > runs/external_eval.log 2>&1 || log "FAIL: 외부 평가"; }
[ -f demo/flyover_tracked.mp4 ] || { log "추적 데모"; $PY scripts/track_demo.py --source demo/flyover.mp4 --weights $W --half --save demo/flyover_tracked.mp4 > runs/track_demo.log 2>&1 || log "FAIL: 추적 데모"; }
[ -f runs/dashboard_updated ] || { log "대시보드 갱신"; bash scripts/update_dashboard.sh $W > runs/update_dashboard.log 2>&1 && touch runs/dashboard_updated || log "FAIL: 대시보드 갱신"; }
touch runs/ft_done
log "DONE: 전체 완료"
