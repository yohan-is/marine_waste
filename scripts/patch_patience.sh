#!/usr/bin/env bash
# 본 학습의 조기 종료(patience 10)를 끈다. 실행 중인 프로세스는 값을 못 바꾸므로 epoch 경계에서 잠깐 멈추고
# last.pt 의 train_args 를 고친 뒤 이어서 학습한다. 사용: patch_patience.sh <이 epoch 가 끝나면 적용>
cd "$(dirname "$0")/.." || exit 1
RUN=runs/marine_waste_full_single
WAIT=${1:?epoch}
log() { echo "[$(date '+%F %T')] patience: $*" >> runs/full.log; }
while [ "$(($(wc -l < $RUN/results.csv) - 1))" -lt "$WAIT" ]; do sleep 30; done
sleep 90   # epoch 끝의 last.pt 저장이 끝나길 기다림
systemctl --user stop marine-train-keeper.timer
systemctl --user stop marine-train.service marine-train-persist.service 2>/dev/null
sleep 10; pkill -f scripts/train_local.py; sleep 5
cp $RUN/weights/last.pt $RUN/weights/last_before_patch.pt
CUDA_VISIBLE_DEVICES="" .venv/bin/python - "$RUN/weights/last.pt" <<'PY' >> runs/full.log 2>&1 && log "patience 100 으로 변경" || { log "변경 실패 — 원본으로 복구"; cp $RUN/weights/last_before_patch.pt $RUN/weights/last.pt; }
import sys, torch
path = sys.argv[1]
ckpt = torch.load(path, map_location='cpu', weights_only=False)
print('epoch', ckpt['epoch'], 'patience', ckpt['train_args']['patience'], '→ 100')
ckpt['train_args']['patience'] = 100
torch.save(ckpt, path + '.tmp')
check = torch.load(path + '.tmp', map_location='cpu', weights_only=False)
assert check['train_args']['patience'] == 100 and check['epoch'] == ckpt['epoch'] and check['optimizer'] is not None
import os; os.replace(path + '.tmp', path)
PY
systemctl --user start marine-train-persist.service
systemctl --user start marine-train-keeper.timer
log "학습 재개"
