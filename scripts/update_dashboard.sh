#!/usr/bin/env bash
# 새 가중치로 기준선 대시보드 재생성: aihub_full_grouped test(학습에 안 쓴 촬영 그룹)에서 그룹별로 고르게 N장 → 추론
# → dashboard/predictions/test_predictions.json · dashboard_data.json · index.html · deploy/index.html.
#
# 사용법
#   scripts/update_dashboard.sh [가중치]              # 기본 models/marine_waste_full_final.pt, GPU 0
#   DEVICE=cpu N=20 scripts/update_dashboard.sh runs/xxx/weights/best.pt
# 환경변수: N=300 DEVICE=0 IMGSZ=960 CONF=25 SEED=2026 MODEL_VERSION=(기본: 가중치 이름) PYTHON=.venv/bin/python
set -euo pipefail
cd "$(dirname "$0")/.."

WEIGHTS="${1:-models/marine_waste_full_final.pt}"
[[ -f "$WEIGHTS" ]] || { echo "가중치 파일 없음: $WEIGHTS" >&2; exit 1; }
PYTHON="${PYTHON:-.venv/bin/python}"

"$PYTHON" scripts/build_dashboard.py --self-test
"$PYTHON" scripts/predict_to_schema.py --weights "$WEIGHTS" \
  --data data/processed/aihub_full_grouped --split test \
  --sample "${N:-300}" --seed "${SEED:-2026}" --conf "${CONF:-25}" \
  --imgsz "${IMGSZ:-960}" --device "${DEVICE:-0}" \
  ${MODEL_VERSION:+--model-version "$MODEL_VERSION"}

git status --short dashboard 2>/dev/null || true
