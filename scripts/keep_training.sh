#!/usr/bin/env bash
# 10분마다 타이머가 부른다: 재학습 파이프라인이 안 끝났는데 아무것도 안 돌고 있으면 다시 띄운다 (재부팅·강제 종료 대비).
cd "$(dirname "$0")/.." || exit 1
[ -f runs/ft_done ] && exit 0                         # 전부 끝남
pgrep -f scripts/run_ft.sh >/dev/null && exit 0        # 돌고 있음
echo "[$(date '+%F %T')] keeper: 멈춰 있어 다시 시작" >> runs/full.log
systemctl --user start marine-train-persist.service
