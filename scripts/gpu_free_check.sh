#!/usr/bin/env bash
# Prints FREE or BUSY: is the SafeMineAI paper's last GPU training run (N seed 4) finished?
# Usage: bash scripts/gpu_free_check.sh   (run from anywhere)
cd "$(dirname "$0")/.."
m=paper_results/gpu_done/det_v3_N_s4
if [ -f "$m" ] && ! grep -aq "^HOLD" "$m" && ! ps -ef | grep -v grep | grep -q "week3_train_yolov8"; then
  echo "FREE: paper GPU training is finished (N_s4 done, no training process). Remaining paper jobs are CPU-only."
else
  echo "BUSY: paper GPU training still running (N_s4 not finished)."
  grep -a "^=== " logs/queue_v3.log | tail -1
  d=runs/detect/runs/detect/det_v3_N_s4
  [ -f $d/results.csv ] && echo "N_s4 progress: epoch $(($(wc -l < $d/results.csv)-1)) of 75 (about 1.1 min per epoch)"
fi
exit 0
