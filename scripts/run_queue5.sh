#!/usr/bin/env bash
# Round-2 YOLO trainings on the PC GPU (Kaggle GPU sessions unavailable). Same guard as queue 4:
# no UnrealEditor process and >= 6 GB free for 5 consecutive minutes, re-checked before every run.
# Recipe = paper recipe (75 ep, batch 8, 640, patience 20, save_period 5). Datasets: scripts/build_round2.py.
# Idempotent (paper_results/gpu_done/det_r2_<run>); logs to logs/queue5.log.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
step() { echo "=== $(date '+%m-%d %H:%M:%S') $*"; }
gpu_free_now() {
  tasklist 2>/dev/null | grep -qi "UnrealEditor" && return 1
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  [ "${free:-0}" -ge 6000 ]
}
wait_gpu() { local ok=0; while [ $ok -lt 5 ]; do if gpu_free_now; then ok=$((ok + 1)); else ok=0; fi; sleep 60; done; }
mkdir -p paper_results/gpu_done
for r in "$@"; do
  [ -f paper_results/gpu_done/det_r2_$r ] && continue
  wait_gpu; step "train det_r2_$r"
  $PY src/training/week3_train_yolov8.py --data paper_results/gpu_datasets/r2_$r/data.yaml --model yolov8s.pt \
      --epochs 75 --batch 8 --patience 20 --save-period 5 --seed "${r##*_s}" --name det_r2_$r --no-export || { step "FAILED $r"; continue; }
  touch paper_results/gpu_done/det_r2_$r
done
step "ALL DONE"
