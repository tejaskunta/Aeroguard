#!/usr/bin/env bash
# v3 PC-track trainings (FINAL_PLAN_2DAY): arm N (and any other v3 arm) on the RTX 4070, same recipe as
# BASE (yolov8s, 75 ep, batch 8, 640, patience 20, save_period 5, seed from the run name).
# Usage: bash scripts/run_queue_v3.sh N_s0 N_s1 ...   dataset: paper_results/gpu_datasets/v3_<ARM>/data.yaml
# Same GPU guard as queue 5 (no UnrealEditor, >= 6 GB free for 5 consecutive minutes), re-checked before
# every run. Idempotent via paper_results/gpu_done/det_v3_<run>; logs to logs/queue_v3.log.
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
  [ -f paper_results/gpu_done/det_v3_$r ] && continue
  arm=${r%_s*}
  wait_gpu; step "train det_v3_$r"
  $PY src/training/week3_train_yolov8.py --data paper_results/gpu_datasets/v3_$arm/data.yaml --model yolov8s.pt \
      --epochs 75 --batch 8 --patience 20 --save-period 5 --seed "${r##*_s}" --name det_v3_$r --no-export || { step "FAILED $r"; continue; }
  touch paper_results/gpu_done/det_v3_$r
done
step "ALL DONE"
