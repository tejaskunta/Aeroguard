#!/usr/bin/env bash
# RUN_LOG v3 amendment 5 (a): SULAND-only control SO, seeds 0-2, base recipe, same GPU guard as the queues.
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
for k in 0 1 2; do
  r=SO_s$k
  [ -f paper_results/gpu_done/det_v3_$r ] && continue
  wait_gpu; step "train det_v3_$r"
  $PY src/training/week3_train_yolov8.py --data paper_results/gpu_datasets/v3_SO/data.yaml --model yolov8s.pt \
      --epochs 75 --batch 8 --patience 20 --save-period 5 --seed $k --name det_v3_$r --no-export || { step "FAILED $r"; continue; }
  touch paper_results/gpu_done/det_v3_$r
done
step "ALL DONE"
