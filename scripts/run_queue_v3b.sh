#!/usr/bin/env bash
# v3 improvement ladder, PC track (RUN_LOG amendment 2): arm S (YOLOv8s) and arm SP (YOLOv8s-P2, backbone
# transferred from yolov8s.pt) on v2 train + SULAND train (paper_results/gpu_datasets/v3_SUL), base recipe
# (75 ep, 640, patience 20, save_period 5, batch 8; SP drops to batch 4 only if the smoke test runs out of memory).
# Waits for the arm-N queue to finish ("ALL DONE" in logs/queue_v3.log), then the same GPU guard as queue 5/v3.
# Usage: bash scripts/run_queue_v3b.sh S_s0 SP_s0 S_s1 SP_s1 S_s2 SP_s2   (logs to logs/queue_v3b.log)
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
DATA=paper_results/gpu_datasets/v3_SUL/data.yaml
step() { echo "=== $(date '+%m-%d %H:%M:%S') $*"; }
gpu_free_now() {
  tasklist 2>/dev/null | grep -qi "UnrealEditor" && return 1
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  [ "${free:-0}" -ge 6000 ]
}
wait_gpu() { local ok=0; while [ $ok -lt 5 ]; do if gpu_free_now; then ok=$((ok + 1)); else ok=0; fi; sleep 60; done; }
mkdir -p paper_results/gpu_done
step "waiting for the arm-N queue"
while ! grep -aq "ALL DONE" logs/queue_v3.log 2>/dev/null; do sleep 120; done
SP_BATCH=8
if [ ! -f paper_results/gpu_done/sp_batch ]; then
  wait_gpu; step "SP smoke test (batch 8, 1 epoch, 2% of train)"
  if $PY -c "
from ultralytics import YOLO
m = YOLO('yolov8s-p2.yaml').load('yolov8s.pt')
m.train(data='$DATA', epochs=1, imgsz=640, batch=8, device=0, workers=2, fraction=0.02, val=False, plots=False,
        project='runs/smoke', name='sp_smoke', exist_ok=True)
"; then echo 8 > paper_results/gpu_done/sp_batch; else echo 4 > paper_results/gpu_done/sp_batch; step "SP smoke test FAILED at batch 8 -> batch 4"; fi
fi
SP_BATCH=$(cat paper_results/gpu_done/sp_batch)
for r in "$@"; do
  [ -f paper_results/gpu_done/det_v3_$r ] && continue
  arm=${r%_s*}
  case "$arm" in
    S)  M="--model yolov8s.pt"; B=8;;
    SP) M="--model yolov8s-p2.yaml --pretrained yolov8s.pt"; B=$SP_BATCH;;
    *)  step "unknown arm $arm"; continue;;
  esac
  wait_gpu; step "train det_v3_$r ($M, batch $B)"
  $PY src/training/week3_train_yolov8.py --data $DATA $M \
      --epochs 75 --batch $B --patience 20 --save-period 5 --seed "${r##*_s}" --name det_v3_$r --no-export || { step "FAILED $r"; continue; }
  touch paper_results/gpu_done/det_v3_$r
done
step "ALL DONE"
