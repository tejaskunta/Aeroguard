#!/usr/bin/env bash
# GPU queue 4 (review fixes). Runs only when the GPU is really free: no UnrealEditor process
# and >= 6 GB free for 5 consecutive minutes, re-checked before every step (the user renders
# video on the same 8 GB card; sharing it crashed both sides before).
#   M1  matched verifier for each hard-negative detector (seeds 0-2): crops mined by that
#       detector's own epoch-20 checkpoint, verifier trained with the selection-free recipe
#       (fixed 30 epochs, final weights) -> paper_results/det_hardneg/s{k}/matched/
#   M4  random-repeat control detector (seed 0): same list size as hardneg, random repeats and
#       random background crops -> paper_results/det_randrep/s0/
# Idempotent; logs to logs/queue4.log.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
DATA="C:/Users/Delta/Downloads/Landmine_project/Datasets/landmine_combined_v2"
GD=paper_results/gpu_datasets
IND=paper_results/stage2_indep
FLOOR=0.005
step() { echo "=== $(date '+%H:%M:%S') $*"; }

gpu_free_now() {
  tasklist 2>/dev/null | grep -qi "UnrealEditor" && return 1
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  [ "${free:-0}" -ge 6000 ]
}
wait_gpu() {
  local ok=0
  while [ $ok -lt 5 ]; do
    if gpu_free_now; then ok=$((ok + 1)); else ok=0; fi
    sleep 60
  done
}
weights_of() { ls -t $(find runs \( -path "*/$1/weights/$2" -o -path "*/$1-*/weights/$2" \) 2>/dev/null) 2>/dev/null | head -1; }

matched() {  # seed
  local s=$1 out=paper_results/det_hardneg/s$1/matched
  [ -f "$out/raw_preds_test.json" ] && return 0
  if [ ! -f "$out/crops/manifest.csv" ]; then
    wait_gpu; step "M1 crops seed $s"
    $PY src/pipeline/phase5_build_crops.py --data "$DATA" --out "$out/crops" \
        --yolo "$(weights_of det_hardneg_s$s epoch20.pt)" --seed "$s" || return 1
  fi
  if [ ! -f "$out/cls/best.pt" ]; then
    wait_gpu; step "M1 verifier seed $s"
    $PY src/training/phase5_train_stage2.py --crops "$out/crops" --out "$out/cls" --ratio 1 --seed "$s" \
        --epochs 30 --select last || return 1
  fi
  wait_gpu; step "M1 dump seed $s"
  $PY src/analysis/dump_raw_stage2.py --yolo "$(weights_of det_hardneg_s$s last.pt)" --cls "$out/cls/best.pt" \
      --out "$out" --conf $FLOOR || return 1
}

randrep() {
  local out=paper_results/det_randrep/s0
  [ -f "$out/raw_preds_test.json" ] && return 0
  mkdir -p paper_results/gpu_done
  if [ ! -f paper_results/gpu_done/det_randrep_s0 ]; then
    wait_gpu; step "M4 train detector det_randrep_s0"
    $PY src/training/week3_train_yolov8.py --data "$GD/randrep/data.yaml" --model yolov8s.pt --epochs 75 \
        --batch 8 --patience 20 --save-period 5 --seed 0 --name det_randrep_s0 --no-export || return 1
    touch paper_results/gpu_done/det_randrep_s0
  fi
  wait_gpu; step "M4 dump"
  $PY src/analysis/dump_raw_stage2.py --yolo "$(weights_of det_randrep_s0 last.pt)" \
      --cls "$IND/s0/cls/best.pt" --out "$out" --conf $FLOOR || return 1
}

matched 0 || exit 1
matched 1 || exit 1
matched 2 || exit 1
step "M1 eval"; $PY src/analysis/hardneg_matched.py || exit 1
randrep || exit 1
step "M4 eval"; $PY src/analysis/hardneg_matched.py || exit 1
step "ALL DONE"
