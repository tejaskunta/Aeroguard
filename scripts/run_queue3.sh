#!/usr/bin/env bash
# GPU queue 3: detector-side hard negatives (I4) and the strict cross-source split (I5).
# Waits until the GPU has >= 4 GB free (the user renders video on it), then runs one job
# at a time. Idempotent: finished steps are skipped. Datasets: scripts/build_gpu_datasets.py.
#   I4  det_hardneg_s{0,1,2}: YOLOv8s on the hard-negative train list, same recipe as the main
#       detectors (75 ep, batch 8, 640, patience 20); records with that seed's selection-free
#       verifier -> paper_results/det_hardneg/s{k}/
#   I5  xsrc_{A,B}: detector + own-crop verifier (fixed 30 ep) trained on the training sources,
#       records on the held-out source -> paper_results/xsrc/{A,B}/
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
GD=paper_results/gpu_datasets
IND=paper_results/stage2_indep
FLOOR=0.005
step() { echo "=== $(date '+%H:%M:%S') $*"; }

wait_gpu() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge 4000 ]; then
      sleep 60
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
      [ "${free:-0}" -ge 4000 ] && return 0
    fi
    sleep 120
  done
}

# newest run of that name (a crashed earlier attempt leaves <name>/, the re-run is <name>-2/)
weights_of() { ls -t $(find runs \( -path "*/$1/weights/$2" -o -path "*/$1-*/weights/$2" \) 2>/dev/null) 2>/dev/null | head -1; }

train_det() {  # name data seed
  mkdir -p paper_results/gpu_done
  [ -f "paper_results/gpu_done/$1" ] && return 0
  wait_gpu
  step "train detector $1"
  $PY src/training/week3_train_yolov8.py --data "$2/data.yaml" --model yolov8s.pt --epochs 75 --batch 8 \
      --patience 20 --save-period 5 --seed "$3" --name "$1" --no-export || return 1
  touch "paper_results/gpu_done/$1"
}

hardneg() {  # seed
  local s=$1 out=paper_results/det_hardneg/s$1
  [ -f "$out/raw_preds_test.json" ] && return 0
  train_det "det_hardneg_s$s" "$GD/hardneg" "$s" || return 1
  wait_gpu
  step "I4 dump seed $s"
  $PY src/analysis/dump_raw_stage2.py --yolo "$(weights_of det_hardneg_s$s last.pt)" \
      --cls "$IND/s$s/cls/best.pt" --out "$out" --conf $FLOOR || return 1
}

xsrc() {  # fold
  local f=$1 out=paper_results/xsrc/$1
  [ -f "$out/raw_preds_test.json" ] && return 0
  train_det "det_xsrc_$f" "$GD/xsrc_$f" 0 || return 1
  local e20; e20=$(weights_of "det_xsrc_$f" epoch20.pt)
  if [ ! -f "$out/crops/manifest.csv" ]; then
    wait_gpu; step "I5 crops fold $f"
    $PY src/pipeline/phase5_build_crops.py --data "$GD/xsrc_$f" --out "$out/crops" --yolo "$e20" --seed 0 || return 1
  fi
  if [ ! -f "$out/cls/best.pt" ]; then
    wait_gpu; step "I5 verifier fold $f"
    $PY src/training/phase5_train_stage2.py --crops "$out/crops" --out "$out/cls" --ratio 1 --seed 0 \
        --epochs 30 --select last || return 1
  fi
  wait_gpu; step "I5 dump fold $f"
  $PY src/analysis/dump_raw_stage2.py --yolo "$(weights_of det_xsrc_$f last.pt)" --cls "$out/cls/best.pt" \
      --out "$out" --conf $FLOOR --data "$GD/xsrc_$f" || return 1
}

hardneg 0 || exit 1
xsrc A || exit 1
hardneg 1 || exit 1
hardneg 2 || exit 1
xsrc B || exit 1
step "ALL DONE"
