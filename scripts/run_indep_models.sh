#!/usr/bin/env bash
# GPU queue for the reviewer-fix experiments (run sequentially, one GPU job at a time).
#
#  A. 512x288 records for the five evaluated pipelines (re-select thresholds at the
#     deployed input size)                               -> paper_results/stage2_512x288/s{k}/
#  B. selection-free ("independent") pipelines: detector last.pt for every seed (no
#     val checkpoint choice), verifier trained on THAT seed's own crops for a fixed
#     30 epochs with the final weights kept (no val early stopping)
#                                                        -> paper_results/stage2_indep/s{k}/
#  C. same, without detector-mined hard negatives        -> paper_results/stage2_indep/s{k}/nohard/
#
# Usage: bash scripts/run_indep_models.sh   (idempotent: finished steps are skipped)
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
R=runs/detect/runs/detect
DATA="C:/Users/Delta/Downloads/Landmine_project/Datasets/landmine_combined_v2"
IND=paper_results/stage2_indep
LOW=paper_results/stage2_512x288
FLOOR=0.005
mkdir -p logs "$IND" "$LOW"

det_eval() {  # detector checkpoint used in the paper's main evaluation (val-chosen)
  case $1 in 0|3) echo "$R/landmine_yolov8s_75ep_s$1_v2/weights/last.pt";;
             *)   echo "$R/landmine_yolov8s_75ep_s$1_v2/weights/best.pt";; esac; }
cls_eval() {
  case $1 in 0|1|2) echo "paper_results/stage2/s2_ratio1_s$1/best.pt";;
             *)     echo "paper_results/stage2/s2_ratio1_s$1/cls/best.pt";; esac; }
crops_of() {
  case $1 in 0) echo "paper_results/stage2/crops";;
             1|2) echo "$IND/s$1/crops";;
             *) echo "paper_results/stage2/s2_ratio1_s$1/crops";; esac; }
step() { echo "=== $(date '+%H:%M:%S') $*"; }

# ---- A. deployed-resolution records (original evaluated models)
for s in 0 1 2 3 4; do
  [ -f "$LOW/s$s/raw_preds_test.json" ] && continue
  step "A 512x288 dump seed $s"
  $PY src/analysis/dump_raw_stage2.py --yolo "$(det_eval $s)" --cls "$(cls_eval $s)" \
      --out "$LOW/s$s" --conf $FLOOR --imgsz 288,512 || exit 1
done

# ---- B1. own crops for seeds 1, 2 (FP negatives mined by that seed's epoch-20 detector)
for s in 1 2; do
  [ -f "$IND/s$s/crops/manifest.csv" ] && continue
  step "B crops seed $s"
  $PY src/pipeline/phase5_build_crops.py --data "$DATA" --out "$IND/s$s/crops" \
      --yolo "$R/landmine_yolov8s_75ep_s${s}_v2/weights/epoch20.pt" --seed $s || exit 1
done

# ---- B2. selection-free verifiers
for s in 0 1 2 3 4; do
  [ -f "$IND/s$s/cls/best.pt" ] && continue
  step "B train verifier seed $s (fixed 30 epochs, last weights)"
  $PY src/training/phase5_train_stage2.py --crops "$(crops_of $s)" --out "$IND/s$s/cls" \
      --ratio 1 --seed $s --epochs 30 --select last || exit 1
done

# ---- B3. records: detector last.pt + selection-free verifier
for s in 0 1 2 3 4; do
  [ -f "$IND/s$s/raw_preds_test.json" ] && continue
  step "B dump seed $s"
  $PY src/analysis/dump_raw_stage2.py --yolo "$R/landmine_yolov8s_75ep_s${s}_v2/weights/last.pt" \
      --cls "$IND/s$s/cls/best.pt" --out "$IND/s$s" --conf $FLOOR || exit 1
done

# ---- C. no-hard-negative ablation verifiers + records
for s in 0 1 2 3 4; do
  if [ ! -f "$IND/s$s/cls_nohard/best.pt" ]; then
    step "C train no-hard-negative verifier seed $s"
    $PY src/training/phase5_train_stage2.py --crops "$(crops_of $s)" --out "$IND/s$s/cls_nohard" \
        --ratio 1 --seed $s --epochs 30 --select last --exclude-kind yolo_fp || exit 1
  fi
  if [ ! -f "$IND/s$s/nohard/raw_preds_test.json" ]; then
    step "C dump seed $s"
    $PY src/analysis/dump_raw_stage2.py --yolo "$R/landmine_yolov8s_75ep_s${s}_v2/weights/last.pt" \
        --cls "$IND/s$s/cls_nohard/best.pt" --out "$IND/s$s/nohard" --conf $FLOOR || exit 1
  fi
done
step "ALL DONE"
