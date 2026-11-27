#!/usr/bin/env bash
# DINOv2 verifier for the selection-free pipelines (CPU only): features -> MLP head -> dump -> ECDF rescore,
# plus the same ECDF rescore of the MobileNet verifier for parity. Idempotent; logs to logs/dino.log.
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=-1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=.venv/Scripts/python
R=runs/detect/runs/detect
crops_of() { case $1 in 0) echo paper_results/stage2/crops;; *) echo paper_results/stage2_indep/s$1/crops;; esac; }
for s in "$@"; do
  D=paper_results/stage2_dino/s$s
  [ -f $D/cls_mlp/best.pt ] || $PY src/training/train_dino_head.py --crops "$(crops_of $s)" --out $D/cls_mlp --head mlp --threads 10 || exit 1
  [ -f $D/mlp/raw_preds_test.json ] || $PY src/analysis/dump_raw_stage2.py --yolo $R/landmine_yolov8s_75ep_s${s}_v2/weights/last.pt \
      --cls $D/cls_mlp/best.pt --out $D/mlp --conf 0.005 || exit 1
  $PY src/analysis/rescore_ecdf.py --cls $D/cls_mlp/best.pt --crops "$(crops_of $s)" --src $D/mlp --dst $D/mlp_ecdf || exit 1
  $PY src/analysis/rescore_ecdf.py --cls paper_results/stage2_indep/s$s/cls/best.pt --crops "$(crops_of $s)" \
      --src paper_results/stage2_indep/s$s --dst $D/mnv3_ecdf || exit 1
  echo "=== seed $s done"
done
