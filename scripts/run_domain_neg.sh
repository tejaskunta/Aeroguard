#!/usr/bin/env bash
# Verifier re-training with mine-free negatives from public drone imagery (see
# src/analysis/domain_negatives.py). Small model; runs next to queue 3 on the GPU.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
step() { echo "=== $(date '+%H:%M:%S') $*"; }
$PY src/analysis/domain_negatives.py build --seeds 0,1,2,3,4 || exit 1
for s in 0 1 2 3 4; do
  [ -f paper_results/domain_neg/s$s/cls/best.pt ] && continue
  step "train verifier + domain negatives seed $s"
  $PY src/training/phase5_train_stage2.py --crops paper_results/domain_neg/s$s/crops \
      --out paper_results/domain_neg/s$s/cls --ratio 1 --seed $s --epochs 30 --select last || exit 1
done
step "eval"
$PY src/analysis/domain_negatives.py eval --seeds 0,1,2,3,4 || exit 1
step "ALL DONE"
