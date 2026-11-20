#!/usr/bin/env bash
# GPU queue 2: faithful base-paper batch size, and the tile-level baseline.
#  D. base-paper recipe (stage A + 50-layer fine-tune) at the paper's batch size 64,
#     seeds 0-2                         -> paper_results/baseline_mnv3/AB_224_b64_seed{s}/
#  E. tile-level MobileNetV3 baseline, seeds 0-2 (fixed 30 epochs, final weights)
#                                       -> paper_results/tile_baseline/seed{s}/, results.{json,md}
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
DATA="C:/Users/Delta/Downloads/Landmine_project/Datasets/landmine_combined_v2"
step() { echo "=== $(date '+%H:%M:%S') $*"; }

for s in 0 1 2; do
  out=paper_results/baseline_mnv3/AB_224_b64_seed$s
  [ -f "$out/metrics.json" ] && continue
  step "D base recipe batch 64 seed $s"
  $PY src/baseline/phase4_mnv3_baseline.py --data "$DATA" --stage AB --imgsz 224 --batch 64 \
      --seed $s --out "$out" || exit 1
done

[ -f paper_results/tile_baseline/tiles/manifest.csv ] || $PY src/baseline/tile_baseline.py build || exit 1
for s in 0 1 2; do
  [ -f "paper_results/tile_baseline/seed$s/best.pt" ] && continue
  step "E tile baseline train seed $s"
  $PY src/training/phase5_train_stage2.py --crops paper_results/tile_baseline/tiles \
      --out "paper_results/tile_baseline/seed$s" --ratio 1 --seed $s --epochs 30 --select last || exit 1
done
step "E tile baseline eval"
$PY src/baseline/tile_baseline.py eval --seeds 0,1,2 || exit 1
step "ALL DONE"
