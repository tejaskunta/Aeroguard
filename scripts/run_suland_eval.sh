#!/usr/bin/env bash
# Hold-out-SULAND fold: the selection-free detectors (+ their MobileNet verifiers) never saw SULAND;
# dump their proposals on SULAND test_iid / test_ood (CPU only). -> paper_results/suland_eval/s{k}/
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=-1
R=runs/detect/runs/detect
for s in "$@"; do
  out=paper_results/suland_eval/s$s
  [ -f $out/raw_preds_test_ood.json ] && continue
  .venv/Scripts/python src/analysis/dump_raw_stage2.py --yolo $R/landmine_yolov8s_75ep_s${s}_v2/weights/last.pt \
     --cls paper_results/stage2_indep/s$s/cls/best.pt --out $out --conf 0.005 \
     --data C:/Users/Delta/Downloads/ext_data/suland/sub --splits test_iid,test_ood || exit 1
done
echo done
