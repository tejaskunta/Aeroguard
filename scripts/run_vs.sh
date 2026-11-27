#!/usr/bin/env bash
# Ladder step 2 (RUN_LOG v3 amendment 3): train the S-matched crop verifiers V_S, 3 seeds x 2 pre-declared
# variants (ratio 1 = V1, ratio 3 = V2), same recipe as the paper's indep verifiers
# (phase5_train_stage2.py --epochs 30 --select last --seed k).
# GPU guard as the training queues (no UnrealEditor, >= 6 GB free for 5 consecutive minutes), re-checked before
# every run; if the GPU stays busy for 180 min the run falls back to --device cpu (logged).
# Idempotent via paper_results/stage2_v3S/s{k}/cls_r{1,3}/summary.json. Logs: logs/vs.log
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
step() { echo "=== $(date '+%m-%d %H:%M:%S') $*"; }
gpu_free_now() {
  tasklist 2>/dev/null | grep -qi "UnrealEditor" && return 1
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  [ "${free:-0}" -ge 6000 ]
}
pick_device() {  # 5 free minutes in a row -> cuda; 180 min without -> cpu
  local ok=0 waited=0
  while [ $ok -lt 5 ]; do
    if gpu_free_now; then ok=$((ok + 1)); else ok=0; fi
    [ $waited -ge 180 ] && { echo cpu; return; }
    sleep 60; waited=$((waited + 1))
  done
  echo cuda
}
for k in 0 1 2; do
  for r in 1 3; do
    out=paper_results/stage2_v3S/s$k/cls_r$r
    [ -f "$out/summary.json" ] && continue
    [ -f paper_results/stage2_v3S/s$k/crops/manifest.csv ] || { step "MISSING crops s$k"; exit 1; }
    dev=$(pick_device)
    step "train V_S s$k ratio $r on $dev"
    $PY src/training/phase5_train_stage2.py --crops paper_results/stage2_v3S/s$k/crops --out "$out" \
        --ratio $r --seed $k --epochs 30 --select last --device $dev || { step "FAILED s$k r$r"; continue; }
  done
done
step "ALL DONE"
