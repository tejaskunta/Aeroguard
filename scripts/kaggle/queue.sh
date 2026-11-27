#!/usr/bin/env bash
# Kaggle run queue: pushes each run in kaggle_upload/kernels/<run> when a GPU slot is free (max 2
# concurrent), polls status, and pulls the output of finished runs into kaggle_runs/<run>/.
# Usage: KAGGLE_API_TOKEN=... bash scripts/kaggle/queue.sh run1 run2 ...   (logs: logs/kaggle_queue.log)
# A run counts as pushed once kaggle_runs/<run>/.pushed exists; done once kaggle_runs/<run>/.done exists.
set -u
cd "$(dirname "$0")/../.."
K=.venv/Scripts/kaggle
ts() { date '+%m-%d %H:%M'; }
KUSER=${KAGGLE_USER:-gtkmit2006}; KDIR=kaggle_upload/kernels${KAGGLE_USER:+_$KAGGLE_USER}
slug() { echo "$KUSER/landmine-${1//_/-}"; }
status() { $K kernels status "$(slug "$1")" 2>&1 | grep -oE 'KernelWorkerStatus\.[A-Z_]+|"(complete|error|running|queued|cancel[a-z_]*)"' | head -1 | tr -d '"' | sed 's/KernelWorkerStatus\.//' | tr 'A-Z' 'a-z'; }
while :; do
  left=0
  for r in "$@"; do
    d=kaggle_runs/$r; mkdir -p "$d"
    [ -f "$d/.done" ] && continue
    left=$((left + 1))
    if [ ! -f "$d/.pushed" ]; then
      out=$($K kernels push -p $KDIR/$r 2>&1)
      if echo "$out" | grep -q "successfully pushed"; then touch "$d/.pushed"; echo "$(ts) pushed $r"; fi
      continue
    fi
    st=$(status "$r")
    case "$st" in
      complete)
        $K kernels output "$(slug "$r")" -p "$d" >/dev/null 2>&1 && touch "$d/.done" && echo "$(ts) DONE $r"
        if [ -f "$d/$r/weights/last.pt" ]; then  # make it visible to the local evaluation (weights_of / round2_eval)
          w=runs/detect/runs/detect/det_r2_${r}_kaggle; mkdir -p "$w/weights"
          cp "$d/$r/weights/"*.pt "$w/weights/"; cp "$d/$r/results.csv" "$d/$r/args.yaml" "$w/" 2>/dev/null
        else echo "$(ts) WARNING $r finished without weights"; fi;;
      error|cancel*)
        $K kernels output "$(slug "$r")" -p "$d" >/dev/null 2>&1; touch "$d/.done"; echo "$(ts) FAILED $r ($st)";;
    esac
  done
  [ $left -eq 0 ] && { echo "$(ts) ALL DONE"; break; }
  sleep 300
done
