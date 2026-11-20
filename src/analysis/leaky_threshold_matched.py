#!/usr/bin/env python3
"""Reproduce paper_results/leaky_v1/threshold_matched.json (descriptive only).

Leaky-split YOLOv8s vs clean seed-0 YOLOv8s on the 49-image contamination-free
subset of the clean test set (paper_results/leaky_v1/clean_subset/images).
Thresholds are picked ON THIS SUBSET (not a deployable protocol):
  * matched recall r: the largest confidence (0.001 grid) whose box recall >= r;
  * matched FP/img f: the smallest confidence whose FP/img <= f.
Inputs: leaky_v1/{leaky,clean_v2}_preds_on_v2_test.json (per-image records, conf floor 0.001).
Writes threshold_matched.json, or with --check compares against the committed file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
import two_stage_eval as ts  # noqa: E402

L1 = ROOT / "paper_results" / "leaky_v1"
GRID = np.round(np.arange(0.001, 1.0, 0.001), 3)


def matched(records):
    rows = [(float(t), ts.evaluate(records, float(t))) for t in GRID]
    rec, fpi = {}, {}
    for r in (0.9, 0.95, 0.97):
        ok = [(t, m) for t, m in rows if m["recall"] >= r]
        rec[str(r)] = ({"threshold": ok[-1][0], **ok[-1][1]} if ok else None)
    for f in (0.25, 0.5, 1.0, 2.0):
        ok = [(t, m) for t, m in rows if m["fp_per_image"] <= f]
        fpi[str(f)] = ({"threshold": ok[0][0], **ok[0][1]} if ok else None)
    return rec, fpi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    keep = {p.name for p in (L1 / "clean_subset" / "images").iterdir()}
    models = {"leaky": "leaky_preds_on_v2_test.json", "clean": "clean_v2_preds_on_v2_test.json"}
    res = {m: matched([r for r in json.loads((L1 / f).read_text(encoding="utf-8")) if r["name"] in keep])
           for m, f in models.items()}
    out = {"n_images": len(keep),
           "note": "Descriptive threshold-matched sensitivity analysis on the contamination-free subset; "
                   "thresholds are selected on this subset and are not the frozen primary test protocol.",
           "matched_recall": {k: {m: res[m][0][k] for m in models} for k in ("0.9", "0.95", "0.97")},
           "matched_fp_per_image": {k: {m: res[m][1][k] for m in models} for k in ("0.25", "0.5", "1.0", "2.0")}}
    if a.check:
        old = json.loads((L1 / "threshold_matched.json").read_text(encoding="utf-8"))
        bad = 0
        for sec in ("matched_recall", "matched_fp_per_image"):
            for k, v in old[sec].items():
                for m in models:
                    for key in ("threshold", "tp", "fp", "fn"):
                        o, n = v[m][key], out[sec][k][m][key]
                        if (abs(o - n) > 1e-9):
                            bad += 1
                            print(f"MISMATCH {sec} {k} {m} {key}: committed {o} vs recomputed {n}")
        print("all values reproduced" if not bad else f"{bad} mismatches")
        return
    (L1 / "threshold_matched.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", L1 / "threshold_matched.json")


if __name__ == "__main__":
    main()
