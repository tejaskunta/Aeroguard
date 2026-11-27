#!/usr/bin/env python3
"""Pre-flight for the v3 scorer (blocks any scoring if it fails).
1. Hand-made example with every number worked out by hand.
2. Real data: reproduce the logged base s0 v2-test numbers (RUN_LOG 2026-10-15 official eval:
   conf 0.345 -> box recall 0.960; conf 0.02 -> recall 0.976, FP/img 1.75) and the matched-target
   check from round 2 (conf 0.345 -> FP/img 0.085), and assert val recall >= 0.95 at thr95(val).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol as P  # noqa: E402
from common import ROOT  # noqa: E402


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b)


def toy():
    # image 1: two mines; dets = exact hit (0.9), hit IoU 0.81 (0.4), background (0.6), duplicate of mine 1 (0.5)
    # image 2: no mines; one background det (0.3)
    i1 = {"name": "a", "gt": [[0, 0, 10, 10], [20, 20, 30, 30]],
          "dets": [{"box": [0, 0, 10, 10], "conf": 0.9}, {"box": [20, 20, 29, 29], "conf": 0.4},
                   {"box": [50, 50, 60, 60], "conf": 0.6}, {"box": [1, 1, 10, 10], "conf": 0.5}]}
    i2 = {"name": "b", "gt": [], "dets": [{"box": [5, 5, 9, 9], "conf": 0.3}]}
    R = [i1, i2]
    p = P.point(R, 0.001)
    assert (p["tp"], p["fp"], p["n_gt"]) == (2, 3, 2), p
    close(p["recall"], 1.0); close(p["fp_per_image"], 1.5)
    p = P.point(R, 0.45)                       # keeps 0.9 (TP), 0.6 (FP), 0.5 (duplicate -> FP)
    assert (p["tp"], p["fp"]) == (1, 2), p
    close(p["recall"], 0.5); close(p["fp_per_image"], 1.0)
    p = P.point(R, 0.95)
    assert (p["tp"], p["fp"]) == (0, 0); close(p["recall"], 0.0)
    assert P.largest_t(R, 1.0) == 0.4          # the 0.4 hit must survive
    assert P.largest_t(R, 0.5) == 0.9
    assert P.largest_t([i2], 0.5) is None      # no boxes -> recall undefined -> handled as not reached
    assert P.thr95(R) == 0.4
    close(P.nauc(R), 1.0)                      # every level 0.90..0.98 needs t = 0.4 -> FP/img (2+0)/2
    arm = [i1, {"name": "b", "gt": [], "dets": []}]
    d = P.paired(arm, R, 0.001, 0.001)
    close(d["d_fp"], -0.5); close(d["d_recall"], 0.0)
    a = P.across([1, 2, 3])
    close(a["mean"], 2.0); close(a["sd"], 1.0)
    close(a["ci"][1] - 2.0, 4.302652729911275 / 3 ** 0.5, 1e-6)
    print("toy example: OK")


def real():
    d = ROOT / "paper_results" / "yolo" / "s_seed0"
    test = json.loads((d / "raw_preds_test.json").read_text())
    val = json.loads((d / "raw_preds_val_last.json").read_text())
    a = P.point(test, 0.345)
    b = P.point(test, 0.02)
    print(f"base s0 v2 test: conf 0.345 recall {a['recall']:.3f} FP/img {a['fp_per_image']:.3f}; "
          f"conf 0.02 recall {b['recall']:.3f} FP/img {b['fp_per_image']:.3f}")
    close(round(a["recall"], 3), 0.960); close(round(a["fp_per_image"], 3), 0.085)
    close(round(b["recall"], 3), 0.976); close(round(b["fp_per_image"], 2), 1.75)
    t = P.thr95(val)
    v = P.point(val, t)
    print(f"base s0 thr95(val) = {t} (val recall {v['recall']:.4f}); one grid step up: "
          f"{P.point(val, round(t + P.GRID, 3))['recall']:.4f}")
    assert v["recall"] >= 0.95 and P.point(val, round(t + P.GRID, 3))["recall"] < 0.95
    print("real-data reproduction: OK")


if __name__ == "__main__":
    toy()
    real()
