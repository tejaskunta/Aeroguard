"""The single v3 scorer (FINAL_PLAN_2DAY §2). Single-stage YOLO records:
    {"name": str, "gt": [[x1,y1,x2,y2], ...], "dets": [{"box": [...], "conf": float}, ...]}
Box matching is two_stage_eval.match_image (COCO-style greedy by confidence, IoU >= 0.5), unchanged
from the paper. Greedy-by-confidence matching makes TP non-increasing in the threshold (dropping
lower-confidence detections never changes the matches of higher ones), so recall is monotone and the
threshold search can bisect.

Rules (written before any v3 scoring):
  thr95(val)   largest conf on a 0.001 grid with val box recall >= 0.95; None = "not reached" (no fallback)
  point(recs,t) FP/img and recall at t (recall None on sets without boxes, e.g. grass)
  nauc(recs)   threshold-free: mean FP/img over recall levels 0.90, 0.905, ..., 0.98 (17 levels), each at the
               largest threshold reaching that level on the same set; None if 0.98 is never reached
  paired(a,b)  per-image paired bootstrap of arm - base (FP/img and recall), B = 2000, percentile 95% CI
  across(ds)   across-seed mean +- t-CI (df = n - 1)
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (sets sys.path)
import two_stage_eval as ts  # noqa: E402

TARGET = 0.95
GRID = 0.001
B = 2000
T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912, 7: 2.364624,
        8: 2.306004, 9: 2.262157}  # two-sided 95% Student t quantiles by df (scipy.stats.t.ppf(0.975, df))
LEVELS = [round(0.90 + 0.005 * i, 3) for i in range(17)]


def counts(recs, t):
    """(N, 3) per image: tp, fp, n_gt."""
    out = np.zeros((len(recs), 3), dtype=np.int64)
    for k, r in enumerate(recs):
        kept = [d for d in r["dets"] if d["conf"] >= t]
        tp, fp, _ = ts.match_image(r["gt"], kept, 0.5)
        out[k] = (tp, fp, len(r["gt"]))
    return out


def _recall(c):
    return c[:, 0].sum() / c[:, 2].sum() if c[:, 2].sum() else None


def point(recs, t):
    c = counts(recs, t)
    return {"conf": t, "fp_per_image": float(c[:, 1].mean()), "recall": _recall(c),
            "tp": int(c[:, 0].sum()), "fp": int(c[:, 1].sum()), "n_gt": int(c[:, 2].sum()), "n_img": len(recs)}


def largest_t(recs, level):
    """Largest grid threshold with recall >= level, or None. Bisection on the 0.001 grid."""
    lo, hi = 1, int(round(1 / GRID))          # grid indices: t = i * GRID
    r0 = _recall(counts(recs, lo * GRID))
    if r0 is None or r0 < level:              # no boxes in the set, or level never reached
        return None
    while lo < hi:                            # invariant: recall(lo) >= level
        mid = (lo + hi + 1) // 2
        if _recall(counts(recs, mid * GRID)) >= level:
            lo = mid
        else:
            hi = mid - 1
    return round(lo * GRID, 3)


def thr95(val):
    return largest_t(val, TARGET)


def nauc(recs):
    fps = []
    for lv in LEVELS:
        t = largest_t(recs, lv)
        if t is None:
            return None
        fps.append(point(recs, t)["fp_per_image"])
    return float(np.mean(fps))


def paired(arm, base, t_arm, t_base, seed=0):
    """Arm - base on the shared images (same names), each at its own val-chosen threshold."""
    A = {r["name"]: r for r in arm}
    Bs = {r["name"]: r for r in base}
    names = sorted(set(A) & set(Bs))
    assert len(names) == len(A) == len(Bs), "arm and base must be scored on the same images"
    ca, cb = counts([A[n] for n in names], t_arm), counts([Bs[n] for n in names], t_base)
    dfp = (ca[:, 1] - cb[:, 1]).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), (B, len(names)))
    bs_fp = dfp[idx].mean(1)
    out = {"n_img": len(names), "d_fp": float(dfp.mean()),
           "d_fp_ci": [float(np.percentile(bs_fp, 2.5)), float(np.percentile(bs_fp, 97.5))]}
    if cb[:, 2].sum():
        g = cb[idx, 2].sum(1)                 # same images for arm and base -> same n_gt
        ok = g > 0                            # resamples with no mine at all have undefined recall
        dr = (ca[idx, 0].sum(1)[ok] - cb[idx, 0].sum(1)[ok]) / g[ok]
        out["d_recall"] = float(_recall(ca) - _recall(cb))
        out["d_recall_ci"] = [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))]
        out["boot_no_gt_frac"] = float(1 - ok.mean())
    return out


def across(ds):
    """Mean and two-sided 95% t-interval over seeds."""
    x = np.asarray(ds, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return {"n": n, "mean": m, "ci": [None, None]}
    h = float(T975[n - 1] * x.std(ddof=1) / math.sqrt(n))
    return {"n": n, "mean": m, "sd": float(x.std(ddof=1)), "ci": [m - h, m + h]}
