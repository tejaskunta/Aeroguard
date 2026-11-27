#!/usr/bin/env python3
"""A4 triage + calibration (FINAL_PLAN_2DAY §4, Day 1: BASE on val + dev only; no sealed data).
PLAN_v3.md, which would define A4, is not on disk; the definition used here:
  image triage  images ranked by their highest detection confidence; for review budgets of 5/10/20/30% of
                images, the share of mine-containing images that fall inside the budget (mine sets), and
                the share of images raising any alarm at the operating point (mine-free ground)
  calibration   detections at conf >= 0.001 binned into 10 equal-width confidence bins; per bin the share
                that are true positives (IoU >= 0.5, greedy); expected calibration error = weighted |conf - hit rate|
Seeds: BASE s0-4 (PC). Sets: v2 val, grass dev, SULAND-IID dev, SULAND-OOD dev.
Outputs paper_results/v3/triage.{json,md}.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import dump as D  # noqa: E402
import protocol as P  # noqa: E402
import two_stage_eval as ts  # noqa: E402

SETS = ("v2_valid", "grass_dev", "suland_iid_dev", "suland_ood_dev")
BUDGETS = (0.05, 0.10, 0.20, 0.30)


def det_hits(recs):
    """(conf, is_tp) for every detection, greedy matching at IoU 0.5 over all detections of each image."""
    out = []
    for r in recs:
        order = sorted(r["dets"], key=lambda d: -d["conf"])
        taken = set()
        for d in order:
            best, bi = -1, 0.5
            for j, g in enumerate(r["gt"]):
                if j not in taken:
                    v = ts.iou_xyxy(d["box"], g)
                    if v >= bi:
                        best, bi = j, v
            if best >= 0:
                taken.add(best)
            out.append((d["conf"], best >= 0))
    return np.array(out, dtype=float) if out else np.zeros((0, 2))


def ece(h, bins=10):
    if not len(h):
        return None, []
    e, rows = 0.0, []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (h[:, 0] >= lo) & ((h[:, 0] < hi) if b < bins - 1 else (h[:, 0] <= hi))
        if m.sum():
            c, a = h[m, 0].mean(), h[m, 1].mean()
            e += m.mean() * abs(c - a)
            rows.append({"bin": [lo, hi], "n": int(m.sum()), "mean_conf": float(c), "hit_rate": float(a)})
    return float(e), rows


def triage(recs, t):
    score = np.array([max((d["conf"] for d in r["dets"]), default=0.0) for r in recs])
    pos = np.array([len(r["gt"]) > 0 for r in recs])
    order = np.argsort(-score)
    out = {"n_img": len(recs), "n_mine_img": int(pos.sum()),
           "alarm_share_at_op": float(np.mean([any(d["conf"] >= t for d in r["dets"]) for r in recs]))}
    if pos.sum():
        out["caught_at_budget"] = {str(b): float(pos[order[:max(1, int(round(b * len(recs))))]].sum() / pos.sum())
                                   for b in BUDGETS}
    return out


def main():
    res = {}
    for k in range(5):
        m = f"base_s{k}"
        ck = D.choose_ckpt(m)
        t = P.thr95(D.get(m, ck, "v2_valid"))
        res[m] = {"thr95": t}
        for s in SETS:
            recs = D.get(m, ck, s)
            e, rows = ece(det_hits(recs))
            res[m][s] = {"triage": triage(recs, t), "ece": e, "calibration": rows}
    (C.V3 / "triage.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# A4 triage and calibration (BASE s0-4; val + dev only)", "",
         "| seed | set | images (with mines) | alarm share at op. point | mine images caught at 10% / 20% / 30% review | ECE |",
         "|---|---|---|---|---|---|"]
    for m, r in res.items():
        for s in SETS:
            x = r[s]["triage"]
            c = x.get("caught_at_budget")
            cs = " / ".join(f"{c[str(b)]:.2f}" for b in (0.1, 0.2, 0.3)) if c else "-"
            L.append(f"| {m} | {s} | {x['n_img']} ({x['n_mine_img']}) | {x['alarm_share_at_op']:.2f} | {cs} | "
                     f"{r[s]['ece'] if r[s]['ece'] is None else round(r[s]['ece'], 3)} |")
    (C.V3 / "triage.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
