#!/usr/bin/env python3
"""Where does the verifier cost recall?  Recall of the single-stage arm B and the two-stage
arm C (revised rule, main-text Table III) binned by ground-truth mine size in pixels.

Size = sqrt(box area) in original-image pixels. The test images are 640 px on the long side
for almost every source, so this is also the size at the 640x640 detector input.
Matching mirrors two_stage_eval.match_image (greedy by confidence, IoU >= 0.5) but keeps
per-GT hit flags. Paired image bootstrap of C-B recall per bin (pooled over seeds).

Inputs : paper_results/analysis/twostage_rule_a.json (+ the raw_preds_test.json it names)
Outputs: paper_results/analysis/recall_by_size.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
import two_stage_eval as ts  # noqa: E402

OUT = ROOT / "paper_results" / "analysis"
BINS = [0, 16, 32, 64, 1e9]
LABELS = ["<16", "16-32", "32-64", ">=64"]
N_BOOT, BOOT_SEED = 2000, 0


def gt_hits(gt, dets, iou_thr=0.5):
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["conf"])
    hit = [False] * len(gt)
    for i in order:
        best, best_iou = -1, iou_thr
        for j, g in enumerate(gt):
            if hit[j]:
                continue
            v = ts.iou_xyxy(dets[i]["box"], g)
            if v >= best_iou:
                best, best_iou = j, v
        if best >= 0:
            hit[best] = True
    return hit


def kept(dets, cfg):
    return [d for d in dets if ts.keep(d, cfg["yolo_conf"], cfg.get("cls_thr"), cfg.get("protect_conf", 1.01))]


def main():
    ra = json.loads((OUT / "twostage_rule_a.json").read_text(encoding="utf-8"))
    # per image (pooled over seeds): per bin [hits_B, hits_C, n]
    rows, per_seed = [], []
    for s in ra["seeds"]:
        arms = s["rule_a"]["test_arms"]
        recs = json.loads((ROOT / s["records"]["test"]).read_text(encoding="utf-8"))
        acc = np.zeros((len(LABELS), 3))
        for r in recs:
            hb = gt_hits(r["gt"], kept(r["dets"], arms["B"]["cfg"]))
            hc = gt_hits(r["gt"], kept(r["dets"], arms["C"]["cfg"]))
            img = np.zeros((len(LABELS), 3))
            for g, b, c in zip(r["gt"], hb, hc):
                k = int(np.searchsorted(BINS, np.sqrt((g[2] - g[0]) * (g[3] - g[1])), side="right") - 1)
                img[k] += [b, c, 1]
            acc += img
            rows.append(img)
        per_seed.append({"seed": s["seed"], **{lab: {"n": int(acc[k, 2]),
                         "recall_B": acc[k, 0] / acc[k, 2] if acc[k, 2] else None,
                         "recall_C": acc[k, 1] / acc[k, 2] if acc[k, 2] else None}
                         for k, lab in enumerate(LABELS)}})
    rows = np.stack(rows)                                   # (images*seeds, bins, 3)
    tot = rows.sum(0)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(rows), size=(N_BOOT, len(rows)))
    pooled = {}
    for k, lab in enumerate(LABELS):
        bs = rows[idx, k].sum(1)                            # (N_BOOT, 3)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = (bs[:, 1] - bs[:, 0]) / bs[:, 2]
        d = d[np.isfinite(d)]
        pooled[lab] = {"n_box_seed_pairs": int(tot[k, 2]), "recall_B": tot[k, 0] / tot[k, 2],
                       "recall_C": tot[k, 1] / tot[k, 2], "dR": (tot[k, 1] - tot[k, 0]) / tot[k, 2],
                       "dR_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                       "missed_extra_by_C": int(tot[k, 0] - tot[k, 1])}
    extra_small = pooled["<16"]["missed_extra_by_C"]
    net = sum(v["missed_extra_by_C"] for v in pooled.values())
    res = {"script": "src/analysis/recall_by_size.py", "bins_px": LABELS, "pooled": pooled,
           "per_seed": per_seed, "extra_misses_lt16": extra_small, "net_extra_misses_all": net}
    (OUT / "recall_by_size.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Recall by mine size (revised rule, 5 seeds pooled)", "",
         "| size (px) | boxes x seeds | recall B | recall C | C-B [95% CI] | extra misses by C |", "|---|---|---|---|---|---|"]
    for lab, v in pooled.items():
        L.append(f"| {lab} | {v['n_box_seed_pairs']} | {v['recall_B']:.3f} | {v['recall_C']:.3f} | "
                 f"{v['dR']:+.3f} [{v['dR_ci95'][0]:+.3f}, {v['dR_ci95'][1]:+.3f}] | {v['missed_extra_by_C']} |")
    L += ["", f"C misses {extra_small} more mines < 16 px than B; its net extra misses over all sizes: {net}."]
    (OUT / "recall_by_size.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
