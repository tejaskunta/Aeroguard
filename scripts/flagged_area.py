#!/usr/bin/env python3
"""Share of each test image covered by kept boxes, for arms B and C (revised rule).

Complements the tile baseline's 'frame flagged' figure (src/baseline/tile_baseline.py).
Inputs: paper_results/analysis/twostage_rule_a.json and the raw_preds_test.json files it names;
image sizes from the dataset. Output: paper_results/analysis/flagged_area.json
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2") / "test" / "images"
B_CONF = {0: 0.045, 1: 0.025, 2: 0.240, 3: 0.070, 4: 0.130}   # main-text Table III


def union_frac(boxes, w, h):
    m = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes:
        m[max(0, int(y1)):min(h, int(np.ceil(y2))), max(0, int(x1)):min(w, int(np.ceil(x2)))] = True
    return float(m.mean())


ra = json.loads((ROOT / "paper_results/analysis/twostage_rule_a.json").read_text(encoding="utf-8"))
out = {"script": "scripts/flagged_area.py", "seeds": []}
for s in ra["seeds"]:
    k, c0, ch = s["seed"], s["c0"], s["rule_a"]["chosen"]
    pi, tau = ch["pi"], ch["tau"]
    recs = json.loads((ROOT / s["records"]["test"]).read_text(encoding="utf-8"))
    fb, fc, nb, nc = [], [], 0, 0
    for r in recs:
        w, h = Image.open(DATA / r["name"]).size
        kb = [d["box"] for d in r["dets"] if d["conf"] >= B_CONF[k]]
        kc = [d["box"] for d in r["dets"] if d["conf"] >= c0 and
              ((pi is not None and d["conf"] >= pi) or d["cls_p"] >= tau)]
        nb += len(kb); nc += len(kc)
        fb.append(union_frac(kb, w, h)); fc.append(union_frac(kc, w, h))
    row = {"seed": k, "B_kept": nb, "C_kept": nc, "B_area_mean": float(np.mean(fb)),
           "C_area_mean": float(np.mean(fc))}
    out["seeds"].append(row); print(row)
for a in ("B", "C"):
    out[f"{a}_area_mean_over_seeds"] = float(np.mean([r[f"{a}_area_mean"] for r in out["seeds"]]))
(ROOT / "paper_results/analysis/flagged_area.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print({k: v for k, v in out.items() if k.endswith("seeds") and k != "seeds"})
