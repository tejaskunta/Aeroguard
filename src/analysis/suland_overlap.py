#!/usr/bin/env python3
"""Does any SULAND_v2 frame we fetched already appear in our corpus (e.g. via a Roboflow re-upload)?

pHash alone is weak on uniform grass, so every SULAND frame is compared with every corpus image by
32x32 RGB MSE (the phase-2 second filter; <= 80 counted as a true duplicate), and the nearest corpus
image's source is recorded.  Output: paper_results/analysis/suland_overlap.{json,md}
"""
import glob
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
V2 = r"C:/Users/Delta/Downloads/Landmine_project/Datasets/landmine_combined_v2"
SU = r"C:/Users/Delta/Downloads/ext_data/suland/sub"


def small(f):
    return np.asarray(Image.open(f).convert("RGB").resize((32, 32)), dtype=np.float32)


def main():
    ours = sorted(glob.glob(V2 + "/*/images/*"))
    O = np.stack([small(f) for f in ours])
    su = sorted(glob.glob(SU + "/*/images/*.jpg"))
    rows = []
    for f in su:
        mse = ((O - small(f)) ** 2).mean(axis=(1, 2, 3))
        j = int(mse.argmin())
        rows.append({"suland": os.path.relpath(f, SU), "nearest": os.path.basename(ours[j]),
                     "mse": float(mse[j])})
    m = np.array([r["mse"] for r in rows])
    dup = [r for r in rows if r["mse"] <= 80]
    res = {"n_suland": len(rows), "n_dup_mse80": len(dup), "n_mse200": int((m <= 200).sum()),
           "median_mse": float(np.median(m)),
           "dup_by_corpus_source": Counter(r["nearest"].split("_")[0] for r in dup),
           "dup_by_suland_split": Counter(r["suland"].split(os.sep)[0] for r in dup), "rows": rows}
    out = ROOT / "paper_results" / "analysis"
    json.dump(res, open(out / "suland_overlap.json", "w"), indent=1)
    (out / "suland_overlap.md").write_text(
        f"# SULAND_v2 frames vs our corpus (32x32 RGB MSE)\n\nframes {res['n_suland']}; duplicates (MSE<=80) "
        f"{res['n_dup_mse80']}; MSE<=200 {res['n_mse200']}; median nearest MSE {res['median_mse']:.0f}\n\n"
        f"duplicates by corpus source: {dict(res['dup_by_corpus_source'])}; by SULAND split: "
        f"{dict(res['dup_by_suland_split'])}\n", encoding="utf-8")
    print({k: v for k, v in res.items() if k != "rows"})


if __name__ == "__main__":
    main()
