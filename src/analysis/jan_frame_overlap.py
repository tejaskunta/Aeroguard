#!/usr/bin/env python3
"""How much does each Jan validation/test frame overlap its nearest training frame of the same video?

The Jan_lwir source is AMLID's 0 % (pure RGB) level: frames sampled every 2 s from three videos
(morning, noon, afternoon). The frozen split assigned frames of the same video to different splits.
For every non-train Jan frame we take the train frame with the nearest index in the same video,
estimate a homography with ORB + RANSAC, and report the share of the eval frame covered by the
warped train frame, plus how many of its mine boxes fall inside that covered area.

    python src/analysis/jan_frame_overlap.py
Outputs paper_results/analysis/jan_frame_overlap.{json,md}.
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2 = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2")
OUT = ROOT / "paper_results" / "analysis"


def boxes(split, stem, w, h):
    p = V2 / split / "labels" / f"{stem}.txt"
    out = []
    for line in p.read_text().split("\n") if p.exists() else []:
        v = line.split()
        if len(v) >= 5:
            cx, cy = float(v[1]) * w, float(v[2]) * h
            out.append((cx, cy))
    return out


def overlap(img_e, img_t):
    orb = cv2.ORB_create(4000)
    ke, de = orb.detectAndCompute(cv2.cvtColor(img_e, cv2.COLOR_BGR2GRAY), None)
    kt, dt = orb.detectAndCompute(cv2.cvtColor(img_t, cv2.COLOR_BGR2GRAY), None)
    if de is None or dt is None:
        return 0.0, None, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(dt, de)
    if len(m) < 20:
        return 0.0, None, len(m)
    src = np.float32([kt[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)
    dst = np.float32([ke[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None or inl.sum() < 25:
        return 0.0, None, int(inl.sum()) if inl is not None else 0
    h, w = img_e.shape[:2]
    mask = cv2.warpPerspective(np.ones(img_t.shape[:2], np.uint8), H, (w, h))
    return float(mask.mean()), mask, int(inl.sum())


def main():
    rows = [r for r in csv.DictReader(open(ROOT / "paper_results/split_v2/split_manifest.csv"))
            if r["source"] == "Jan_lwir"]
    vid = defaultdict(dict)
    for r in rows:
        m = re.match(r"(.*)_(\d+)$", r["base_key"])
        vid[m.group(1)][int(m.group(2))] = r
    res = []
    for v, d in vid.items():
        train_idx = sorted(i for i, r in d.items() if r["split"] == "train")
        for i, r in sorted(d.items()):
            if r["split"] == "train":
                continue
            j = min(train_idx, key=lambda t: abs(t - i))
            rt = d[j]
            ie = cv2.imread(str(V2 / r["image"]))
            it = cv2.imread(str(V2 / rt["image"]))
            cov, mask, inl = overlap(ie, it)
            h, w = ie.shape[:2]
            bx = boxes(r["split"], Path(r["image"]).stem, w, h)
            seen = sum(1 for cx, cy in bx if mask is not None and mask[min(int(cy), h - 1), min(int(cx), w - 1)])
            res.append({"image": r["image"], "split": r["split"], "video": v, "frame": i, "nearest_train": j,
                        "gap": abs(i - j), "coverage": round(cov, 3), "inliers": inl,
                        "boxes": len(bx), "boxes_in_train_view": seen})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "jan_frame_overlap.json", "w"), indent=1)
    lines = ["# Jan validation/test frames vs nearest training frame of the same AMLID video", "",
             "| split | frames | coverage >= 0.5 | coverage >= 0.8 | boxes | boxes inside a train frame's view |",
             "|---|---|---|---|---|---|"]
    for s in ("valid", "test"):
        rs = [x for x in res if x["split"] == s]
        lines.append(f"| {s} | {len(rs)} | {sum(x['coverage'] >= 0.5 for x in rs)} | {sum(x['coverage'] >= 0.8 for x in rs)} | "
                     f"{sum(x['boxes'] for x in rs)} | {sum(x['boxes_in_train_view'] for x in rs)} |")
    lines += ["", "| image | gap (frames) | coverage | inliers | boxes in view |", "|---|---|---|---|---|"]
    lines += [f"| {Path(x['image']).name} | {x['gap']} | {x['coverage']} | {x['inliers']} | {x['boxes_in_train_view']}/{x['boxes']} |"
              for x in res if x["split"] == "test"]
    (OUT / "jan_frame_overlap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
