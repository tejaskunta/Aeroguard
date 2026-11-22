#!/usr/bin/env python3
"""Review fix M3: is the cross-source fold-A failure a scale failure?

The fold-A detector (trained on ds0 + ds1 only, whose mines span a median 65 px) finds 6 % of
the mines in the held-out Jan and May images (median 16.5 px). If the failure is mainly scale,
zooming in should recover recall. Each held-out image is cut into an n x n grid of tiles
(15 % overlap), every tile is run at the 640 input (about n x zoom), boxes are mapped back and
merged with the full-frame pass by NMS (IoU 0.5). Detector only (stage 1); thresholds: a low
0.05 and fold A's validation-selected single-stage threshold (gpu_improvements.json).
CPU. Outputs: paper_results/analysis/xsrc_scale.{json,md}; records cached under
paper_results/xsrc/A/scale/ (gitignored with the crops).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
import two_stage_eval as ts  # noqa: E402

GD = ROOT / "paper_results" / "gpu_datasets" / "xsrc_A"
CACHE = ROOT / "paper_results" / "xsrc" / "A" / "scale"
OUT = ROOT / "paper_results" / "analysis"
DET = ROOT / "runs/detect/runs/detect/det_xsrc_A/weights/last.pt"
FLOOR = 0.01
GRIDS = (1, 2, 3, 4)


def tile_pred(yolo, img, n):
    import torch
    from torchvision.ops import nms
    h, w = img.shape[:2]
    boxes, confs = [], []
    r = yolo.predict(img, conf=FLOOR, imgsz=640, verbose=False, device="cpu")[0]
    if len(r.boxes):
        boxes.append(r.boxes.xyxy.numpy()); confs.append(r.boxes.conf.numpy())
    if n > 1:
        tw, th = int(np.ceil(w / n * 1.15)), int(np.ceil(h / n * 1.15))
        for x0 in np.linspace(0, w - tw, n).astype(int):
            for y0 in np.linspace(0, h - th, n).astype(int):
                r = yolo.predict(img[y0:y0 + th, x0:x0 + tw], conf=FLOOR, imgsz=640, verbose=False, device="cpu")[0]
                if len(r.boxes):
                    boxes.append(r.boxes.xyxy.numpy() + np.array([x0, y0, x0, y0], np.float32))
                    confs.append(r.boxes.conf.numpy())
    if not boxes:
        return [], []
    b, c = np.concatenate(boxes), np.concatenate(confs)
    k = nms(torch.from_numpy(b).float(), torch.from_numpy(c).float(), 0.5).numpy()
    return b[k].tolist(), c[k].tolist()


def records(n):
    f = CACHE / f"grid{n}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    import cv2
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(8)
    yolo = YOLO(str(DET))
    recs = []
    for p in sorted((GD / "test" / "images").iterdir()):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = ts._read_gt(str(GD / "test" / "labels" / (p.stem + ".txt")), w, h)
        b, c = tile_pred(yolo, img, n)
        recs.append({"name": p.name, "gt": gt, "w": w, "h": h,
                     "dets": [{"box": bx, "conf": cf, "cls_p": 1.0} for bx, cf in zip(b, c)]})
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(recs), encoding="utf-8")
    print("grid", n, "done", flush=True)
    return recs


def main():
    b_conf = json.loads((OUT / "gpu_improvements.json").read_text(encoding="utf-8"))["cross_source"][0]["b_conf"]
    rows = []
    for n in GRIDS:
        recs = records(n)
        sizes = [np.sqrt((g[2] - g[0]) * (g[3] - g[1])) * 640 / max(r["w"], r["h"]) for r in recs for g in r["gt"]]
        row = {"grid": n, "median_mine_px_at_input": float(np.median(sizes)) * n}
        for conf in (0.05, b_conf):
            m = ts.evaluate(recs, conf)
            row[f"conf_{conf:g}"] = {"recall": m["recall"], "precision": m["precision"], "fp_per_image": m["fp_per_image"]}
            for src in ("Jan", "May"):
                sub = [r for r in recs if r["name"].startswith(src)]
                ms = ts.evaluate(sub, conf)
                row[f"conf_{conf:g}"][f"recall_{src}"] = ms["recall"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    res = {"script": "src/analysis/xsrc_scale.py", "detector": str(DET.relative_to(ROOT)), "b_conf": b_conf, "rows": rows}
    (OUT / "xsrc_scale.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Fold A (train ds0+ds1, test Jan+May): zooming in with n x n tiles", "",
         f"| grid | approx. median mine px at input | recall @0.05 (Jan / May) | FP/img @0.05 | recall @{b_conf:g} | FP/img @{b_conf:g} |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        a, b = r["conf_0.05"], r[f"conf_{b_conf:g}"]
        L.append(f"| {r['grid']}x{r['grid']} | {r['median_mine_px_at_input']:.0f} | {a['recall']:.3f} ({a['recall_Jan']:.3f} / "
                 f"{a['recall_May']:.3f}) | {a['fp_per_image']:.3f} | {b['recall']:.3f} | {b['fp_per_image']:.3f} |")
    (OUT / "xsrc_scale.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
