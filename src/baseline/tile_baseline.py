#!/usr/bin/env python3
"""Tile-level base-paper baseline: the base paper's MobileNetV3 classifier applied to
image tiles instead of whole images, so it localises coarsely without a detector.

Tiling: a 3x3 grid of overlapping square tiles of side min(H, W)/2 (320 px on the
640-px images), stride chosen so the grid spans the image; each tile resized to 224.
Labels (training): positive if the tile contains a GT box centre and >= 50% of that
box's area; negative if no GT box has >= 10% of its area inside the tile; other
tiles are ambiguous and not used for training. Mine-free images give 9 negatives
each, so the classifier has ~20k negative tiles instead of 20 negative images.

Training: src/training/phase5_train_stage2.py on the tile folder (same head,
normalisation and sampler as the verifier; fixed 30 epochs, final weights).

Evaluation (val chooses the threshold, test is scored once per seed):
  * box coverage: a GT box is found if a tile containing its centre scores >= thr;
  * tile false positives: tiles scoring >= thr that contain no part (< 10%) of any box;
  * thr = recall-first: largest threshold with val box coverage >= 0.97;
  * image level: image positive if its max tile score >= thr (accuracy, balanced
    accuracy, kappa on the 189 test images, 5 of them mine-free).

Usage:
  python src/baseline/tile_baseline.py build --out paper_results/tile_baseline/tiles
  python src/training/phase5_train_stage2.py --crops paper_results/tile_baseline/tiles \
      --out paper_results/tile_baseline/seed0 --seed 0 --epochs 30 --select last
  python src/baseline/tile_baseline.py eval --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
DATA = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2")
TB = ROOT / "paper_results" / "tile_baseline"
SIZE = 224


def tiles_for(w, h):
    side = min(w, h) // 2
    xs = [0, (w - side) // 2, w - side]
    ys = [0, (h - side) // 2, h - side]
    return [(x, y, x + side, y + side) for y in ys for x in xs]


def read_boxes(lbl, w, h):
    out = []
    if lbl.exists():
        for line in lbl.read_text(encoding="utf-8", errors="replace").splitlines():
            p = line.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def frac_inside(b, t):
    ix = max(0.0, min(b[2], t[2]) - max(b[0], t[0]))
    iy = max(0.0, min(b[3], t[3]) - max(b[1], t[1]))
    area = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / area


def centre_in(b, t):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return t[0] <= cx < t[2] and t[1] <= cy < t[3]


def tile_label(boxes, t):
    if any(centre_in(b, t) and frac_inside(b, t) >= 0.5 for b in boxes):
        return 1
    if all(frac_inside(b, t) < 0.1 for b in boxes):
        return 0
    return -1


def build(out: Path):
    rows = []
    for split in ("train", "valid"):
        for lab in ("pos", "neg"):
            (out / split / lab).mkdir(parents=True, exist_ok=True)
        stats = {"pos": 0, "neg": 0, "ambiguous": 0}
        for img_p in sorted((DATA / split / "images").iterdir()):
            im = Image.open(img_p).convert("RGB")
            w, h = im.size
            boxes = read_boxes(DATA / split / "labels" / (img_p.stem + ".txt"), w, h)
            for k, t in enumerate(tiles_for(w, h)):
                lab = tile_label(boxes, t)
                if lab < 0:
                    stats["ambiguous"] += 1
                    continue
                name = f"{img_p.stem}__t{k}.jpg"
                dst = out / split / ("pos" if lab else "neg") / name
                im.crop(t).resize((SIZE, SIZE), Image.BILINEAR).save(dst, quality=95)
                stats["pos" if lab else "neg"] += 1
                rows.append([str(dst), lab, split, "tile_pos" if lab else
                             ("tile_empty_image" if not boxes else "tile_bg"), img_p.name, k])
        print(split, stats, flush=True)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split", "kind", "source_image", "box"])
        w.writerows(rows)


def score_split(model, split, device):
    import torch
    import mnv3_shared
    recs = []
    for img_p in sorted((DATA / split / "images").iterdir()):
        im = Image.open(img_p).convert("RGB")
        w, h = im.size
        boxes = read_boxes(DATA / split / "labels" / (img_p.stem + ".txt"), w, h)
        ts = tiles_for(w, h)
        x = np.stack([np.asarray(im.crop(t).resize((SIZE, SIZE), Image.BILINEAR)) for t in ts])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
        x = mnv3_shared.preprocess_uint8(x).to(device)
        with torch.no_grad():
            s = torch.sigmoid(model(x)).view(-1).cpu().numpy()
        recs.append({"name": img_p.name, "boxes": boxes, "tiles": ts, "scores": s.tolist(),
                     "area_frac": [((b[2] - b[0]) * (b[3] - b[1])) / (w * h) for b in boxes],
                     "tile_area_frac": (ts[0][2] - ts[0][0]) ** 2 / (w * h)})
    return recs


def flagged_area(hot, tiles):
    """Share of the image covered by the union of the hot tiles (tiles overlap by half)."""
    if not hot:
        return 0.0
    w, h = max(t[2] for t in tiles), max(t[3] for t in tiles)
    m = np.zeros((h // 4 + 1, w // 4 + 1), bool)
    for t in hot:
        m[t[1] // 4:t[3] // 4, t[0] // 4:t[2] // 4] = True
    return float(m[:h // 4, :w // 4].mean())


def metrics(recs, thr):
    found = n_box = fp_tiles = hot_tiles = 0
    area = []
    itp = ifp = ifn = itn = 0
    for r in recs:
        hot = [t for t, s in zip(r["tiles"], r["scores"]) if s >= thr]
        hot_tiles += len(hot)
        area.append(flagged_area(hot, r["tiles"]))
        for b in r["boxes"]:
            n_box += 1
            found += any(centre_in(b, t) for t in hot)
        fp_tiles += sum(1 for t in hot if all(frac_inside(b, t) < 0.1 for b in r["boxes"]))
        pos, pred = bool(r["boxes"]), max(r["scores"]) >= thr
        itp += pos and pred; ifn += pos and not pred; ifp += (not pos) and pred; itn += (not pos) and not pred
    n = len(recs)
    acc = (itp + itn) / n
    tpr = itp / (itp + ifn) if itp + ifn else 0.0
    tnr = itn / (itn + ifp) if itn + ifp else 0.0
    pe = ((itp + ifp) * (itp + ifn) + (itn + ifn) * (itn + ifp)) / (n * n)
    return {"box_coverage": found / max(1, n_box), "fp_tiles_per_image": fp_tiles / n,
            "hot_tiles_per_image": hot_tiles / n, "flagged_area_frac_mean": float(np.mean(area)),
            "img_tp": itp, "img_fp": ifp, "img_fn": ifn, "img_tn": itn,
            "img_accuracy": acc, "img_balanced_accuracy": (tpr + tnr) / 2,
            "img_kappa": (acc - pe) / (1 - pe) if pe < 1 else 0.0}


def recall_first(recs, target=0.97):
    best = 0.0
    for thr in np.round(np.arange(0.0, 1.0001, 0.005), 3):
        if metrics(recs, float(thr))["box_coverage"] >= target:
            best = float(thr)
    return best


def evaluate(seeds):
    import torch
    import mnv3_shared
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"script": "src/baseline/tile_baseline.py", "tiling": "3x3 grid, side min(H,W)/2, resized to 224",
           "seeds": []}
    for s in seeds:
        m = mnv3_shared.build_mnv3_large(pretrained=False)
        m.load_state_dict(torch.load(TB / f"seed{s}" / "best.pt", map_location=device))
        m.eval().to(device)
        val, test = score_split(m, "valid", device), score_split(m, "test", device)
        thr = recall_first(val)
        row = {"seed": s, "thr": thr, "val": metrics(val, thr), "test": metrics(test, thr)}
        row["test_tile_area_frac_mean"] = float(np.mean([r["tile_area_frac"] for r in test]))
        row["test_box_area_frac_median"] = float(np.median([a for r in test for a in r["area_frac"]]))
        out["seeds"].append(row)
        print(json.dumps({k: v for k, v in row.items()}, indent=1), flush=True)
    keys = ("box_coverage", "fp_tiles_per_image", "hot_tiles_per_image", "flagged_area_frac_mean",
            "img_balanced_accuracy", "img_kappa")
    out["mean_test"] = {k: float(np.mean([r["test"][k] for r in out["seeds"]])) for k in keys}
    out["sd_test"] = {k: float(np.std([r["test"][k] for r in out["seeds"]], ddof=1)) for k in keys}
    (TB / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = ["# Tile-level base-paper baseline", "",
         "| seed | thr (val) | test box coverage | test FP tiles/img | hot tiles/img | flagged area | "
         "img TP/FP/FN/TN | img bal. acc | img kappa |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in out["seeds"]:
        t = r["test"]
        L.append(f"| {r['seed']} | {r['thr']:.3f} | {t['box_coverage']:.3f} | {t['fp_tiles_per_image']:.3f} | "
                 f"{t['hot_tiles_per_image']:.2f} | {100*t['flagged_area_frac_mean']:.0f}% | "
                 f"{t['img_tp']}/{t['img_fp']}/{t['img_fn']}/{t['img_tn']} | {t['img_balanced_accuracy']:.3f} | {t['img_kappa']:.3f} |")
    L += ["", f"A tile covers {100*out['seeds'][0]['test_tile_area_frac_mean']:.0f}% of the image; the median test "
          f"mine box covers {100*out['seeds'][0]['test_box_area_frac_median']:.2f}%."]
    (TB / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(TB / "tiles"))
    e = sub.add_parser("eval")
    e.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd == "build":
        build(Path(a.out))
    else:
        evaluate([int(v) for v in a.seeds.split(",")])


if __name__ == "__main__":
    main()
