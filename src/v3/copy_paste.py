#!/usr/bin/env python3
"""Arm C composites (FINAL_PLAN_2DAY §3): mine patches from the v2 TRAIN split pasted onto arm N's
background pool (grass A half + UAVVaste tiles), labels written from the paste positions.

Patch rule: every v2-train box with long side >= 12 px, not touching the image border, cut with a 10%
margin; patches with > 3% near-black pixels (Roboflow rotation borders) are skipped.
Paste rule (random.Random(0)): 1-4 mines per composite, scale 0.7-1.3, rotation by a multiple of 90
degrees (keeps the axis-aligned box tight), horizontal flip with p = 0.5, feathered alpha edge (Gaussian
ramp over the margin), no overlap between pastes, fully inside the image. Label = the original box
(without margin) after the same scale/rotation/flip, offset to the paste position.
Blocking check: montage of 30 composites with boxes drawn (eyeballed), assertion that every patch
source is a v2-train image, backgrounds = the N pool (already MSE-checked against dev/sealed).
Output kaggle_upload/cp/kg_cp/{cp_images,cp_labels} + paper_results/v3/cp_manifest.csv.
"""
import csv
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from data_audit import montage  # noqa: E402

N_COMP = 1000
OUT = C.ROOT / "kaggle_upload" / "cp" / "kg_cp"


def patches():
    out = []
    for p in C.images(C.V2 / "train" / "images"):
        L = C.read_labels(C.V2 / "train" / "labels" / (p.stem + ".txt")) or []
        if not L:
            continue
        with Image.open(p) as im:
            w, h = im.size
        for t in L:
            x, y, bw, bh = (float(v) for v in t[1:5])
            x1, y1, x2, y2 = (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h
            if max(x2 - x1, y2 - y1) < 12 or x1 <= 1 or y1 <= 1 or x2 >= w - 1 or y2 >= h - 1:
                continue
            mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
            X1, Y1, X2, Y2 = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
            out.append((p, (X1, Y1, X2, Y2), (x1 - X1, y1 - Y1, x2 - X1, y2 - Y1)))
    return out


def cut(path, crop):
    with Image.open(path) as im:
        return im.convert("RGB").crop(tuple(int(round(v)) for v in crop))


def transform(img, box, scale, rot, flip):
    """Scale, rotate by rot*90 deg CCW, optional horizontal flip; box (x1,y1,x2,y2) follows."""
    w, h = img.size
    nw, nh = max(2, round(w * scale)), max(2, round(h * scale))
    sx, sy = nw / w, nh / h
    img = img.resize((nw, nh), Image.BILINEAR)
    b = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
    W, H = nw, nh
    for _ in range(rot):  # 90 deg CCW: (x, y) -> (y, W - x)
        img = img.transpose(Image.Transpose.ROTATE_90)
        b = [b[1], W - b[2], b[3], W - b[0]]
        W, H = H, W
    if flip:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        b = [W - b[2], b[1], W - b[0], b[3]]
    return img, b


def feather(size, box):
    """Alpha = 1 on an ellipse fitted to the mine box (enlarged 8%), Gaussian ramp to 0 outwards.
    A rectangular mask left the source image's background visible as a rectangle around large patches
    (a texture break the detector could learn as a shortcut); mines are compact, roughly round objects."""
    from PIL import ImageDraw
    W, H = size
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    rx, ry = 0.54 * (box[2] - box[0]), 0.54 * (box[3] - box[1])
    a = Image.new("L", (W, H), 0)
    ImageDraw.Draw(a).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
    r = max(1.0, 0.35 * min(box[0], box[1], W - box[2], H - box[3]) + 0.04 * max(rx, ry))
    arr = np.asarray(a.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255
    yy, xx = np.mgrid[0:H, 0:W]
    inner = ((xx + 0.5 - cx) / (0.85 * rx)) ** 2 + ((yy + 0.5 - cy) / (0.85 * ry)) ** 2 <= 1
    arr[inner] = 1.0                              # the mine itself is never blended away
    return arr


def main():
    rng = random.Random(0)
    P = patches()
    tr = {p.name for p in C.images(C.V2 / "train" / "images")}
    keep = []
    for p, crop, box in P:
        a = np.asarray(cut(p, crop), np.int16)
        if (a.max(axis=2) < 10).mean() <= 0.03:
            keep.append((p, crop, box))
    assert all(p.name in tr for p, _, _ in keep)
    import build_negatives as BN
    bgs = [p for _, p, _ in BN.negatives()]
    (OUT / "cp_images").mkdir(parents=True, exist_ok=True)
    (OUT / "cp_labels").mkdir(parents=True, exist_ok=True)
    rows, items = [], []
    for i in range(N_COMP):
        bgp = bgs[i % len(bgs)]
        bg = Image.open(bgp).convert("RGB")
        if max(bg.size) != 640:
            s = 640 / max(bg.size)
            bg = bg.resize((round(bg.width * s), round(bg.height * s)), Image.BILINEAR)
        W, H = bg.size
        canvas = np.asarray(bg, np.float32).copy()
        placed, labels = [], []
        for _ in range(rng.randint(1, 4)):
            for _try in range(30):
                p, crop, box = rng.choice(keep)
                img, b = transform(cut(p, crop), box, rng.uniform(0.7, 1.3), rng.randrange(4), rng.random() < 0.5)
                pw, ph = img.size
                if pw >= W or ph >= H:
                    continue
                x0, y0 = rng.randint(0, W - pw), rng.randint(0, H - ph)
                if any(not (x0 + pw <= a or a2 <= x0 or y0 + ph <= b_ or b2 <= y0) for a, b_, a2, b2 in placed):
                    continue
                al = feather((pw, ph), b)[..., None]
                canvas[y0:y0 + ph, x0:x0 + pw] = al * np.asarray(img, np.float32) + (1 - al) * canvas[y0:y0 + ph, x0:x0 + pw]
                placed.append((x0, y0, x0 + pw, y0 + ph))
                gx1, gy1, gx2, gy2 = x0 + b[0], y0 + b[1], x0 + b[2], y0 + b[3]
                labels.append((gx1, gy1, gx2, gy2))
                rows.append({"composite": f"cp_{i:04d}.jpg", "background": str(bgp), "patch_source": p.name,
                             "box_xyxy": ",".join(f"{v:.1f}" for v in (gx1, gy1, gx2, gy2))})
                break
        name = f"cp_{i:04d}"
        Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).save(OUT / "cp_images" / f"{name}.jpg", quality=92)
        (OUT / "cp_labels" / f"{name}.txt").write_text("".join(
            f"0 {(a + c) / 2 / W:.6f} {(b_ + d) / 2 / H:.6f} {(c - a) / W:.6f} {(d - b_) / H:.6f}\n" for a, b_, c, d in labels))
        items.append((OUT / "cp_images" / f"{name}.jpg", OUT / "cp_labels" / f"{name}.txt"))
    with open(C.V3 / "cp_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    montage(random.Random(1).sample(items, 30), C.V3 / "audit_img" / "composites.jpg", cols=6)
    print("patches", len(P), "kept", len(keep), "composites", N_COMP, "mines pasted", len(rows),
          "backgrounds", len(bgs), "unique patch sources", len({r['patch_source'] for r in rows}))


if __name__ == "__main__":
    main()
