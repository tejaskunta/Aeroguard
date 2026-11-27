#!/usr/bin/env python3
"""Fetch a subset of UAVVaste (Kraft et al. 2021, Remote Sensing 13(5):965; Zenodo 10.5281/zenodo.8214061,
CC BY 4.0; repo PUTvision/UAVVaste Apache-2.0) as mine-free clutter backgrounds for arm N (v3 plan).

Images are read from the full Zenodo zip (UAVVasteDataset.zip, md5 1575c32c04bdf944047563e4a1786c2a, verified
before use); the Flickr URL list was rate-limited (HTTP 429) and the Zenodo endpoint does not serve byte ranges. 240 images with a short side >= 1600 px are drawn with random.Random(0); from each,
one square crop of side = short side / 2 at a random position, resized to 640x640, so litter (median
88 px at full resolution) lands at ~52 px, the scale of our mines (median 22 px train / 49 px test).
Output (outside the repo, untrusted download in its own folder):
  C:/Users/Delta/Downloads/ext_data/uavvaste/tiles/uav_XXXX.jpg + tiles_manifest.csv
"""
import csv
import io
import json
import random
from pathlib import Path

import hashlib
import zipfile

from PIL import Image

EXT = Path(r"C:\Users\Delta\Downloads\ext_data\uavvaste")
N = 240


def main():
    ann = json.loads((EXT / "annotations.json").read_text(encoding="utf-8"))
    boxes = {}
    for a in ann["annotations"]:
        boxes.setdefault(a["image_id"], []).append(a["bbox"])
    imgs = sorted((i for i in ann["images"] if min(i["width"], i["height"]) >= 1600), key=lambda i: i["file_name"])
    zp = EXT / "UAVVasteDataset.zip"
    md5 = hashlib.md5()
    with open(zp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            md5.update(chunk)
    assert md5.hexdigest() == "1575c32c04bdf944047563e4a1786c2a", "zip checksum mismatch"
    z = zipfile.ZipFile(zp)
    members = {Path(n).name: n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))}
    rng = random.Random(0)
    pick = rng.sample(imgs, N + 30)  # spares for dead links
    out = EXT / "tiles"
    out.mkdir(exist_ok=True)
    rows = []
    for im in pick:
        if len(rows) == N:
            break
        name = f"uav_{len(rows):04d}.jpg"
        try:
            raw = z.read(members[im["file_name"]])
            src = Image.open(io.BytesIO(raw))
            src.verify()
            src = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as e:  # missing member or not an image: skip, keep the draw order
            print("skip", im["file_name"], e)
            continue
        if src.size != (im["width"], im["height"]):
            print("skip size mismatch", im["file_name"], src.size)
            continue
        w, h = src.size
        s = min(w, h) // 2
        x, y = rng.randint(0, w - s), rng.randint(0, h - s)
        src.crop((x, y, x + s, y + s)).resize((640, 640), Image.BILINEAR).save(out / name, quality=92)
        inside = sum(1 for b in boxes.get(im["id"], []) if b[0] >= x and b[1] >= y and b[0] + b[2] <= x + s and b[1] + b[3] <= y + s)
        rows.append({"tile": name, "source": im["file_name"], "flickr_url": im["flickr_url"],
                     "crop_xywh": f"{x},{y},{s},{s}", "litter_boxes_in_crop": inside})
    with open(EXT / "tiles_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("tiles", len(rows), "with litter", sum(r["litter_boxes_in_crop"] > 0 for r in rows))


if __name__ == "__main__":
    main()
