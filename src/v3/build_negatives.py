#!/usr/bin/env python3
"""Arm N training set (FINAL_PLAN_2DAY §3): BASE v2 data + ~500 empty-label background images.

Negatives:
  grass A half  RumexDrone A sites (HaldenSued, HaldenNord, Wallenwil, TaenikonWiese) + CoFly A frames:
                sites/frames in neither dev nor sealed (CoFly B is >= 12 m from every A frame)
  UAVVaste      240 litter/clutter tiles (scripts/fetch_uavvaste.py; CC BY 4.0)
Checks (block the build): every negative label empty; no negative name collides with v2; nearest
32 px MSE of every negative to every dev and sealed image (grass + SULAND) > 200 (data-level leakage
check, no model is scored); montage of 30 negatives for eyeballing.
Output paper_results/gpu_datasets/v3_N/{train,valid,test}/{images,labels} + data.yaml;
paper_results/v3/negatives_manifest.csv, negatives_audit.json, audit_img/negatives.jpg.
"""
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from data_audit import montage  # noqa: E402

UAV = Path(r"C:\Users\Delta\Downloads\ext_data\uavvaste\tiles")
DST = C.ROOT / "paper_results" / "gpu_datasets" / "v3_N"


def negatives():
    out = []
    for ds, (a, b) in C.grass_halves().items():
        out += [(f"neg_{ds}_{i:04d}{Path(n).suffix}", C.EG / ds / "images" / n, f"grass_A:{ds}") for i, n in enumerate(a)]
    out += [(f"neg_uav_{p.stem[4:]}.jpg", p, "uavvaste") for p in C.images(UAV)]
    return out


def eval_images():
    rows = list(csv.DictReader(open(C.V3 / "sealed_manifest.csv", encoding="utf-8")))
    ps = []
    for r in rows:
        base = C.SULAND / r["set"][len("suland_"):] if r["set"].startswith("suland") else C.EG / r["set"][len("grass_"):]
        ps.append(base / "images" / r["image"])
    return ps


def main():
    neg = negatives()
    n_uav = sum(1 for *_, t in neg if t == "uavvaste")
    assert n_uav >= 230, f"only {n_uav} UAVVaste tiles (expected 240): fetch incomplete, not building"
    assert len({n for n, _, _ in neg}) == len(neg)
    v2names = {p.name for s in ("train", "valid", "test") for p in C.images(C.V2 / s / "images")}
    assert not ({n for n, _, _ in neg} & v2names)
    ev = eval_images()
    mse = C.nearest_mse([C.small(p) for _, p, _ in neg], [C.small(p) for p in ev])
    m = np.array([x[0] for x in mse])
    closest = [(float(m[i]), str(neg[i][1].name), str(ev[mse[i][1]].name)) for i in np.argsort(m)[:10]]
    audit = {"n": len(neg), "by_source": {s: sum(1 for *_, t in neg if t.startswith(s)) for s in ("grass_A", "uavvaste")},
             "eval_images_checked": len(ev), "mse_le80": int((m <= 80).sum()), "mse_le200": int((m <= 200).sum()),
             "mse_min": float(m.min()), "mse_median": float(np.median(m)), "closest": closest}
    (C.V3 / "negatives_audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    print(json.dumps(audit, indent=1))
    if audit["mse_le200"]:
        raise SystemExit("negatives too close to dev/sealed images: inspect closest pairs; dataset NOT built")
    rng = random.Random(0)
    montage([(p, None) for _, p, _ in rng.sample(neg, 30)], C.V3 / "audit_img" / "negatives.jpg", cols=6)
    if (DST / "data.yaml").exists():
        print("exists", DST)
        return
    if DST.exists():
        shutil.rmtree(DST)
    for split in ("train", "valid", "test"):
        for sub in ("images", "labels"):
            (DST / split / sub).mkdir(parents=True)
        for img in C.images(C.V2 / split / "images"):
            shutil.copy2(img, DST / split / "images" / img.name)
            lab = C.V2 / split / "labels" / (img.stem + ".txt")
            out = DST / split / "labels" / (img.stem + ".txt")
            shutil.copy2(lab, out) if lab.exists() else out.write_text("")
    with open(C.V3 / "negatives_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_name", "source_path", "source"])
        for n, p, t in neg:
            shutil.copy2(p, DST / "train" / "images" / n)
            (DST / "train" / "labels" / (Path(n).stem + ".txt")).write_text("")
            w.writerow([n, str(p), t])
    (DST / "data.yaml").write_text(f"path: {DST.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
                                   "nc: 1\nnames:\n- Landmine\n", encoding="utf-8")
    n_tr = len(C.images(DST / "train" / "images"))
    assert n_tr == 3907 + len(neg), n_tr
    print("built", DST, "train", n_tr, "negatives", len(neg))


if __name__ == "__main__":
    main()
