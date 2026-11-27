#!/usr/bin/env python3
"""Step 0 dataset audit (FINAL_PLAN_2DAY, plan Step 0 items 1-3, 6). Nothing is scored here.

  1 inventory: images, labels, missing/orphan labels, empty labels, boxes, malformed lines
    (token count != 5, class != 0, coords outside [0,1], w/h <= 0), image sizes, box long-side px
  2 SULAND conversion fidelity: every converted box equals the SULAND_v2 source box (same 4 coords),
    no source line had a non-5-token (polygon) format, manifest n_boxes == on-disk boxes, long side 640
  3 grass sets: label files empty, A/B membership == domain_negatives.halves
  6 provenance of the R arm: every repeated image in v2 train, none in val/test (all 5 seeds)
  + montages for eyeballing: 20 SULAND frames per split with boxes, 30 grass-B frames
Outputs paper_results/v3/data_audit.{json,md} and paper_results/v3/audit_img/*.jpg (gitignored images).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUT = C.V3
IMG = OUT / "audit_img"
SPLIT_ANN = {"train": "data-iid/train", "valid": "data-iid/val", "test_iid": "data-iid/test", "test_ood": "data-ood/val"}


def inventory(img_dir, lab_dir, expect_single_class=True):
    ims = C.images(img_dir)
    stems = {p.stem for p in ims}
    labs = {p.stem for p in Path(lab_dir).glob("*.txt")} if Path(lab_dir).exists() else set()
    bad, classes, sizes, longside, nbox, empty = [], Counter(), Counter(), [], 0, 0
    for p in ims:
        with Image.open(p) as im:
            w, h = im.size
        sizes[f"{w}x{h}"] += 1
        L = C.read_labels(Path(lab_dir) / (p.stem + ".txt"))
        if not L:
            empty += 1
            continue
        for t in L:
            nbox += 1
            classes[t[0]] += 1
            ok = len(t) == 5
            if ok:
                try:
                    x, y, bw, bh = map(float, t[1:5])
                    ok = 0 <= x <= 1 and 0 <= y <= 1 and 0 < bw <= 1 and 0 < bh <= 1
                    longside.append(max(bw * w, bh * h))
                except ValueError:
                    ok = False
            if not ok or (expect_single_class and t[0] != "0"):
                bad.append((p.name, " ".join(t)))
    ls = np.array(longside) if longside else np.zeros(1)
    return {"images": len(ims), "label_files": len(labs), "missing_labels": len(stems - labs),
            "orphan_labels": len(labs - stems), "empty_or_missing": empty, "boxes": nbox,
            "classes": dict(classes), "malformed": len(bad), "malformed_examples": bad[:5],
            "sizes_top": sizes.most_common(4), "n_sizes": len(sizes),
            "box_longside_px_q": {q: float(np.quantile(ls, q / 100)) for q in (5, 25, 50, 75, 95)}}


def suland_fidelity():
    import csv
    rows = list(csv.DictReader(open(C.SULAND / "manifest.csv", encoding="utf-8")))
    res = {"manifest_rows": len(rows), "split_counts": dict(Counter(r["split"] for r in rows)), "box_mismatch": [],
           "src_non5": 0, "src_classes": Counter(), "manifest_vs_disk": [], "missing_src_label": 0,
           "not_640": [], "videos": {}}
    for r in rows:
        src = C.SULAND_ANN / SPLIT_ANN[r["split"]] / "labels" / r["video"] / (Path(r["source_file"]).stem + ".txt")
        S = C.read_labels(src)
        D = C.read_labels(C.SULAND / r["split"] / "labels" / (r["image"][:-4] + ".txt")) or []
        if S is None:
            res["missing_src_label"] += 1
            continue
        res["src_non5"] += sum(len(t) != 5 for t in S)
        for t in S:
            res["src_classes"][f"{r['split']}:{t[0]}"] += 1
        if [t[1:5] for t in S] != [t[1:5] for t in D] or any(t[0] != "0" for t in D):
            res["box_mismatch"].append(r["image"])
        if int(r["n_boxes"]) != len(D):
            res["manifest_vs_disk"].append(r["image"])
        with Image.open(C.SULAND / r["split"] / "images" / r["image"]) as im:
            if max(im.size) != 640:
                res["not_640"].append((r["image"], im.size))
        res["videos"].setdefault(r["split"], Counter())[r["video"]] += 1
    res["src_classes"] = dict(res["src_classes"])
    res["videos"] = {k: dict(v) for k, v in res["videos"].items()}
    for k in ("box_mismatch", "manifest_vs_disk", "not_640"):
        res[k + "_n"] = len(res[k])
        res[k] = res[k][:5]
    return res


def grass_check():
    H = C.grass_halves()
    out = {}
    for ds, (a, b) in H.items():
        d, l = C.grass_set(ds)
        names = [p.name for p in C.images(d)]
        nonempty = [n for n in names if C.read_labels(l / (Path(n).stem + ".txt"))]
        out[ds] = {"images": len(names), "A": len(a), "B": len(b), "A_and_B": len(set(a) & set(b)),
                   "A_or_B_equals_all": sorted(set(a) | set(b)) == sorted(names), "nonempty_labels": len(nonempty),
                   "nonempty_examples": nonempty[:5]}
    return out


def r_provenance():
    sys.path.insert(0, str(C.ROOT / "scripts" / "kaggle"))
    import prepare as kp
    tr = {p.name for p in C.images(C.V2 / "train" / "images")}
    ev = {p.name for s in ("valid", "test") for p in C.images(C.V2 / s / "images")}
    return {k: {"repeats": len(d), "in_train": len(d & tr), "in_val_or_test": len(d & ev)}
            for k in range(5) for d in [set(kp.spec(f"hnrep_s{k}")["dup"])]}


def montage(items, path, cols=5, cell=256):
    """items: list of (image path, label path or None)."""
    rows = (len(items) + cols - 1) // cols
    M = Image.new("RGB", (cols * cell, rows * cell), "white")
    for i, (ip, lp) in enumerate(items):
        im = Image.open(ip).convert("RGB")
        w, h = im.size
        d = ImageDraw.Draw(im)
        for t in (C.read_labels(lp) or []) if lp else []:
            x, y, bw, bh = map(float, t[1:5])
            d.rectangle([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h], outline=(255, 0, 0),
                        width=max(2, w // 200))
        im.thumbnail((cell, cell))
        M.paste(im, ((i % cols) * cell, (i // cols) * cell))
    M.save(path, quality=90)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(exist_ok=True)
    res = {"inventory": {}}
    for s in ("train", "valid", "test"):
        res["inventory"][f"v2_{s}"] = inventory(*C.v2_set(s))
    for s in ("train", "valid", "test_iid", "test_ood"):
        res["inventory"][f"suland_{s}"] = inventory(*C.suland_set(s))
    for ds in ("rumex", "cofly"):
        res["inventory"][f"grass_{ds}"] = inventory(*C.grass_set(ds), expect_single_class=False)
    res["suland_fidelity"] = suland_fidelity()
    res["grass"] = grass_check()
    res["r_provenance"] = r_provenance()
    rng = random.Random(0)
    for s in ("train", "valid", "test_iid", "test_ood"):
        d, l = C.suland_set(s)
        pos = [p for p in C.images(d) if C.read_labels(l / (p.stem + ".txt"))]
        pick = rng.sample(pos, min(20, len(pos)))
        montage([(p, l / (p.stem + ".txt")) for p in pick], IMG / f"suland_{s}.jpg")
    gb = [(C.grass_set(ds)[0] / n, None) for ds, (a, b) in C.grass_halves().items() for n in b]
    montage(rng.sample(gb, 30), IMG / "grass_B.jpg", cols=6)
    v2t = C.images(C.V2 / "train" / "images")
    montage([(p, C.V2 / "train" / "labels" / (p.stem + ".txt")) for p in rng.sample(v2t, 20)], IMG / "v2_train.jpg")
    (OUT / "data_audit.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    L = ["# v3 dataset audit (Step 0)", "", "## Inventory", "",
         "| set | images | labels | missing | orphan | empty | boxes | classes | malformed | sizes | box long side px q5/50/95 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["inventory"].items():
        q = v["box_longside_px_q"]
        L.append(f"| {k} | {v['images']} | {v['label_files']} | {v['missing_labels']} | {v['orphan_labels']} | "
                 f"{v['empty_or_missing']} | {v['boxes']} | {v['classes']} | {v['malformed']} | "
                 f"{v['n_sizes']} ({v['sizes_top'][0][0]} x{v['sizes_top'][0][1]}) | {q[5]:.0f}/{q[50]:.0f}/{q[95]:.0f} |")
    f = res["suland_fidelity"]
    L += ["", "## SULAND conversion fidelity", "",
          f"manifest rows {f['manifest_rows']} {f['split_counts']}; source labels missing {f['missing_src_label']}; "
          f"source non-5-token lines {f['src_non5']}; converted boxes != source boxes {f['box_mismatch_n']}; "
          f"manifest n_boxes != disk {f['manifest_vs_disk_n']}; long side != 640 {f['not_640_n']}",
          f"source classes (split:id -> boxes) {f['src_classes']}",
          f"videos per split { {k: len(v) for k, v in f['videos'].items()} }",
          "", "## Grass", "", json.dumps(res["grass"]), "", "## R-arm provenance", "", json.dumps(res["r_provenance"])]
    (OUT / "data_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
