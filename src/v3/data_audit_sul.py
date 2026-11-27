#!/usr/bin/env python3
"""Data checks for the ladder training set v3_SUL (RUN_LOG amendment 2), before any S/SP result.

1. Inventory of gpu_datasets/v3_SUL train/valid: counts (v2 train 3907 + SULAND train 1366 = 5273), a label file
   per image, YOLO format, single class 0; valid must equal v2 valid exactly (the threshold set is unchanged).
2. Every SULAND file in v3_SUL is byte-identical to ext_data/suland/sub/train, and no SULAND test file is in it.
3. Closeness of SULAND train to the evaluation halves (no model involved, pixels only): nearest-neighbour 32 px
   RGB MSE and pHash Hamming from every dev/sealed SULAND image (IID and OOD separately) to SULAND train, next to
   the within-half baseline (nearest other image of the same half). SULAND's IID split shares sites/conditions
   with train by design, so IID is expected to be closer than OOD; near-duplicates (MSE <= 200) must be 0.
4. Montage of 20 random SULAND train frames with their boxes (random.Random(0)), checked by eye.
Outputs paper_results/v3/data_audit_SUL.{json,md}, paper_results/v3/audit_img/sul_train_montage.jpg
"""
import csv
import filecmp
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from data_audit import inventory, montage  # noqa: E402

DS = C.ROOT / "paper_results" / "gpu_datasets" / "v3_SUL"


def nn_stats(q, ref, same=False):
    m = []
    R = np.stack([f[1] for f in ref])
    for i, f in enumerate(q):
        d = ((R - f[1]) ** 2).mean(axis=(1, 2, 3))
        if same:
            d[i] = np.inf
        m.append(float(d.min()))
    ham = C.hamming_matrix([f[0] for f in q], [f[0] for f in ref])
    if same:
        np.fill_diagonal(ham, 99)
    h = ham.min(1)
    m = np.array(m)
    return {"n": len(q), "mse_median": float(np.median(m)), "mse_min": float(m.min()), "mse_le200": int((m <= 200).sum()),
            "ham_le6": int((h <= 6).sum())}


def main():
    res = {}
    tr = inventory(DS / "train" / "images", DS / "train" / "labels")
    va = inventory(DS / "valid" / "images", DS / "valid" / "labels")
    res["inventory"] = {"train": tr, "valid": va}
    v2_tr, su_tr = C.images(C.V2 / "train" / "images"), C.images(C.SULAND / "train" / "images")
    v2_va = C.images(C.V2 / "valid" / "images")
    names = {p.name for p in C.images(DS / "train" / "images")}
    res["counts_ok"] = (tr["images"] == len(v2_tr) + len(su_tr) == 5273 and names == {p.name for p in v2_tr} | {p.name for p in su_tr}
                        and tr["missing_labels"] == 0 and tr["malformed"] == 0 and set(tr["classes"]) == {"0"})
    res["valid_equals_v2"] = sorted(p.name for p in C.images(DS / "valid" / "images")) == sorted(p.name for p in v2_va)
    same = [filecmp.cmp(p, DS / "train" / "images" / p.name, shallow=False)
            and filecmp.cmp(C.SULAND / "train" / "labels" / (p.stem + ".txt"), DS / "train" / "labels" / (p.stem + ".txt"), shallow=False)
            for p in su_tr]
    res["suland_identical"] = all(same)
    test_names = {p.name for s in ("test_iid", "test_ood", "valid") for p in C.images(C.SULAND / s / "images")}
    res["suland_test_or_valid_in_train"] = len(test_names & names)

    feat = lambda p: (C.phash(p), C.small(p))
    ftr = [feat(p) for p in su_tr]
    rows = list(csv.DictReader(open(C.V3 / "sealed_manifest.csv", encoding="utf-8")))
    res["closeness"] = {}
    for s in ("suland_test_iid", "suland_test_ood"):
        for half in ("dev", "sealed"):
            ps = [C.SULAND / s[len("suland_"):] / "images" / r["image"] for r in rows if r["set"] == s and r["half"] == half]
            fq = [feat(p) for p in ps]
            res["closeness"][f"{s}/{half}"] = {"to_suland_train": nn_stats(fq, ftr), "within_half": nn_stats(fq, fq, same=True)}

    rng = random.Random(0)
    pick = rng.sample(su_tr, 20)
    (C.V3 / "audit_img").mkdir(exist_ok=True)
    montage([(p, C.SULAND / "train" / "labels" / (p.stem + ".txt")) for p in pick], C.V3 / "audit_img" / "sul_train_montage.jpg")

    (C.V3 / "data_audit_SUL.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# v3_SUL training-set audit (ladder rows 1-2)", "",
         f"- train: {tr['images']} images ({len(v2_tr)} v2 + {len(su_tr)} SULAND), labels missing {tr['missing_labels']}, "
         f"malformed {tr['malformed']}, classes {tr['classes']}, boxes {tr['boxes']}, empty {tr['empty_or_missing']} -> **{'OK' if res['counts_ok'] else 'FAIL'}**",
         f"- valid identical to v2 valid (threshold set unchanged): **{res['valid_equals_v2']}**",
         f"- SULAND files byte-identical to source: **{res['suland_identical']}**; SULAND test/valid files in train: **{res['suland_test_or_valid_in_train']}**",
         "", "Nearest SULAND-train image for every evaluation image (32 px RGB MSE; pHash Hamming), vs the nearest other image of the same half:", "",
         "| set / half | n | to train: MSE median | MSE min | MSE<=200 | ham<=6 | within half: MSE median | ham<=6 |", "|---|---|---|---|---|---|---|---|"]
    for k, v in res["closeness"].items():
        a, b = v["to_suland_train"], v["within_half"]
        L.append(f"| {k} | {a['n']} | {a['mse_median']:.0f} | {a['mse_min']:.0f} | {a['mse_le200']} | {a['ham_le6']} | {b['mse_median']:.0f} | {b['ham_le6']} |")
    L += ["", "Montage: audit_img/sul_train_montage.jpg (20 random SULAND train frames, boxes in red)."]
    (C.V3 / "data_audit_SUL.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
