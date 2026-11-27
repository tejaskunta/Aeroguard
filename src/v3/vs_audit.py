#!/usr/bin/env python3
"""Ladder step 2 (RUN_LOG v3 amendment 3): build and audit the crop-mining data root for the S-matched verifier.

    python src/v3/vs_audit.py   -> paper_results/stage2_v3S/data/{train,valid}/{images,labels}
                                   paper_results/v3/vs_audit.{json,md}
train = gpu_datasets/v3_SUL/train (v2 train + SULAND train, the data S was trained on), hard links (copy fallback)
valid = v2 valid + SULAND valid (copies); used only for crop-classifier monitoring and for tau/pi (VALC)
Checks: counts 5273 / 342; a label file per image; unique names; no SULAND test file (test_iid/test_ood, i.e. no
dev or sealed image) in train or valid; SULAND valid disjoint from train; byte-identical copies.
Refuses to run if the target exists with different content (re-running on a correct build only re-audits).
"""
import csv
import filecmp
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SRC_TRAIN = C.ROOT / "paper_results" / "gpu_datasets" / "v3_SUL" / "train"
DATA = C.ROOT / "paper_results" / "stage2_v3S" / "data"


def place(src, dst, link):
    if dst.exists():
        assert filecmp.cmp(src, dst, shallow=False), f"different file already at {dst}"
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def lab(img):
    return img.parent.parent / "labels" / (img.stem + ".txt")


def main():
    train = [(p, True) for p in C.images(SRC_TRAIN / "images")]
    valid = [(p, False) for p in C.images(C.V2 / "valid" / "images")] + \
            [(p, False) for p in C.images(C.SULAND / "valid" / "images")]
    res = {}
    for split, items in (("train", train), ("valid", valid)):
        names = [p.name for p, _ in items]
        assert len(set(names)) == len(names), f"{split}: duplicate image names"
        miss = [p.name for p, _ in items if not lab(p).exists()]
        assert not miss, f"{split}: {len(miss)} images without a label file, e.g. {miss[:3]}"
        for p, link in items:
            place(p, DATA / split / "images" / p.name, link)
            place(lab(p), DATA / split / "labels" / lab(p).name, link)
        res[split] = {"images": len(items), "label_files": len(items)}

    tr = {p.name for p in C.images(DATA / "train" / "images")}
    va = {p.name for p in C.images(DATA / "valid" / "images")}
    test = {p.name for s in ("test_iid", "test_ood") for p in C.images(C.SULAND / s / "images")}
    sealed_rows = list(csv.DictReader(open(C.V3 / "sealed_manifest.csv", encoding="utf-8")))
    evalnames = {r["image"] for r in sealed_rows}
    sul_va = {p.name for p in C.images(C.SULAND / "valid" / "images")}
    res["counts_ok"] = len(tr) == 5273 and len(va) == 342
    res["suland_test_in_train"] = len(test & tr)
    res["suland_test_in_valid"] = len(test & va)
    res["dev_or_sealed_in_train_or_valid"] = len(evalnames & (tr | va))
    res["suland_valid_in_train"] = len(sul_va & tr)
    res["only_expected_files"] = (len(list((DATA / "train" / "images").iterdir())) == 5273
                                  and len(list((DATA / "valid" / "images").iterdir())) == 342)
    ok = (res["counts_ok"] and res["only_expected_files"] and res["suland_test_in_train"] == 0
          and res["suland_test_in_valid"] == 0 and res["dev_or_sealed_in_train_or_valid"] == 0
          and res["suland_valid_in_train"] == 0)
    res["PASS"] = ok
    (C.V3 / "vs_audit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# V_S crop-mining data root audit (RUN_LOG v3 amendment 3)", "",
         f"- train: {res['train']['images']} images (v3_SUL train, hard links), labels for every image",
         f"- valid: {res['valid']['images']} images (v2 valid + SULAND valid, copies), labels for every image",
         f"- SULAND test files in train / valid: {res['suland_test_in_train']} / {res['suland_test_in_valid']}",
         f"- dev or sealed images (sealed_manifest) in train or valid: {res['dev_or_sealed_in_train_or_valid']}",
         f"- SULAND valid in train: {res['suland_valid_in_train']}",
         f"- counts 5273 / 342 and no extra files: {res['counts_ok'] and res['only_expected_files']}",
         "", f"**{'PASS' if ok else 'FAIL'}**"]
    (C.V3 / "vs_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    assert ok, "audit failed"


if __name__ == "__main__":
    main()
