#!/usr/bin/env python3
"""Build the YOLO datasets for the two GPU experiments (files are copied; outputs gitignored).

hardneg  -> paper_results/gpu_datasets/hardneg/
    Detector-side hard negatives. Train = the full v2 train split, plus a second copy of every
    train image in which the epoch-20 detector made a false positive (source images of the
    kind=yolo_fp crops in paper_results/stage2/crops/manifest.csv), plus the mined false-positive
    crops themselves as unlabeled background images (capped at 10 % of the train list).
    val/test = the unchanged v2 valid/test splits.

xsrc_A   -> paper_results/gpu_datasets/xsrc_A/      (strict cross-source, fold A)
    Train/valid from ds0 + ds1 only (their v2 train/valid images); test = EVERY Jan and May
    image (all splits), sources the models never see.
xsrc_B   -> paper_results/gpu_datasets/xsrc_B/      (fold B)
    Train/valid from ds0 + Jan + May; test = every ds1 image.

    python scripts/build_gpu_datasets.py hardneg|randrep|xsrc_A|xsrc_B
"""
import csv
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2")
OUT = ROOT / "paper_results" / "gpu_datasets"
MANIFEST = ROOT / "paper_results" / "split_v2" / "split_manifest.csv"


def copy_pair(img: Path, split_src: str, dst: Path, split_dst: str, new_name: str = None):
    name = new_name or img.name
    (dst / split_dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / split_dst / "labels").mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, dst / split_dst / "images" / name)
    lab = V2 / split_src / "labels" / (img.stem + ".txt")
    out = dst / split_dst / "labels" / (Path(name).stem + ".txt")
    if lab.exists():
        shutil.copy2(lab, out)
    else:
        out.write_text("")


def yaml(dst: Path):
    (dst / "data.yaml").write_text(
        f"path: {dst.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\n"
        "names:\n- Landmine\n", encoding="utf-8")


def hardneg():
    dst = OUT / "hardneg"
    if dst.exists():
        shutil.rmtree(dst)
    for split in ("train", "valid", "test"):
        for img in sorted((V2 / split / "images").iterdir()):
            copy_pair(img, split, dst, split)
    rows = list(csv.DictReader(open(ROOT / "paper_results/stage2/crops/manifest.csv", encoding="utf-8")))
    fp_rows = [r for r in rows if r["split"] == "train" and r["kind"] == "yolo_fp"]
    hard = sorted({r["source_image"] for r in fp_rows})
    for name in hard:
        img = V2 / "train" / "images" / name
        if img.exists():
            copy_pair(img, "train", dst, "train", new_name=f"{img.stem}__dup{img.suffix}")
    n_train = len(list((dst / "train" / "images").iterdir()))
    cap = int(0.10 * n_train)
    rng = random.Random(0)
    bg = rng.sample(fp_rows, min(cap, len(fp_rows)))
    for i, r in enumerate(bg):
        p = Path(r["path"])
        shutil.copy2(p, dst / "train" / "images" / f"bgfp_{i:05d}{p.suffix}")
        (dst / "train" / "labels" / f"bgfp_{i:05d}.txt").write_text("")
    yaml(dst)
    print(f"hardneg: {n_train} train images incl. {len(hard)} duplicated hard images, + {len(bg)} background crops")


def randrep():
    """Control for hardneg: same list size, but the repeated train images are drawn at random
    (same number) and the background images are random background crops (kind=random_bg),
    not mined false positives. Isolates *which* images/crops are added from *how many*."""
    dst = OUT / "randrep"
    if dst.exists():
        shutil.rmtree(dst)
    for split in ("train", "valid", "test"):
        for img in sorted((V2 / split / "images").iterdir()):
            copy_pair(img, split, dst, split)
    rows = list(csv.DictReader(open(ROOT / "paper_results/stage2/crops/manifest.csv", encoding="utf-8")))
    n_hard = len({r["source_image"] for r in rows if r["split"] == "train" and r["kind"] == "yolo_fp"})
    n_fp = len([r for r in rows if r["split"] == "train" and r["kind"] == "yolo_fp"])
    rng = random.Random(1)
    train = sorted((V2 / "train" / "images").iterdir())
    for img in rng.sample(train, n_hard):
        copy_pair(img, "train", dst, "train", new_name=f"{img.stem}__dup{img.suffix}")
    n_train = len(list((dst / "train" / "images").iterdir()))
    cap = min(int(0.10 * n_train), n_fp)
    bg_rows = [r for r in rows if r["split"] == "train" and r["kind"] == "random_bg"]
    for i, r in enumerate(rng.sample(bg_rows, cap)):
        p = Path(r["path"])
        shutil.copy2(p, dst / "train" / "images" / f"bgrand_{i:05d}{p.suffix}")
        (dst / "train" / "labels" / f"bgrand_{i:05d}.txt").write_text("")
    yaml(dst)
    print(f"randrep: {n_train} train images incl. {n_hard} random duplicates, + {cap} random background crops")


def xsrc(fold: str, test_sources):
    dst = OUT / f"xsrc_{fold}"
    if dst.exists():
        shutil.rmtree(dst)
    src_of = {}
    for row in csv.DictReader(open(MANIFEST, encoding="utf-8")):
        src_of[row["image"].split("/")[-1]] = (row["source"], row["split"])
    n = {"train": 0, "valid": 0, "test": 0}
    for name, (src, split) in sorted(src_of.items()):
        img = V2 / split / "images" / name
        if not img.exists():
            continue
        if src in test_sources:
            copy_pair(img, split, dst, "test"); n["test"] += 1
        elif split in ("train", "valid"):
            copy_pair(img, split, dst, split); n[split] += 1
        # original-test images of the training sources are left out (not needed)
    yaml(dst)
    print(f"xsrc_{fold}: {n}")


if __name__ == "__main__":
    {"hardneg": hardneg, "randrep": randrep,
     "xsrc_A": lambda: xsrc("A", {"Jan_lwir", "May_lwir"}),
     "xsrc_B": lambda: xsrc("B", {"ds1"})}[sys.argv[1]]()
