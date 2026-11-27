#!/usr/bin/env python3
"""Build round-2 YOLO datasets locally from the same run specs as scripts/kaggle/prepare.py
(used on the PC GPU when Kaggle GPU sessions are unavailable). Files are copied; outputs gitignored.

    python scripts/build_round2.py hnbg_s0 ground_s0 loamlid_s0 ...
Output: paper_results/gpu_datasets/r2_<run>/{train,valid,test}/{images,labels} + data.yaml
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kaggle"))
import prepare as kp  # noqa: E402

EXTRAS = ROOT / "kaggle_upload" / "extras" / "kg_extras"
SULAND = Path(r"C:\Users\Delta\Downloads\ext_data\suland\sub\train")


def build(run):
    s = kp.spec(run)
    dst = ROOT / "paper_results" / "gpu_datasets" / f"r2_{run}"
    if (dst / "data.yaml").exists():
        print(run, "exists"); return
    if dst.exists():
        shutil.rmtree(dst)
    for split in ("train", "valid", "test"):
        for sub in ("images", "labels"):
            (dst / split / sub).mkdir(parents=True)
        for img in sorted((kp.V2 / split / "images").iterdir()):
            if split != "test" and any(img.name.startswith(p) for p in s["drop"]):
                continue
            shutil.copy2(img, dst / split / "images" / img.name)
            lab = kp.V2 / split / "labels" / (img.stem + ".txt")
            out = dst / split / "labels" / (img.stem + ".txt")
            shutil.copy2(lab, out) if lab.exists() else out.write_text("")
    ti, tl = dst / "train" / "images", dst / "train" / "labels"
    if s["suland"]:
        for img in sorted((SULAND / "images").iterdir()):
            shutil.copy2(img, ti / img.name)
            shutil.copy2(SULAND / "labels" / (img.stem + ".txt"), tl / (img.stem + ".txt"))
    for name in s["dup"]:
        p = Path(name)
        shutil.copy2(ti / name, ti / f"{p.stem}__dup{p.suffix}")
        lab = tl / f"{p.stem}.txt"
        out = tl / f"{p.stem}__dup.txt"
        shutil.copy2(lab, out) if lab.exists() else out.write_text("")
    for i, rel in enumerate(s["bg"]):
        shutil.copy2(EXTRAS / rel, ti / f"bgx_{i:05d}{Path(rel).suffix}")
        (tl / f"bgx_{i:05d}.txt").write_text("")
    kp_yaml = (f"path: {dst.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\n"
               "names:\n- Landmine\n")
    (dst / "data.yaml").write_text(kp_yaml, encoding="utf-8")
    print(run, "train", len(list(ti.iterdir())), "valid", len(list((dst / "valid" / "images").iterdir())),
          {k: (len(v) if isinstance(v, list) else v) for k, v in s.items() if k not in ("run",)})


if __name__ == "__main__":
    for r in sys.argv[1:]:
        build(r)
