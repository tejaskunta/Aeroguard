#!/usr/bin/env python3
"""Prepare Kaggle uploads and per-run kernels for the YOLO-improvement round (gitignored outputs).

    python scripts/kaggle/prepare.py data          # build kaggle_upload/{base,extras} + dataset metadata
    python scripts/kaggle/prepare.py kernel RUN    # write kaggle_upload/kernels/RUN/{train.py,kernel-metadata.json}

Datasets are uploaded PRIVATE (the original corpus licences are unrecorded).
Runs (all: YOLOv8s, 75 epochs, batch 8, 640, patience 20, save_period 5, same as the paper recipe):
    base_s{k}     plain v2 train split (Kaggle-hardware baseline)
    hnbg_s{k}     + mined false-positive crops (that seed's own epoch-20 mining) as background images, no repeats
    hnrep_s{k}    + a second copy of each train image with a mined false positive, no background crops
    hn_s{k}       repeats + background crops (the paper's recipe, own-seed mining)
    ground_s{k}   + mine-free ground images from the A half of RumexDrone / CoFly sites as empty images
Extra variants are added to RUNS as later steps need them.
"""
import csv
import json
import os
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2")
UP = ROOT / "kaggle_upload"
USER = os.environ.get("KAGGLE_USER", "gtkmit2006")  # second account: KAGGLE_USER=riverdelta (same files, same kernels)
BASE_SLUG, EXTRA_SLUG = "landmine-v2-base", "landmine-extras-v2"
CP_SLUG = "landmine-v3-cp"  # arm C composites (src/v3/copy_paste.py)
SULAND_SLUG = "landmine-suland-sub"  # SULAND_v2 train frames (CC BY 4.0), see scripts/fetch_suland.py
# crops manifest whose yolo_fp rows were mined by that seed's own epoch-20 detector
FP_MANIFEST = {0: ROOT / "paper_results/stage2/crops/manifest.csv",
               1: ROOT / "paper_results/stage2_indep/s1/crops/manifest.csv",
               2: ROOT / "paper_results/stage2_indep/s2/crops/manifest.csv",
               3: ROOT / "paper_results/stage2/s2_ratio1_s3/crops/manifest.csv",
               4: ROOT / "paper_results/stage2/s2_ratio1_s4/crops/manifest.csv"}
EG = ROOT / "paper_results" / "empty_ground"


def fp_rows(k):
    rows = csv.DictReader(open(FP_MANIFEST[k], encoding="utf-8"))
    return [r for r in rows if r["split"] == "train" and r["kind"] == "yolo_fp"]


def ground_a():
    sys.path.insert(0, str(ROOT / "src" / "analysis"))
    from domain_negatives import halves  # same site split as the verifier experiment
    return {ds: halves(ds)[0] for ds in ("rumex", "cofly")}


def gname(ds, i):
    return f"{ds}_{i:04d}.jpg"


def meta(path, slug, title):
    (path / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": f"{USER}/{slug}", "licenses": [{"name": "unknown"}]}, indent=1))


def data():
    base = UP / "base"
    if not base.exists():
        shutil.copytree(V2, base / "landmine_combined_v2")
    meta(base, BASE_SLUG, "landmine v2 base")
    ex = UP / "extras" / "kg_extras"
    if ex.exists():
        shutil.rmtree(ex)
    for k in FP_MANIFEST:
        d = ex / f"fp_s{k}"
        d.mkdir(parents=True)
        for r in fp_rows(k):
            p = Path(r["path"])
            if not p.is_absolute():
                p = ROOT / p
            shutil.copy2(p, d / p.name)
    mapping = {}
    for ds, names in ground_a().items():
        d = ex / f"ground_{ds}"
        d.mkdir(parents=True)
        for i, n in enumerate(names):  # plain names: Kaggle rejects brackets/commas in CoFly names
            shutil.copy2(EG / ds / "images" / n, d / gname(ds, i))
            mapping[f"ground_{ds}/{gname(ds, i)}"] = n
    json.dump(mapping, open(UP / "ground_name_map.json", "w"), indent=1)
    meta(UP / "extras", EXTRA_SLUG, "landmine extras")
    print({p.name: len(list(p.iterdir())) for p in ex.iterdir()})


def spec(run):
    kind, k = run.rsplit("_s", 1)
    k = int(k)
    s = {"run": run, "seed": k, "dup": [], "bg": [], "drop": [], "suland": False}
    lo = {"loamlid": ["Jan_", "May_"], "lods1": ["ds1_"], "lods0": ["ds0_"]}
    if kind.endswith("n") and kind[:-1] in lo:      # leave-one-source-out WITHOUT SULAND
        s["drop"] = lo[kind[:-1]]
    elif kind in lo:                                 # leave-one-source-out WITH SULAND train frames
        s["drop"], s["suland"] = lo[kind], True
    elif kind in ("suland", "sul3"):                 # full corpus + SULAND train frames (sul3 = v3 arm S)
        s["suland"] = True
    elif kind == "sp3":                              # v3 ladder row 2: + SULAND, YOLOv8s-P2 (backbone from yolov8s.pt)
        s["suland"], s["model"] = True, "p2"
    elif kind == "base":
        pass
    elif kind == "cp":                               # v3 arm C: base + copy-paste composites (labels included)
        s["cp"] = True
    elif kind in ("hnbg", "hnrep", "hn"):
        rows = fp_rows(k)
        if kind in ("hnrep", "hn"):
            s["dup"] = sorted({r["source_image"] for r in rows})
        if kind in ("hnbg", "hn"):
            n_train = len(list((V2 / "train" / "images").iterdir())) + len(s["dup"])
            pick = random.Random(0).sample(rows, min(int(0.10 * n_train), len(rows)))
            s["bg"] = [f"fp_s{k}/{Path(r['path']).name}" for r in pick]
    elif kind == "ground":
        s["bg"] = [f"ground_{ds}/{gname(ds, i)}" for ds, names in ground_a().items() for i in range(len(names))]
    else:
        raise SystemExit(f"unknown run {run}")
    return s


TRAIN = r'''
import glob, json, os, shutil, subprocess, sys, time
SPEC = json.loads(r"""__SPEC__""")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.117"], check=True)

def find_dir(pred):
    for root, dirs, files in os.walk("/kaggle/input"):
        if pred(root, dirs, files):
            return root
    raise SystemExit("not found")

base = find_dir(lambda r, d, f: {"train", "valid", "test"} <= set(d) and os.path.isdir(os.path.join(r, "train", "images")))
extras = find_dir(lambda r, d, f: "fp_s0" in d and "ground_rumex" in d)
ds = "/tmp/ds"
for split in ("train", "valid", "test"):
    shutil.copytree(os.path.join(base, split), os.path.join(ds, split))
ti, tl = os.path.join(ds, "train", "images"), os.path.join(ds, "train", "labels")
for split in ("train", "valid"):                     # leave sources out of train AND valid
    for sub in ("images", "labels"):
        d = os.path.join(ds, split, sub)
        for f in os.listdir(d):
            if any(f.startswith(p) for p in SPEC["drop"]):
                os.remove(os.path.join(d, f))
if SPEC["suland"]:
    su = find_dir(lambda r, d, f: "suland_images" in d and "suland_labels" in d)
    for f in os.listdir(os.path.join(su, "suland_images")):
        shutil.copy2(os.path.join(su, "suland_images", f), os.path.join(ti, f))
        lab = os.path.join(su, "suland_labels", os.path.splitext(f)[0] + ".txt")
        out = os.path.join(tl, os.path.splitext(f)[0] + ".txt")
        shutil.copy2(lab, out) if os.path.exists(lab) else open(out, "w").close()
for name in SPEC["dup"]:
    stem, ext = os.path.splitext(name)
    shutil.copy2(os.path.join(ti, name), os.path.join(ti, f"{stem}__dup{ext}"))
    lab = os.path.join(tl, stem + ".txt")
    out = os.path.join(tl, f"{stem}__dup.txt")
    shutil.copy2(lab, out) if os.path.exists(lab) else open(out, "w").close()
for i, rel in enumerate(SPEC["bg"]):
    ext = os.path.splitext(rel)[1]
    shutil.copy2(os.path.join(extras, rel), os.path.join(ti, f"bgx_{i:05d}{ext}"))
    open(os.path.join(tl, f"bgx_{i:05d}.txt"), "w").close()
if SPEC.get("cp"):
    cp = find_dir(lambda r, d, f: "cp_images" in d and "cp_labels" in d)
    for f in os.listdir(os.path.join(cp, "cp_images")):
        shutil.copy2(os.path.join(cp, "cp_images", f), os.path.join(ti, f))
        shutil.copy2(os.path.join(cp, "cp_labels", os.path.splitext(f)[0] + ".txt"), tl)
open(os.path.join(ds, "data.yaml"), "w").write(
    f"path: {ds}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames:\n- Landmine\n")
print("train images:", len(os.listdir(ti)), "valid:", len(os.listdir(os.path.join(ds, "valid", "images"))),
      "dup", len(SPEC["dup"]), "bg", len(SPEC["bg"]), "drop", SPEC["drop"], "suland", SPEC["suland"], "cp", SPEC.get("cp"), flush=True)

from ultralytics import YOLO
t = time.time()
(YOLO("yolov8s-p2.yaml").load("yolov8s.pt") if SPEC.get("model") == "p2" else YOLO("yolov8s.pt")).train(data=os.path.join(ds, "data.yaml"), epochs=75, imgsz=640, batch=8, device=0,
                         workers=4, patience=20, seed=SPEC["seed"], save_period=5, name=SPEC["run"],
                         project="/tmp/runs", plots=True, val=True)
src = f"/tmp/runs/{SPEC['run']}"
out = f"/kaggle/working/{SPEC['run']}"
os.makedirs(out + "/weights", exist_ok=True)
for f in ("results.csv", "args.yaml"):
    shutil.copy2(os.path.join(src, f), out)
for w in ("last.pt", "best.pt", "epoch20.pt"):
    if os.path.exists(os.path.join(src, "weights", w)):
        shutil.copy2(os.path.join(src, "weights", w), out + "/weights")
json.dump({"spec": {k: (len(v) if isinstance(v, list) else v) for k, v in SPEC.items()},
           "minutes": (time.time() - t) / 60}, open(out + "/done.json", "w"))
print("DONE", (time.time() - t) / 60, "min")
'''


def kernel(run):
    s = spec(run)
    d = UP / ("kernels" if USER == "gtkmit2006" else f"kernels_{USER}") / run
    d.mkdir(parents=True, exist_ok=True)
    code = TRAIN.replace("__SPEC__", json.dumps(s))
    # GPU sessions start only for notebook kernels with an explicit machine_shape (script kernels stayed queued)
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": code.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    (d / "train.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/landmine-{run.replace('_', '-')}", "title": f"landmine {run.replace('_', ' ')}",
        "code_file": "train.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{USER}/{BASE_SLUG}", f"{USER}/{EXTRA_SLUG}"] + ([f"{USER}/{SULAND_SLUG}"] if s["suland"] else [])
        + ([f"{USER}/{CP_SLUG}"] if s.get("cp") else []),
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print(run, {k: (len(v) if isinstance(v, list) else v) for k, v in s.items()})


if __name__ == "__main__":
    if sys.argv[1] == "data":
        data()
    else:
        for r in sys.argv[2:]:
            kernel(r)
