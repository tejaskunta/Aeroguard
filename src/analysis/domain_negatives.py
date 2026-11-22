#!/usr/bin/env python3
"""More (mine-free) data for the verifier: does adding negatives from new terrain fix the
false alarms that unseen ground causes?

On public mine-free drone imagery (src/analysis/empty_ground.py) the verifier accepts round,
mine-like objects it never saw as negatives (dandelion heads, round stones and leaves). Here
each public set is split in two by location/time:
  RumexDrone : A = Halden*, Wallenwil, Taenikon flights; B = Herrenpuent, Mythen, Eppenberg,
               Lengwil (other sites).
  CoFly-WeedDB: A = first half of the frames, B = second half (one field; halves in time).
Every detector proposal (s >= 0.02) on the A halves is a false positive by construction; its
crop (same geometry as training: square, 20 % context, 224 px) is added to that seed's verifier
TRAIN negatives. The verifier is then re-trained with the selection-free recipe (fixed 30
epochs, final weights) and compared with the selection-free verifier of the same seed:
  * on our val/test (rule A re-selected on val, as in indep_pipelines.py): does recall or the
    two-stage advantage change?
  * on the held-out B halves with thresholds frozen from our validation: FP/img.

    python src/analysis/domain_negatives.py build --seeds 0,1,2,3,4
    (train: scripts/run_domain_neg.sh)
    python src/analysis/domain_negatives.py eval --seeds 0,1,2,3,4
Outputs: paper_results/analysis/domain_negatives.{json,md}; crops/records under
paper_results/domain_neg/ (gitignored).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))
import two_stage_eval as ts  # noqa: E402
import twostage_repartition as rp  # noqa: E402
import indep_pipelines as ip  # noqa: E402

EG = ROOT / "paper_results" / "empty_ground"
DN = ROOT / "paper_results" / "domain_neg"
OUT = ROOT / "paper_results" / "analysis"
R = "runs/detect/runs/detect"
DET_LAST = {k: f"{R}/landmine_yolov8s_75ep_s{k}_v2/weights/last.pt" for k in range(5)}
IND = ROOT / "paper_results" / "stage2_indep"
CROPS = {0: ROOT / "paper_results/stage2/crops", 1: IND / "s1/crops", 2: IND / "s2/crops",
         3: ROOT / "paper_results/stage2/s2_ratio1_s3/crops", 4: ROOT / "paper_results/stage2/s2_ratio1_s4/crops"}
MINE_CONF = 0.02
RUMEX_A = ("HaldenSued", "HaldenNord", "Wallenwil", "TaenikonWiese")


def halves(ds):
    names = sorted(os.listdir(EG / ds / "images"))
    if ds == "rumex":
        a = [n for n in names if n.split("_")[1] in RUMEX_A]
    else:
        a = names[: len(names) // 2]
    b = [n for n in names if n not in set(a)]
    return a, b


def crop(img, box, pad=0.2, size=224):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return cv2.resize(img[b:d, a:c], (size, size))


def link_tree(src: Path, dst: Path):
    for split in ("train", "valid"):
        for lab in ("pos", "neg"):
            (dst / split / lab).mkdir(parents=True, exist_ok=True)
            for p in (src / split / lab).glob("*.jpg"):
                q = dst / split / lab / p.name
                if not q.exists():
                    try:
                        os.link(p, q)
                    except OSError:
                        import shutil
                        shutil.copy2(p, q)


def build(seeds):
    from ultralytics import YOLO
    for k in seeds:
        dst = DN / f"s{k}" / "crops"
        if (dst / "domain_done.json").exists():
            continue
        link_tree(CROPS[k], dst)
        yolo = YOLO(str(ROOT / DET_LAST[k]))
        n = {}
        for ds in ("rumex", "cofly"):
            a, _ = halves(ds)
            n[ds] = 0
            for name in a:
                img = cv2.imread(str(EG / ds / "images" / name))
                res = yolo.predict(img, conf=MINE_CONF, imgsz=640, verbose=False)[0]
                for i, bx in enumerate(res.boxes.xyxy.cpu().numpy() if len(res.boxes) else []):
                    cv2.imwrite(str(dst / "train" / "neg" / f"dom_{ds}_{Path(name).stem}_{i}.jpg"), crop(img, bx))
                    n[ds] += 1
        (dst / "domain_done.json").write_text(json.dumps({"seed": k, "domain_negatives": n,
                                                          "rumex_A_sites": RUMEX_A}), encoding="utf-8")
        print("seed", k, "domain negatives", n, flush=True)


def records(det, cls, ds, names, tag):
    f = DN / "records" / f"{tag}_{ds}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    f.parent.mkdir(parents=True, exist_ok=True)
    r = ts.build_records(str(det), str(cls), EG / ds / "images", EG / ds / "labels", conf=0.005,
                         crop_size=224, names=names)
    f.write_text(json.dumps(r), encoding="utf-8")
    return r


def our_records(k, cls, tag):
    f = DN / "records" / f"{tag}_ours.json"
    if f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        return d["val"], d["test"]
    data = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2")
    v = ts.build_records(str(ROOT / DET_LAST[k]), str(cls), data / "valid" / "images", data / "valid" / "labels",
                         conf=0.005, crop_size=224)
    t = ts.build_records(str(ROOT / DET_LAST[k]), str(cls), data / "test" / "images", data / "test" / "labels",
                         conf=0.005, crop_size=224)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"val": v, "test": t}), encoding="utf-8")
    return v, t


def fp_img(recs, cfg):
    return float(np.mean([sum(ts.keep(d, cfg["yolo_conf"], cfg.get("cls_thr"), cfg.get("protect_conf", 1.01))
                              for d in r["dets"]) for r in recs]))


def evaluate(seeds):
    rows = []
    for k in seeds:
        new_cls = DN / f"s{k}" / "cls" / "best.pt"
        if not new_cls.exists():
            continue
        row = {"seed": k}
        for tag, cls in (("base", IND / f"s{k}" / "cls" / "best.pt"), ("domain", new_cls)):
            if tag == "base":
                v, t = ip.recs(k)
            else:
                v, t = our_records(k, cls, f"s{k}_domain")
            r = rp.run_one(v, t, ip.FLOOR)
            cb, cc = r.pop("_cfg_b"), r.pop("_cfg_c")
            out = {"C": r["C"], "B": r["B"], "dFP": r["dFP"], "dFP_ci95": r["dFP_ci95"], "tau": r["tau"],
                   "pi": r["pi"], "guard": r["guard"]}
            for ds in ("rumex", "cofly"):
                _, b = halves(ds)
                rec = records(ROOT / DET_LAST[k], cls, ds, b, f"s{k}_{tag}")
                out[f"{ds}_B_fp"] = fp_img(rec, cb)
                out[f"{ds}_C_fp"] = fp_img(rec, cc)
            row[tag] = out
        rows.append(row)
        print(json.dumps({"seed": k, **{t: {x: row[t][x] for x in ("dFP", "rumex_C_fp", "cofly_C_fp")} |
                                         {"C_recall": row[t]["C"]["recall"]} for t in ("base", "domain")}}), flush=True)
    res = {"script": "src/analysis/domain_negatives.py", "rows": rows,
           "split": {"rumex_A_sites": RUMEX_A, "cofly": "first half of frames = A"},
           "n_B": {ds: len(halves(ds)[1]) for ds in ("rumex", "cofly")}}
    (OUT / "domain_negatives.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Verifier re-trained with mine-free negatives from new terrain (A halves); tested on B halves", "",
         "| seed | our test: C recall base / +domain | C-B dFP base / +domain | Rumex-B C FP/img base / +domain | "
         "CoFly-B C FP/img base / +domain |", "|---|---|---|---|---|"]
    for r in rows:
        b, d = r["base"], r["domain"]
        L.append(f"| {r['seed']} | {b['C']['recall']:.3f} / {d['C']['recall']:.3f} | {b['dFP']:+.3f} / {d['dFP']:+.3f} | "
                 f"{b['rumex_C_fp']:.3f} / {d['rumex_C_fp']:.3f} | {b['cofly_C_fp']:.3f} / {d['cofly_C_fp']:.3f} |")
    (OUT / "domain_negatives.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval"])
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    build(seeds) if a.cmd == "build" else evaluate(seeds)
