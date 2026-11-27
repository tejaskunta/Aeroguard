#!/usr/bin/env python3
"""Single-stage raw predictions for v3 (conf 0.001, imgsz 640, NMS IoU 0.7, max_det 300; the same
settings and record builder as the paper's phase3_eval.predict_records).

    python src/v3/dump.py base_s0 R_s0 ...           # val (both checkpoints) + v2 test + dev halves
Sets: v2_valid, v2_test, grass_dev, suland_iid_dev, suland_ood_dev. Sealed halves are NOT available here;
only src/v3/score_sealed.py reads them, once, after the freeze.
Checkpoint (v2 rule, applied identically to every arm): best.pt vs last.pt, the lower val FP/img at the
val 0.95-recall threshold (ties -> last.pt); checkpoints that cannot reach 0.95 on val lose.
Cache: paper_results/v3/preds/<model>/<ckpt>_<set>.json ; choice in paper_results/v3/preds/<model>/ckpt.json
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import protocol as P  # noqa: E402

R = C.ROOT / "runs" / "detect" / "runs" / "detect"
PRED = C.V3 / "preds"


def run_dir(model):
    """Model name -> training run folder. Track is part of the name (no suffix = PC RTX 4070; _t4 = Kaggle T4)."""
    arm, k = model.rsplit("_s", 1)
    t4 = k.endswith("_t4")
    k = k.replace("_t4", "")
    name = {"base": f"landmine_yolov8s_75ep_s{k}_v2" if not t4 else f"det_r2_base_s{k}_kaggle",
            "R": f"det_r2_hnrep_s{k}" + ("_kaggle" if t4 else ""),
            "hnbg": f"det_r2_hnbg_s{k}_kaggle",
            "N": f"det_v3_N_s{k}" + ("_kaggle" if t4 else ""),
            "C": f"det_r2_cp_s{k}_kaggle",
            "S": f"det_r2_sul3_s{k}_kaggle" if t4 else f"det_v3_S_s{k}",    # ladder row 1: v2 + SULAND train, YOLOv8s
            "SP": f"det_r2_sp3_s{k}_kaggle" if t4 else f"det_v3_SP_s{k}"}[arm]  # row 2: same data, YOLOv8s-P2   # scripts/kaggle/queue.sh copies runs to det_r2_<run>_kaggle
    return R / name


def set_items(name):
    """(image paths, label paths, names) for a non-sealed evaluation set."""
    if name in ("v2_valid", "v2_test"):
        d = C.V2 / name[3:]
        ims = C.images(d / "images")
        return ims, [d / "labels" / (p.stem + ".txt") for p in ims]
    fam, half = name.rsplit("_", 1)
    assert half == "dev", "sealed sets are read only by score_sealed.py"
    s = {"grass": ("grass_rumex", "grass_cofly"), "suland_iid": ("suland_test_iid",), "suland_ood": ("suland_test_ood",)}[fam]
    rows = [r for r in csv.DictReader(open(C.V3 / "sealed_manifest.csv", encoding="utf-8"))
            if r["set"] in s and r["half"] == "dev"]
    ims, labs = [], []
    for r in rows:
        if r["set"].startswith("suland"):
            base = C.SULAND / r["set"][len("suland_"):]
        else:
            base = C.EG / r["set"][len("grass_"):]
        ims.append(base / "images" / r["image"])
        labs.append(base / "labels" / (Path(r["image"]).stem + ".txt"))
    return ims, labs


def predict(weights, ims, labs):
    from ultralytics import YOLO
    sys.path.insert(0, str(C.ROOT / "src" / "evaluation"))
    from phase3_eval import predict_records
    yolo = YOLO(str(weights))
    recs = predict_records(yolo, ims, labs, [p.name for p in ims])
    for r, p in zip(recs, ims):            # names must be unique across rumex/cofly/suland: keep the file name
        r["name"] = p.name
    return recs


def get(model, ckpt, setname):
    out = PRED / model / f"{ckpt}_{setname}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    w = run_dir(model) / "weights" / f"{ckpt}.pt"
    assert w.exists(), f"missing weights {w}"
    ims, labs = set_items(setname)
    recs = predict(w, ims, labs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(recs), encoding="utf-8")
    return recs


def choose_ckpt(model):
    f = PRED / model / "ckpt.json"
    if f.exists():
        return json.loads(f.read_text())["ckpt"]
    res = {}
    for ck in ("best", "last"):
        val = get(model, ck, "v2_valid")
        t = P.thr95(val)
        res[ck] = {"thr95": t, "val": P.point(val, t) if t is not None else None}
    score = lambda ck: res[ck]["val"]["fp_per_image"] if res[ck]["thr95"] is not None else float("inf")
    ck = "best" if score("best") < score("last") else "last"
    (PRED / model / "ckpt.json").write_text(json.dumps({"ckpt": ck, "candidates": res}, indent=1))
    return ck


def dump_all(model):
    ck = choose_ckpt(model)
    for s in ("v2_test", "grass_dev", "suland_iid_dev", "suland_ood_dev"):
        get(model, ck, s)
    return ck


if __name__ == "__main__":
    import torch
    torch.set_num_threads(6)
    for m in sys.argv[1:]:
        print(m, "checkpoint", dump_all(m), flush=True)
