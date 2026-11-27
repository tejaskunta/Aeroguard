#!/usr/bin/env python3
"""Descriptive (NOT pre-registered) standard detection metrics for comparability with other papers:
mAP@50 and mAP@50:95 on the FULL SULAND test_iid (392) and test_ood (691) sets = dev half + sealed half.

Uses only predictions already cached by the frozen pipeline (conf 0.001, NMS IoU 0.7, max_det 300, imgsz 640;
dump.py for dev halves, score_sealed.py for sealed halves) -> no image is read again, no model is re-run.
AP: all detections sorted by confidence, greedy one-to-one matching per image at each IoU threshold,
101-point interpolated precision envelope (as Ultralytics / COCO). Validated against `YOLO.val` on one model
(--check) before use.

    python src/v3/map_eval.py [--check]  -> paper_results/v3/map_suland.{json,md}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import dump as D  # noqa: E402
import protocol as P  # noqa: E402

IOUS = np.linspace(0.5, 0.95, 10)
ROWS = {"base": "base YOLOv8s", "S": "+ SULAND training (S)", "SP": "+ P2 head (SP)", "N": "hard negatives (N)",
        "R": "repeat hard images (R)", "C": "copy-paste (C)"}


def iou_mat(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    ar = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    br = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (ar[:, None] + br[None, :] - inter + 1e-12)


def ap_curve(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapz(np.interp(x, mrec, mpre), x))


def map_of(recs):
    confs, tps, n_gt = [], [], 0
    for r in recs:
        g = r["gt"]
        n_gt += len(g)
        if not r["dets"]:
            continue
        order = np.argsort([-d["conf"] for d in r["dets"]], kind="stable")
        dets = [r["dets"][i] for i in order]
        M = iou_mat([d["box"] for d in dets], g) if g else np.zeros((len(dets), 0))
        tp = np.zeros((len(dets), len(IOUS)), bool)
        for j, thr in enumerate(IOUS):
            taken = np.zeros(len(g), bool)
            for i in range(len(dets)):
                if not len(g):
                    break
                cand = np.where((M[i] >= thr) & ~taken)[0]
                if len(cand):
                    k = cand[np.argmax(M[i, cand])]
                    taken[k] = True
                    tp[i, j] = True
        confs += [d["conf"] for d in dets]
        tps.append(tp)
    if not n_gt:
        return None
    tp = np.concatenate(tps) if tps else np.zeros((0, len(IOUS)), bool)
    o = np.argsort(-np.asarray(confs), kind="stable")
    tp = tp[o]
    ctp, cfp = np.cumsum(tp, 0), np.cumsum(~tp, 0)
    aps = [ap_curve(ctp[:, j] / n_gt, ctp[:, j] / np.maximum(ctp[:, j] + cfp[:, j], 1e-12)) for j in range(len(IOUS))]
    return {"map50": aps[0], "map50_95": float(np.mean(aps)), "n_gt": n_gt}


def full_set(m, fz, fam):
    dev = D.get(m, fz["models"][m]["ckpt"], f"{fam}_dev")
    sealed = json.loads((C.V3 / "sealed_preds" / m / f"{fam}.json").read_text(encoding="utf-8"))
    names = [r["name"] for r in dev + sealed]
    assert len(set(names)) == len(names)
    return dev + sealed


def check(fz):
    """Our AP vs Ultralytics YOLO.val on base_s0 / S_s0, full SULAND test_iid (same weights, same settings)."""
    from ultralytics import YOLO
    import tempfile
    out = {}
    for m in ("base_s0", "S_s0"):
        recs = full_set(m, fz, "suland_iid")
        ours = map_of(recs)
        with tempfile.TemporaryDirectory() as td:
            y = Path(td) / "d.yaml"
            y.write_text(f"path: {C.SULAND.as_posix()}\ntrain: train/images\nval: test_iid/images\nnames:\n  0: landmine\n")
            r = YOLO(fz["models"][m]["weights"]).val(data=str(y), split="val", conf=0.001, iou=0.7, max_det=300,
                                                     imgsz=640, device="cpu", plots=False, verbose=False,
                                                     project=td, name="v")
        out[m] = {"ours": ours, "ultralytics": {"map50": float(r.box.map50), "map50_95": float(r.box.map)}}
        print(m, out[m], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    fz = json.loads((C.V3 / "frozen.json").read_text(encoding="utf-8"))
    res = {"note": "descriptive, not pre-registered; full SULAND test = dev + sealed halves; cached predictions only",
           "check": check(fz) if a.check else None, "models": {}, "rows": {}}
    for m in fz["models"]:
        res["models"][m] = {fam: map_of(full_set(m, fz, fam)) for fam in ("suland_iid", "suland_ood")}
    for tr, suf in (("PC", ""), ("T4", "_t4")):
        for arm in ROWS:
            ks = 5 if arm in ("base", "R", "N") and tr == "PC" else 3
            ms = [f"{arm}_s{k}{suf}" for k in range(ks) if f"{arm}_s{k}{suf}" in res["models"]]
            if arm == "C":
                ms = [f"C_s{k}" for k in range(3)] if tr == "T4" else []
            if not ms:
                continue
            row = {"models": ms}
            for fam in ("suland_iid", "suland_ood"):
                for key in ("map50", "map50_95"):
                    row[f"{fam}_{key}"] = P.across([res["models"][m][fam][key] for m in ms])
            res["rows"][f"{tr}:{arm}"] = row
    for tr, suf in (("PC", ""), ("T4", "_t4")):           # seed-paired S - base, SP - base, SP - S (seeds 0-2)
        for hi, lo in (("S", "base"), ("SP", "base"), ("SP", "S")):
            d = {}
            for fam in ("suland_iid", "suland_ood"):
                for key in ("map50", "map50_95"):
                    d[f"{fam}_{key}"] = P.across([res["models"][f"{hi}_s{k}{suf}"][fam][key]
                                                  - res["models"][f"{lo}_s{k}{suf}"][fam][key] for k in range(3)])
            res["rows"][f"{tr}:{hi}-{lo}"] = d
    (C.V3 / "map_suland.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    f = lambda c: f"{c['mean']:.3f}" if c["ci"][0] is None else f"{c['mean']:.3f} ± {(c['ci'][1] - c['ci'][0]) / 2:.3f}"
    fd = lambda c: f"{c['mean']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]"
    L = ["# mAP on the full SULAND test sets (descriptive, not pre-registered)", "",
         "Full test_iid (392 images) and test_ood (691 images) = dev + sealed halves, cached frozen predictions "
         "(conf 0.001, NMS 0.7, max_det 300, 640 px); mean over seeds ± 95% t half-width.", ""]
    if res["check"]:
        L += ["Implementation check vs Ultralytics `val` (SULAND test_iid): " + "; ".join(
            f"{m} mAP50 {v['ours']['map50']:.4f} vs {v['ultralytics']['map50']:.4f}, mAP50-95 {v['ours']['map50_95']:.4f}"
            f" vs {v['ultralytics']['map50_95']:.4f}" for m, v in res["check"].items()), ""]
    L += ["| track | row | seeds | IID mAP50 | IID mAP50-95 | OOD mAP50 | OOD mAP50-95 |", "|---|---|---|---|---|---|---|"]
    for k, r in res["rows"].items():
        if "-" in k.split(":")[1]:
            continue
        tr, arm = k.split(":")
        L.append(f"| {tr} | {ROWS[arm]} | {len(r['models'])} | {f(r['suland_iid_map50'])} | {f(r['suland_iid_map50_95'])} | "
                 f"{f(r['suland_ood_map50'])} | {f(r['suland_ood_map50_95'])} |")
    L += ["", "Seed-paired differences (seeds 0-2, 95% t-CI):", "",
          "| track | difference | IID mAP50 | IID mAP50-95 | OOD mAP50 | OOD mAP50-95 |", "|---|---|---|---|---|---|"]
    for k, r in res["rows"].items():
        if "-" not in k.split(":")[1]:
            continue
        tr, nm = k.split(":")
        L.append(f"| {tr} | {nm} | {fd(r['suland_iid_map50'])} | {fd(r['suland_iid_map50_95'])} | "
                 f"{fd(r['suland_ood_map50'])} | {fd(r['suland_ood_map50_95'])} |")
    (C.V3 / "map_suland.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
