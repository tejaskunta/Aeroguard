#!/usr/bin/env python3
"""Exploratory, DEV halves only (no sealed image is read): does test-time augmentation help S?
TTA = Ultralytics `augment=True` with its fixed defaults (scales 1 / 0.83 / 0.67, left-right flip, merged
by NMS); every other setting identical to the frozen pipeline (conf 0.001, NMS IoU 0.7, max_det 300, 640 px,
frozen checkpoint from frozen.json). No knob is tuned. Seed-paired TTA - plain on the same images.

    python src/v3/tta_dev.py   -> paper_results/v3/tta_dev.{json,md}
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import dump as D  # noqa: E402
import map_eval as M  # noqa: E402
import protocol as P  # noqa: E402

sys.path.insert(0, str(C.ROOT / "src" / "evaluation"))
import phase3_eval as E  # noqa: E402

OUT = C.V3 / "tta_preds"
SETS = ("v2_valid", "grass_dev", "suland_iid_dev", "suland_ood_dev")
MODELS = [f"S_s{k}" for k in range(3)] + [f"base_s{k}" for k in range(3)]


def predict_tta(weights, ims, labs):
    from ultralytics import YOLO
    yolo = YOLO(str(weights))
    recs = []
    for p, lp in zip(ims, labs):
        res = yolo.predict(str(p), conf=0.001, imgsz=640, iou=0.7, max_det=300, augment=True, verbose=False)[0]
        h, w = res.orig_shape
        gt = E.ts._read_gt(str(lp), w, h)
        b = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
        c = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.zeros(0)
        recs.append({"name": p.name, "gt": gt,
                     "dets": [{"box": [float(v) for v in bb], "conf": float(cc)} for bb, cc in zip(b, c)]})
    return recs


def get_tta(m, fz, s):
    f = OUT / m / f"{s}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    ims, labs = D.set_items(s)
    recs = predict_tta(fz["models"][m]["weights"], ims, labs)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(recs), encoding="utf-8")
    return recs


def main():
    fz = json.loads((C.V3 / "frozen.json").read_text(encoding="utf-8"))
    res = {"note": "exploratory, dev halves only, Ultralytics augment=True defaults", "models": {}}
    for m in MODELS:
        ck = fz["models"][m]["ckpt"]
        row = {}
        plain = {s: D.get(m, ck, s) for s in SETS}
        tta = {s: get_tta(m, fz, s) for s in SETS}
        t_p, t_t = P.thr95(plain["v2_valid"]), P.thr95(tta["v2_valid"])
        row["thr95"] = {"plain": t_p, "tta": t_t}
        for s in SETS[1:]:
            row[s] = {"plain": {"map": M.map_of(plain[s]), "pt": P.point(plain[s], t_p)},
                      "tta": {"map": M.map_of(tta[s]), "pt": P.point(tta[s], t_t) if t_t is not None else None}}
        res["models"][m] = row
        print(m, "done", flush=True)
    res["diff"] = {}
    for arm in ("S", "base"):
        d = {}
        for s in ("suland_iid_dev", "suland_ood_dev"):
            for key in ("map50", "map50_95"):
                d[f"{s}_{key}"] = P.across([res["models"][f"{arm}_s{k}"][s]["tta"]["map"][key]
                                            - res["models"][f"{arm}_s{k}"][s]["plain"]["map"][key] for k in range(3)])
            for key in ("recall", "fp_per_image"):
                d[f"{s}_{key}"] = P.across([res["models"][f"{arm}_s{k}"][s]["tta"]["pt"][key]
                                            - res["models"][f"{arm}_s{k}"][s]["plain"]["pt"][key] for k in range(3)])
        d["grass_dev_fp_per_image"] = P.across([res["models"][f"{arm}_s{k}"]["grass_dev"]["tta"]["pt"]["fp_per_image"]
                                                - res["models"][f"{arm}_s{k}"]["grass_dev"]["plain"]["pt"]["fp_per_image"]
                                                for k in range(3)])
        res["diff"][arm] = d
    (C.V3 / "tta_dev.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    fd = lambda c: f"{c['mean']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]"
    L = ["# TTA on the dev halves (exploratory; sealed untouched)", "",
         "Ultralytics augment=True defaults; per-seed points then TTA - plain across seeds 0-2 (95% t-CI).", "",
         "| model | set | mAP50 plain -> TTA | mAP50-95 plain -> TTA | FP/img @thr95 plain -> TTA | recall plain -> TTA |",
         "|---|---|---|---|---|---|"]
    for m, r in res["models"].items():
        for s in SETS[1:]:
            a, b = r[s]["plain"], r[s]["tta"]
            mp = lambda x, k: "-" if x["map"] is None else f"{x['map'][k]:.3f}"
            pt = lambda x, k: "-" if x["pt"] is None or x["pt"][k] is None else f"{x['pt'][k]:.3f}"
            L.append(f"| {m} | {s} | {mp(a,'map50')} -> {mp(b,'map50')} | {mp(a,'map50_95')} -> {mp(b,'map50_95')} | "
                     f"{pt(a,'fp_per_image')} -> {pt(b,'fp_per_image')} | {pt(a,'recall')} -> {pt(b,'recall')} |")
    L += ["", "| arm | quantity | TTA - plain [t-CI] |", "|---|---|---|"]
    for arm, d in res["diff"].items():
        for k, c in d.items():
            L.append(f"| {arm} | {k} | {fd(c)} |")
    (C.V3 / "tta_dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    import torch
    torch.set_num_threads(16)
    main()
