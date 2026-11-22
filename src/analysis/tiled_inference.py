#!/usr/bin/env python3
"""Tiled inference for small mines: does zooming in recover the recall lost below 16 px?

Proposals = the usual full-frame YOLO pass + four overlapping corner tiles (each 60 % of the
frame's width and height, so neighbouring tiles overlap by 20 %), each tile run at the 640 input
(about 1.7x zoom), boxes mapped back and merged with class-agnostic NMS (IoU 0.5). The verifier
then scores the merged proposals exactly as in two_stage_eval.build_records.

Thresholds are re-selected on the TILED validation records with the same rule-A procedure as
the re-partition test (twostage_repartition.run_one). Compared with the untiled pipeline on the
real test set (overall and mines < 16 px) and, with thresholds frozen, on the simulated-altitude
scales 0.5 and 0.35 (src/analysis/altitude_sim.py), where small mines dominate.
Seeds 0-2 (CPU budget). Records cached under paper_results/tiled/ (gitignored).
Outputs: paper_results/analysis/tiled_inference.{json,md}
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))
import two_stage_eval as ts  # noqa: E402
import twostage_rule_a as ra  # noqa: E402
import twostage_repartition as rp  # noqa: E402
from altitude_sim import DET, CLS, SIM, gt_hits  # noqa: E402

DATA = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2")
TIL = ROOT / "paper_results" / "tiled"
OUT = ROOT / "paper_results" / "analysis"
SEEDS = (0, 1, 2)
FLOOR = 0.01
TILE_FRAC = 0.6


def tiled_proposer(yolo, img, conf, imgsz, device):
    import torch
    from torchvision.ops import nms
    h, w = img.shape[:2]
    boxes, confs = [], []
    res = yolo.predict(img, conf=conf, imgsz=imgsz, verbose=False, device=device)[0]
    if len(res.boxes):
        boxes.append(res.boxes.xyxy.cpu().numpy()); confs.append(res.boxes.conf.cpu().numpy())
    tw, th = int(round(w * TILE_FRAC)), int(round(h * TILE_FRAC))
    for x0 in (0, w - tw):
        for y0 in (0, h - th):
            r = yolo.predict(img[y0:y0 + th, x0:x0 + tw], conf=conf, imgsz=imgsz, verbose=False, device=device)[0]
            if len(r.boxes):
                b = r.boxes.xyxy.cpu().numpy() + np.array([x0, y0, x0, y0], dtype=np.float32)
                boxes.append(b); confs.append(r.boxes.conf.cpu().numpy())
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    b = np.concatenate(boxes); c = np.concatenate(confs)
    keep = nms(torch.from_numpy(b).float(), torch.from_numpy(c).float(), 0.5).numpy()
    return b[keep], c[keep]


def tiled_records(tag, k, images, labels):
    f = TIL / tag / f"s{k}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    import torch
    torch.set_num_threads(8)
    f.parent.mkdir(parents=True, exist_ok=True)
    recs = ts.build_records(str(ROOT / DET[k]), str(ROOT / CLS[k]), images, labels, conf=FLOOR,
                            crop_size=224, device="cpu", proposer=tiled_proposer)
    f.write_text(json.dumps(recs), encoding="utf-8")
    return recs


def small_recall(recs, cfg, sizes, lim=16):
    hit = n = 0
    for r in recs:
        w, h = sizes[r["name"]]
        f = 640 / max(w, h)
        kept = [d for d in r["dets"] if ts.keep(d, cfg["yolo_conf"], cfg.get("cls_thr"), cfg.get("protect_conf", 1.01))]
        for g, hh in zip(r["gt"], gt_hits(r["gt"], kept)):
            if math.sqrt((g[2] - g[0]) * (g[3] - g[1])) * f < lim:
                hit += hh; n += 1
    return hit / n if n else None, n


def main():
    sizes = {p.name: Image.open(p).size for p in (DATA / "test" / "images").iterdir()}
    rows = []
    for k in SEEDS:
        tv = tiled_records("valid", k, DATA / "valid" / "images", DATA / "valid" / "labels")
        tt = tiled_records("test", k, DATA / "test" / "images", DATA / "test" / "labels")
        tiled = rp.run_one(tv, tt, FLOOR)
        cb_t, cc_t = tiled.pop("_cfg_b"), tiled.pop("_cfg_c")
        v0, _, fl = ra.records(k, "val")
        t0, _, _ = ra.records(k, "test")
        plain = rp.run_one(v0, t0, fl)
        cb_p, cc_p = plain.pop("_cfg_b"), plain.pop("_cfg_c")
        row = {"seed": k,
               "plain": {"B": plain["B"], "C": plain["C"], "dFP": plain["dFP"], "dFP_ci95": plain["dFP_ci95"],
                         "C_recall_lt16": small_recall(t0, cc_p, sizes)[0], "B_recall_lt16": small_recall(t0, cb_p, sizes)[0]},
               "tiled": {"B": tiled["B"], "C": tiled["C"], "dFP": tiled["dFP"], "dFP_ci95": tiled["dFP_ci95"],
                         "C_recall_lt16": small_recall(tt, cc_t, sizes)[0], "B_recall_lt16": small_recall(tt, cb_t, sizes)[0]},
               "n_lt16": small_recall(t0, cc_p, sizes)[1], "sim": {}}
        for s in (0.5, 0.35):
            d = SIM / f"{s:.2f}"
            ts_recs = tiled_records(f"sim_{s:.2f}", k, d / "images", d / "labels")
            ps_recs = json.loads((d / f"s{k}.json").read_text(encoding="utf-8"))
            row["sim"][str(s)] = {}
            for name, recs, cc, cb in (("plain", ps_recs, cc_p, cb_p), ("tiled", ts_recs, cc_t, cb_t)):
                C = ts.evaluate(recs, cc["yolo_conf"], cc.get("cls_thr"), cc.get("protect_conf", 1.01))
                B = ts.evaluate(recs, cb["yolo_conf"])
                row["sim"][str(s)][name] = {"C_recall": C["recall"], "C_fp": C["fp_per_image"],
                                            "B_recall": B["recall"], "B_fp": B["fp_per_image"]}
        rows.append(row)
        print(json.dumps({"seed": k, "plain_C": row["plain"]["C"]["recall"], "tiled_C": row["tiled"]["C"]["recall"],
                          "plain_lt16": row["plain"]["C_recall_lt16"], "tiled_lt16": row["tiled"]["C_recall_lt16"],
                          "plain_fp": row["plain"]["C"]["fp_per_image"], "tiled_fp": row["tiled"]["C"]["fp_per_image"]}),
              flush=True)
    res = {"script": "src/analysis/tiled_inference.py", "tile_frac": TILE_FRAC, "seeds": list(SEEDS), "rows": rows}
    (OUT / "tiled_inference.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Tiled inference (full frame + 4 overlapping tiles), thresholds re-selected on tiled validation", "",
         "| seed | C recall plain / tiled | C recall <16 px plain / tiled | C FP/img plain / tiled | dFP C-B plain / tiled |",
         "|---|---|---|---|---|"]
    for r in rows:
        p, t = r["plain"], r["tiled"]
        L.append(f"| {r['seed']} | {p['C']['recall']:.3f} / {t['C']['recall']:.3f} | {p['C_recall_lt16']:.2f} / "
                 f"{t['C_recall_lt16']:.2f} (n={r['n_lt16']}) | {p['C']['fp_per_image']:.3f} / {t['C']['fp_per_image']:.3f} | "
                 f"{p['dFP']:+.3f} / {t['dFP']:+.3f} |")
    L += ["", "| seed | scale | C recall plain / tiled | C FP/img plain / tiled |", "|---|---|---|---|"]
    for r in rows:
        for s, v in r["sim"].items():
            L.append(f"| {r['seed']} | {s} | {v['plain']['C_recall']:.3f} / {v['tiled']['C_recall']:.3f} | "
                     f"{v['plain']['C_fp']:.3f} / {v['tiled']['C_fp']:.3f} |")
    (OUT / "tiled_inference.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
