#!/usr/bin/env python3
"""Flip-consistency check (no extra model): run the same YOLO on the horizontally mirrored image and
score each original detection by the confidence of its best-matching mirrored detection (IoU >= 0.5
after un-mirroring; 0 if none). Real mines should survive mirroring; texture flukes often do not.

Variants, scored with the unchanged rule A (score used in place of the verifier's cls_p):
  mnv3        MobileNet verifier (paper setting, reference)
  flip        mirrored-image confidence as the check
  flip_mnv3   geometric mean of MobileNet p and the mirrored confidence
Selection-free detectors s0-s2, main split + 20 grouped re-partitions per seed.
Decision rule set in advance: adopt only if flip (or flip_mnv3) beats mnv3 on the re-partitions
(more runs with C < B, no more significantly-worse runs) at matched recall.
Outputs paper_results/analysis/flip_check.{json,md}; flipped detections cached in paper_results/flip/.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "common"), str(ROOT / "src" / "analysis")]
import hardneg_matched as hm  # noqa: E402

PR = ROOT / "paper_results"
R = ROOT / "runs/detect/runs/detect"
DATA = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2")
FLOOR = 0.005
OUT = PR / "flip"


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def flipped_dets(det, split, names):
    """{name: [(box, conf), ...]} from YOLO on the mirrored image, boxes mapped back."""
    out = OUT / f"{Path(det).parents[1].name}_{split}.json"
    if out.exists():
        return jl(out)
    import cv2
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(8)
    yolo = YOLO(str(det))
    res = {}
    for n in names:
        img = cv2.imread(str(DATA / split / "images" / n))
        w = img.shape[1]
        r = yolo.predict(cv2.flip(img, 1), conf=FLOOR, imgsz=640, verbose=False, device="cpu")[0]
        bx = r.boxes.xyxy.cpu().numpy().tolist() if len(r.boxes) else []
        cf = r.boxes.conf.cpu().numpy().tolist() if len(r.boxes) else []
        res[n] = [([w - b[2], b[1], w - b[0], b[3]], c) for b, c in zip(bx, cf)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res), encoding="utf-8")
    return res


def rescore(recs, flip, mode):
    out = copy.deepcopy(recs)
    for r in out:
        f = flip[r["name"]]
        for d in r["dets"]:
            fc = max((c for b, c in f if iou(d["box"], b) >= 0.5), default=0.0)
            d["cls_p"] = fc if mode == "flip" else float(np.sqrt(d["cls_p"] * fc))
    return out


def main():
    res = {"rows": [], "repartition": {}}
    pools = {}
    for k in (0, 1, 2):
        det = R / f"landmine_yolov8s_75ep_s{k}_v2/weights/last.pt"
        val, test = jl(PR / f"stage2_indep/s{k}/raw_preds_val.json"), jl(PR / f"stage2_indep/s{k}/raw_preds_test.json")
        fv = flipped_dets(det, "valid", [r["name"] for r in val])
        ft = flipped_dets(det, "test", [r["name"] for r in test])
        v = {"mnv3": (val, test), "flip": (rescore(val, fv, "flip"), rescore(test, ft, "flip")),
             "flip_mnv3": (rescore(val, fv, "gm"), rescore(test, ft, "gm"))}
        for tag, (a, b) in v.items():
            r, _, _ = hm.main_split(a, b)
            res["rows"].append({"seed": k, "variant": tag, "B": r["B"], "C": r["C"], "dFP": r["dFP"],
                                "ci": r["dFP_ci95"], "tau": r["tau"], "pi": r["pi"], "guard": r["guard"]})
            pools.setdefault(tag, {})[k] = a + b
            print(k, tag, f"dFP {r['dFP']:+.3f} [{r['dFP_ci95'][0]:+.3f}, {r['dFP_ci95'][1]:+.3f}]", flush=True)
    for tag, by_seed in pools.items():
        runs = []
        for k, pool in by_seed.items():
            _, rr = hm.repartitions({k: pool})
            runs += rr
        res["repartition"][tag] = {
            "n": len(runs), "C_fewer": float(np.mean([x["dFP"] < 0 for x in runs])),
            "C_sig_better": float(np.mean([x["ci"][1] < 0 for x in runs])),
            "C_sig_worse": float(np.mean([x["ci"][0] > 0 for x in runs])),
            "median_rel": float(-np.median([x["dFP_rel"] for x in runs])),
            "mean_C_fp": float(np.mean([x["C_fp"] for x in runs])), "mean_B_fp": float(np.mean([x["B_fp"] for x in runs])),
            "mean_dR": float(np.mean([x["dR"] for x in runs])), "C_fp_by_run": [x["C_fp"] for x in runs]}
    base = res["repartition"]["mnv3"]["C_fp_by_run"]
    for tag, r in res["repartition"].items():
        r["C_below_mnv3_C"] = float(np.mean([a < b for a, b in zip(r["C_fp_by_run"], base)]))
    (PR / "analysis" / "flip_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    f = lambda m: f"{m['precision']:.3f} / {m['recall']:.3f} / {m['fp_per_image']:.3f}"
    L = ["# Flip-consistency check (selection-free pipelines, seeds 0-2)", "",
         "| seed | variant | B P/R/FP | C P/R/FP | C-B [CI] | tau | pi | guard |", "|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        L.append(f"| {r['seed']} | {r['variant']} | {f(r['B'])} | {f(r['C'])} | {r['dFP']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | "
                 f"{r['tau']:.2f} | {r['pi']} | {r['guard']} |")
    L += ["", "## 20 grouped re-partitions x 3 seeds", "",
          "| variant | C < B | C sig. better | C sig. worse | median reduction | mean FP B / C | mean dR | C below MobileNet C |",
          "|---|---|---|---|---|---|---|---|"]
    for tag, r in res["repartition"].items():
        L.append(f"| {tag} | {r['C_fewer']:.0%} | {r['C_sig_better']:.0%} | {r['C_sig_worse']:.0%} | {r['median_rel']:.0%} | "
                 f"{r['mean_B_fp']:.3f} / {r['mean_C_fp']:.3f} | {r['mean_dR']:+.4f} | {r['C_below_mnv3_C']:.0%} |")
    (PR / "analysis" / "flip_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-6:]))


if __name__ == "__main__":
    main()
