#!/usr/bin/env python3
"""Does the two-stage advantage survive the image degradations a drone link produces?

Each test image is degraded four ways: motion blur (9-px horizontal kernel), heavy JPEG
compression (quality 30, as on a low-bandwidth video link), under-exposure (pixel values
x 0.5) and sensor noise (Gaussian, sigma 10 grey levels). Each seed's evaluated detector +
verifier (main-text Table III) runs on CPU, and arms B and C are scored with thresholds
FROZEN from the clean validation set. Reported: recall and FP/img of B and C, and the
paired image-bootstrap 95% interval of C-B in FP/img, per seed and degradation.

Images: paper_results/corruption/<name>/ (gitignored).
Outputs: paper_results/analysis/corruption_robustness.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))
import two_stage_eval as ts  # noqa: E402
from altitude_sim import DATA, DET, CLS, DUMP_CONF  # noqa: E402

CORR = ROOT / "paper_results" / "corruption"
OUT = ROOT / "paper_results" / "analysis"
N_BOOT, BOOT_SEED = 1000, 0


def degrade(img, name, rng):
    if name == "motion_blur":
        k = np.zeros((9, 9), np.float32)
        k[4, :] = 1.0 / 9
        return cv2.filter2D(img, -1, k)
    if name == "jpeg_q30":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 30])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if name == "under_exposed":
        return (img.astype(np.float32) * 0.5).clip(0, 255).astype(np.uint8)
    if name == "noise_s10":
        return (img.astype(np.float32) + rng.normal(0, 10, img.shape)).clip(0, 255).astype(np.uint8)
    raise ValueError(name)


NAMES = ["motion_blur", "jpeg_q30", "under_exposed", "noise_s10"]


def make(name):
    d = CORR / name
    if (d / "done").exists():
        return d
    (d / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for p in sorted((DATA / "images").iterdir()):
        img = cv2.imread(str(p))
        cv2.imwrite(str(d / "images" / p.name), degrade(img, name, rng), [cv2.IMWRITE_JPEG_QUALITY, 98])
    (d / "done").write_text("ok")
    return d


def records(name, k):
    d = make(name)
    f = d / f"s{k}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    import torch
    torch.set_num_threads(8)
    recs = ts.build_records(str(ROOT / DET[k]), str(ROOT / CLS[k]), d / "images", DATA / "labels",
                            conf=DUMP_CONF, crop_size=224, device="cpu")
    f.write_text(json.dumps(recs), encoding="utf-8")
    return recs


def main():
    ra = json.loads((OUT / "twostage_rule_a.json").read_text(encoding="utf-8"))
    cfg = {s["seed"]: {a: s["rule_a"]["test_arms"][a]["cfg"] for a in ("B", "C")} for s in ra["seeds"]}
    rows = []
    for name in NAMES:
        for k in range(5):
            recs = records(name, k)
            cb, cc = cfg[k]["B"], cfg[k]["C"]
            mb = ts.evaluate(recs, cb["yolo_conf"])
            mc = ts.evaluate(recs, cc["yolo_conf"], cc.get("cls_thr"), cc.get("protect_conf", 1.01))
            # paired_bootstrap_diff returns A - B: pass C first so the interval is C - B
            pb = ts.paired_bootstrap_diff(recs, {"yolo_conf": cc["yolo_conf"], "cls_thr": cc.get("cls_thr"),
                                                 "protect_conf": cc.get("protect_conf", 1.01)},
                                          {"yolo_conf": cb["yolo_conf"]}, n_boot=N_BOOT, seed=BOOT_SEED)
            rows.append({"corruption": name, "seed": k, "B": {x: mb[x] for x in ("recall", "fp_per_image", "precision")},
                         "C": {x: mc[x] for x in ("recall", "fp_per_image", "precision")},
                         "dFP": mc["fp_per_image"] - mb["fp_per_image"], "paired": pb})
            print(name, k, round(mb["recall"], 3), round(mc["recall"], 3), round(mb["fp_per_image"], 3),
                  round(mc["fp_per_image"], 3), flush=True)
    summary = {}
    for name in NAMES:
        rs = [r for r in rows if r["corruption"] == name]
        summary[name] = {"C_fewer_fp_seeds": sum(r["dFP"] < 0 for r in rs),
                         "C_fewer_fp_ci_excl_zero": sum(r["paired"]["fp_per_image"]["ci95"][1] < 0 for r in rs),
                         "C_more_fp_ci_excl_zero": sum(r["paired"]["fp_per_image"]["ci95"][0] > 0 for r in rs),
                         "mean_recall_B": float(np.mean([r["B"]["recall"] for r in rs])),
                         "mean_recall_C": float(np.mean([r["C"]["recall"] for r in rs])),
                         "mean_fp_B": float(np.mean([r["B"]["fp_per_image"] for r in rs])),
                         "mean_fp_C": float(np.mean([r["C"]["fp_per_image"] for r in rs]))}
    res = {"script": "src/analysis/corruption_robustness.py", "rows": rows, "summary": summary}
    (OUT / "corruption_robustness.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Degraded images, thresholds frozen from clean validation (5 seeds)", "",
         "| degradation | C fewer FP (seeds) | CI<0 | CI>0 | recall B | recall C | FP/img B | FP/img C |", "|---|---|---|---|---|---|---|---|"]
    for name, v in summary.items():
        L.append(f"| {name} | {v['C_fewer_fp_seeds']}/5 | {v['C_fewer_fp_ci_excl_zero']} | {v['C_more_fp_ci_excl_zero']} | {v['mean_recall_B']:.3f} | {v['mean_recall_C']:.3f} | "
                 f"{v['mean_fp_B']:.3f} | {v['mean_fp_C']:.3f} |")
    (OUT / "corruption_robustness.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
