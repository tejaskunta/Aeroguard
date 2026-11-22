#!/usr/bin/env python3
"""False alarms on mine-free ground from public drone imagery (no landmines in any image).

The audited test split has only five mine-free images, so the false-alarm rate on clean ground,
the normal survey regime, is otherwise unmeasured. Here every evaluated pipeline (main-text
Table III, 5 seeds) runs on two CC BY 4.0 drone datasets fetched by scripts/fetch_empty_ground.py:
RumexDrone (grassland, ~12 m) and CoFly-WeedDB (bare soil with seedlings, 5 m). Thresholds are
FROZEN from our validation set (no tuning on these images). Every kept box is a false alarm.

Reported per dataset and seed: FP/img and the share of images with at least one alarm, for
single-stage B and two-stage C, and the paired image-bootstrap 95 % interval of C-B in FP/img.
Caveat: these are other sensors, sites and ground resolutions (domain shift).
Outputs: paper_results/analysis/empty_ground.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))
import two_stage_eval as ts  # noqa: E402
from altitude_sim import DET, CLS  # noqa: E402

EG = ROOT / "paper_results" / "empty_ground"
OUT = ROOT / "paper_results" / "analysis"
DATASETS = ("rumex", "cofly")
N_BOOT, BOOT_SEED = 2000, 42


def recs(ds, k, floor):
    f = EG / ds / f"s{k}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    import torch
    torch.set_num_threads(8)
    r = ts.build_records(str(ROOT / DET[k]), str(ROOT / CLS[k]), EG / ds / "images", EG / ds / "labels",
                         conf=floor, crop_size=224, device="cpu")
    f.write_text(json.dumps(r), encoding="utf-8")
    return r


def per_image_fp(records, cfg):
    return np.array([sum(ts.keep(d, cfg["yolo_conf"], cfg.get("cls_thr"), cfg.get("protect_conf", 1.01))
                         for d in r["dets"]) for r in records], float)


def main():
    ra = json.loads((OUT / "twostage_rule_a.json").read_text(encoding="utf-8"))
    cfgs = {s["seed"]: {a: s["rule_a"]["test_arms"][a]["cfg"] for a in ("B", "C")} for s in ra["seeds"]}
    rows = []
    for ds in DATASETS:
        if not (EG / ds / "images").is_dir():
            continue
        for k in range(5):
            floor = min(cfgs[k]["B"]["yolo_conf"], cfgs[k]["C"]["yolo_conf"])
            r = recs(ds, k, floor)
            fb, fc = per_image_fp(r, cfgs[k]["B"]), per_image_fp(r, cfgs[k]["C"])
            rng = np.random.default_rng(BOOT_SEED)
            idx = rng.integers(0, len(r), size=(N_BOOT, len(r)))
            d = (fc[idx] - fb[idx]).mean(1)
            rows.append({"dataset": ds, "seed": k, "n_images": len(r),
                         "B_fp_per_image": float(fb.mean()), "C_fp_per_image": float(fc.mean()),
                         "B_images_with_alarm": float((fb > 0).mean()), "C_images_with_alarm": float((fc > 0).mean()),
                         "dFP": float(fc.mean() - fb.mean()),
                         "dFP_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]})
            print(json.dumps(rows[-1]), flush=True)
    summary = {}
    for ds in DATASETS:
        rs = [x for x in rows if x["dataset"] == ds]
        if rs:
            summary[ds] = {k: float(np.mean([x[k] for x in rs])) for k in
                           ("B_fp_per_image", "C_fp_per_image", "B_images_with_alarm", "C_images_with_alarm")}
            summary[ds]["C_fewer_fp_seeds"] = sum(x["dFP"] < 0 for x in rs)
            summary[ds]["C_fewer_ci_excl_zero"] = sum(x["dFP_ci95"][1] < 0 for x in rs)
            summary[ds]["n_images"] = rs[0]["n_images"]
    res = {"script": "src/analysis/empty_ground.py", "rows": rows, "summary": summary,
           "provenance": {ds: json.loads((EG / ds / "provenance.json").read_text(encoding="utf-8"))
                          | {"files": None} for ds in DATASETS if (EG / ds / "provenance.json").exists()}}
    (OUT / "empty_ground.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Mine-free public drone imagery, thresholds frozen from our validation set (5 seeds)", "",
         "| dataset | images | FP/img B | FP/img C | images with alarm B | C | C fewer FP (seeds) | CI excl. 0 |",
         "|---|---|---|---|---|---|---|---|"]
    for ds, s in summary.items():
        L.append(f"| {ds} | {s['n_images']} | {s['B_fp_per_image']:.3f} | {s['C_fp_per_image']:.3f} | "
                 f"{s['B_images_with_alarm']:.0%} | {s['C_images_with_alarm']:.0%} | {s['C_fewer_fp_seeds']}/5 | "
                 f"{s['C_fewer_ci_excl_zero']}/5 |")
    (OUT / "empty_ground.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
