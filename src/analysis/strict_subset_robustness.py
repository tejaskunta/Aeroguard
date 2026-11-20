#!/usr/bin/env python3
"""Is the two-stage result driven by possible residual near-duplicates?

The frozen split's leak filter (pHash Hamming <= 2 gate, then 32x32 MSE < 900)
can miss same-scene pairs whose pHash differs by more than 2 (the independent
ImageNet-embedding check, audit_v2/embedding_near_dup.md, found one probable
miss, ds1_0054 <-> ds0_0054, and other close neighbours). This script removes
every test image that the embedding check marks as suspicious under a deliberately
strict rule, then re-scores the rule-A arms (configs frozen from
paper_results/analysis/twostage_rule_a.json; nothing is re-chosen) on what remains.

Strict exclusion of a test image if ANY of:
  * its top-1 train neighbour has 32x32 MSE <= 900 (the frozen filter's cut, at any Hamming);
  * its top-1 train neighbour has embedding cosine >= 0.95;
  * it appears in audit_v2/embedding_actionable_pairs.csv.

Output: paper_results/analysis/strict_subset_robustness.{json,md}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.stdout.reconfigure(encoding="utf-8")
import two_stage_eval as ts  # noqa: E402

PR = ROOT / "paper_results"
OUT = PR / "analysis"
MSE_CUT, COS_CUT = 900.0, 0.95
N_BOOT, BOOT_SEED = 2000, 42


def main():
    flagged = set()
    with open(PR / "audit_v2/embedding_near_dup_pairs.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["query_split"] != "test":
                continue
            if float(r["mse32"]) <= MSE_CUT or float(r["cosine"]) >= COS_CUT:
                flagged.add(r["query_name"])
    with open(PR / "audit_v2/embedding_actionable_pairs.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["query_split"] == "test":
                flagged.add(r["query_name"])

    ra = json.loads((OUT / "twostage_rule_a.json").read_text(encoding="utf-8"))
    rows = []
    for s in ra["seeds"]:
        test = json.loads((ROOT / s["records"]["test"]).read_text(encoding="utf-8"))
        keep = [r for r in test if r["name"] not in flagged]
        arms = s["rule_a"]["test_arms"]
        cfg = {k: arms[k]["cfg"] for k in ("A", "B", "C")}
        m = {k: ts.evaluate(keep, c["yolo_conf"], c.get("cls_thr"), c.get("protect_conf", 1.01))
             for k, c in cfg.items()}
        d = ts.paired_bootstrap_diff(keep, cfg["C"], cfg["B"], n_boot=N_BOOT, seed=BOOT_SEED)
        rows.append({"seed": s["seed"], "n_images": len(keep), "n_gt": sum(len(r["gt"]) for r in keep),
                     "B": {k: m["B"][k] for k in ("precision", "recall", "fp_per_image", "tp", "fp")},
                     "C": {k: m["C"][k] for k in ("precision", "recall", "fp_per_image", "tp", "fp")},
                     "point_C_minus_B": {k: m["C"][k] - m["B"][k] for k in ("precision", "recall", "fp_per_image")},
                     "paired_C_minus_B": d})
    res = {"script": "src/analysis/strict_subset_robustness.py",
           "rule": f"exclude test images with top-1 train MSE<={MSE_CUT} or cosine>={COS_CUT} or actionable",
           "n_test_excluded": len(flagged), "excluded": sorted(flagged), "seeds": rows,
           "n_fp_ci_excl_zero": sum(1 for r in rows if r["paired_C_minus_B"]["fp_per_image"]["ci95"][1] < 0)}
    (OUT / "strict_subset_robustness.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Two-stage result on a strict near-duplicate-free test subset", "",
         f"Excluded {len(flagged)} of 189 test images ({res['rule']}). Rule-A configs frozen; nothing re-chosen.", "",
         "| seed | images | B P/R/FP | C P/R/FP | dFP/img C-B [95% CI] | dP C-B [95% CI] |", "|---|---|---|---|---|---|"]
    f3 = lambda m: f"{m['precision']:.3f}/{m['recall']:.3f}/{m['fp_per_image']:.3f}"
    for r in rows:
        d = r["paired_C_minus_B"]
        pt = r["point_C_minus_B"]
        L.append(f"| {r['seed']} | {r['n_images']} | {f3(r['B'])} | {f3(r['C'])} | "
                 f"{pt['fp_per_image']:+.3f} [{d['fp_per_image']['ci95'][0]:+.3f}, {d['fp_per_image']['ci95'][1]:+.3f}] | "
                 f"{pt['precision']:+.3f} [{d['precision']['ci95'][0]:+.3f}, {d['precision']['ci95'][1]:+.3f}] |")
    L.append(f"\nFP/img reduction CI excludes zero at {res['n_fp_ci_excl_zero']}/5 seeds.")
    (OUT / "strict_subset_robustness.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
