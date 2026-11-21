#!/usr/bin/env python3
"""Head-to-head with the base paper (Heuschmid et al., IEEE Access 2025) on the same split.

The base paper classifies whole images (mine / no mine) with MobileNetV3-Large.
Its recipe was re-trained on the frozen v2 split by src/baseline/phase4_mnv3_baseline.py
(paper_results/baseline_mnv3/). Our systems produce boxes; to compare on the base
paper's own terms we also reduce them to image decisions (an image is positive if
at least one box is kept). Object-level metrics exist only for our systems.

Inputs (all committed, no GPU):
  paper_results/baseline_mnv3/{A_224_b64_seed0,AB_224_b64_seed0..2}/metrics.json  (batch 64, primary)
  paper_results/baseline_mnv3/{A_224_seed0,AB_224_seed0..2}/metrics.json          (batch 32, sensitivity)
  paper_results/analysis/twostage_rule_a.json      (src/analysis/twostage_rule_a.py)
  paper_results/gradcam/e6_b64/e6_summary.json     (src/gradcam/phase6_e6_headtohead.py, batch-64 baseline)
Outputs: paper_results/analysis/base_paper_comparison.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PR = ROOT / "paper_results"
OUT = PR / "analysis"
sys.stdout.reconfigure(encoding="utf-8")


def jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def img_metrics(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    acc = (tp + tn) / n
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    po = acc
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": acc,
            "balanced_accuracy": (tpr + tnr) / 2, "recall": tpr, "specificity": tnr, "kappa": kappa}


def mean_sd(rows, k):
    v = [r[k] for r in rows]
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def main():
    # Primary: the base paper's batch size 64 (A_224_b64_*, AB_224_b64_*). The earlier
    # batch-32 runs (A_224_seed0, AB_224_seed*) are kept as a sensitivity check.
    base, base_b32 = {}, {}
    for tags, dst in ((("A_224_b64_seed0", "AB_224_b64_seed0", "AB_224_b64_seed1", "AB_224_b64_seed2"), base),
                      (("A_224_seed0", "AB_224_seed0", "AB_224_seed1", "AB_224_seed2"), base_b32)):
        for tag in tags:
            m = jload(PR / "baseline_mnv3" / tag / "metrics.json")["test"]["thr_recall_first"]
            dst[tag] = {**img_metrics(m["tp"], m["fp"], m["fn"], m["tn"]), "threshold": m["threshold"]}

    ra = jload(OUT / "twostage_rule_a.json")
    ours = {"single_stage_B": [], "two_stage_C": []}
    for s in ra["seeds"]:
        for arm, key in (("B", "single_stage_B"), ("C", "two_stage_C")):
            t = s["rule_a"]["test_arms"][arm]
            row = img_metrics(t["img_tp"], t["img_fp"], t["img_fn"], t["img_tn"])
            row.update({"seed": s["seed"], "obj_precision": t["precision"], "obj_recall": t["recall"],
                        "fp_per_image": t["fp_per_image"]})
            ours[key].append(row)

    e6 = jload(PR / "gradcam" / "e6_b64" / "e6_summary.json")
    ab = [base[f"AB_224_b64_seed{i}"] for i in range(3)]
    ab32 = [base_b32[f"AB_224_seed{i}"] for i in range(3)]
    s0 = base["AB_224_b64_seed0"]
    summary = {
        "test_images": s0["tp"] + s0["fp"] + s0["fn"] + s0["tn"],
        "test_negative_images": s0["fp"] + s0["tn"],
        "base_batch_size": 64,
        "base_AB_mean_sd": {k: mean_sd(ab, k) for k in ("accuracy", "balanced_accuracy", "kappa", "recall")},
        "base_AB_max_tn": max(r["tn"] for r in ab),
        "base_A_frozen": base["A_224_b64_seed0"],
        "base_AB_b32_mean_sd": {k: mean_sd(ab32, k) for k in ("accuracy", "balanced_accuracy", "kappa", "recall")},
        "base_AB_b32_max_tn": max(r["tn"] for r in ab32),
        "ours_two_stage_mean_sd": {k: mean_sd(ours["two_stage_C"], k) for k in
                                   ("accuracy", "balanced_accuracy", "kappa", "recall",
                                    "obj_precision", "obj_recall", "fp_per_image")},
        "ours_single_stage_mean_sd": {k: mean_sd(ours["single_stage_B"], k) for k in
                                      ("accuracy", "balanced_accuracy", "kappa", "recall",
                                       "obj_precision", "obj_recall", "fp_per_image")},
        "gradcam_in_box_enrichment_median": {"yolo": e6["yolo_enrichment"]["median"],
                                             "base_paper_mnv3": e6["mnv3_enrichment"]["median"],
                                             "stage2_crop": e6["stage2_crop_enrichment"]["median"]},
        "gradcam_paired_diff_mean_ci": e6["paired_diff_yolo_minus_mnv3"],
        "gradcam_n_pairs": e6["n_pairs_both_positive"],
    }
    res = {"script": "src/analysis/base_paper_comparison.py", "summary": summary,
           "base_paper_recipe": base, "base_paper_recipe_batch32": base_b32, "ours": ours}
    (OUT / "base_paper_comparison.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    f = lambda x: f"{x:.3f}"
    L = ["# Base-paper recipe vs our systems, same frozen test split", "",
         f"Test: {summary['test_images']} images, of which {summary['test_negative_images']} contain no mine. "
         "Image-level metrics with so few negatives have very wide intervals; object-level metrics "
         "exist only for detection-based systems.", "",
         "| system | thr (val) | img acc | img bal. acc | kappa | img recall | obj P | obj R | FP/img |",
         "|---|---|---|---|---|---|---|---|---|"]
    for tag, m in list(base.items()) + list(base_b32.items()):
        L.append(f"| base recipe {tag}{'' if 'b64' in tag else ' (batch 32)'} | {m['threshold']:.3f} | {f(m['accuracy'])} | {f(m['balanced_accuracy'])} | "
                 f"{f(m['kappa'])} | {f(m['recall'])} | n/a | n/a | n/a |")
    for key, label in (("single_stage_B", "YOLOv8s single-stage (B)"), ("two_stage_C", "two-stage (C)")):
        for r in ours[key]:
            L.append(f"| {label} seed {r['seed']} | val | {f(r['accuracy'])} | {f(r['balanced_accuracy'])} | "
                     f"{f(r['kappa'])} | {f(r['recall'])} | {f(r['obj_precision'])} | {f(r['obj_recall'])} | "
                     f"{f(r['fp_per_image'])} |")
    g = summary["gradcam_in_box_enrichment_median"]
    L += ["", f"Grad-CAM in-box energy enrichment (median, n={summary['gradcam_n_pairs']} paired images): "
          f"YOLO {g['yolo']:.1f}x, base-paper MNv3 {g['base_paper_mnv3']:.2f}x, stage-2 crop {g['stage2_crop']:.2f}x; "
          f"paired YOLO-minus-MNv3 mean {summary['gradcam_paired_diff_mean_ci']['mean']:.1f} "
          f"[{summary['gradcam_paired_diff_mean_ci']['ci95'][0]:.1f}, {summary['gradcam_paired_diff_mean_ci']['ci95'][1]:.1f}]."]
    (OUT / "base_paper_comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
