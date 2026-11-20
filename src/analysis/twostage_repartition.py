#!/usr/bin/env python3
"""Robustness of the rule-A two-stage result to the choice of val/test split.

The main comparison (src/analysis/twostage_rule_a.py) uses one val/test split in
which one source (Jan) holds 68% of the validation boxes but 30% of the test
boxes. Because every threshold is chosen on validation, the result could depend
on that composition. This script repeats the whole validation-only pipeline over
grouped re-partitions of the evaluation pool.

Procedure (no GPU, no images; saved per-detection records only)
  * pool = original val (181 images) + original test (189 images);
  * groups from paper_results/split_v2/split_manifest.csv are never split;
  * each re-partition assigns, within every source (ds0, ds1, Jan_lwir), a random
    half of that source's groups to the new validation set and the rest to the
    new test set (stratified so each source is represented on both sides);
  * on the new validation set, for each detector seed:
      - c0  = recall-first deploy confidence (largest conf, step 0.005, whose val
              recall >= 0.97; 0.95 fallback), exactly as src/evaluation/phase3_eval.py,
              floored at the confidence the records were dumped at;
      - (pi, tau) and the guard as in rule A; arm B matched to C's val recall;
  * C and B are then scored on the new test set, with a paired image bootstrap.

What it cannot re-do: the detector checkpoint (best.pt) and the verifier's early
stopping were selected on the ORIGINAL validation images, part of which land in
each new test set. Both arms share the detector; only the verifier selection is
specific to C. The output therefore also reports C-B separately on the new-test
images that came from the original test set (never used for any selection).

Outputs: paper_results/analysis/twostage_repartition.{json,md}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))
import two_stage_eval as ts  # noqa: E402
import twostage_rule_a as ra  # noqa: E402

N_SPLITS = 20
SPLIT_SEED = 2026
N_BOOT = 1000
OUT = ROOT / "paper_results" / "analysis"


def recall_first_conf(records, floor, targets=(0.97, 0.95), step=0.005):
    for t in targets:
        c = 1.0
        while c >= floor - 1e-9:
            if ts.evaluate(records, round(c, 3))["recall"] >= t:
                return round(c, 3), t
            c -= step
    return round(floor, 3), None


def load_groups():
    g, src = {}, {}
    with open(ROOT / "paper_results" / "split_v2" / "split_manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["image"].split("/")[-1]
            g[name] = row["group_id"]
            src[name] = row["source"]
    return g, src


def run_one(val, test, floor):
    c0, c0_target = recall_first_conf(val, floor)
    s1_val, _, ch = ra.select(val, c0)
    cfg_c = {"yolo_conf": c0, "cls_thr": ch["tau"], "protect_conf": ch["protect"]}
    guard = ch["val_fp_per_image"] >= s1_val["fp_per_image"] - 1e-12
    if guard:
        cfg_c = {"yolo_conf": c0, "cls_thr": None, "protect_conf": 1.01}
    cfg_b = {"yolo_conf": ra.arm_b_conf(val, cfg_c)}
    B = ts.evaluate(test, cfg_b["yolo_conf"])
    C = ts.evaluate(test, cfg_c["yolo_conf"], cfg_c.get("cls_thr"), cfg_c.get("protect_conf", 1.01))
    pb = ts.paired_bootstrap_diff(test, cfg_c, cfg_b, n_boot=N_BOOT, seed=ra.BOOT_SEED)
    return {"c0": c0, "c0_target": c0_target, "pi": ch["pi"], "tau": ch["tau"], "guard": guard,
            "b_conf": cfg_b["yolo_conf"], "B": ra.slim(B), "C": ra.slim(C),
            "dFP": C["fp_per_image"] - B["fp_per_image"],
            "dFP_rel": (C["fp_per_image"] - B["fp_per_image"]) / B["fp_per_image"] if B["fp_per_image"] else 0.0,
            "dP": C["precision"] - B["precision"], "dR": C["recall"] - B["recall"],
            "dFP_ci95": pb["fp_per_image"]["ci95"], "dP_ci95": pb["precision"]["ci95"],
            "_cfg_b": cfg_b, "_cfg_c": cfg_c}


def main():
    gmap, smap = load_groups()
    seeds = {}
    for s in ra.SEEDS:
        val, _, floor = ra.records(s, "val")
        test, _, _ = ra.records(s, "test")
        for r in val:
            r["_orig"] = "val"
        for r in test:
            r["_orig"] = "test"
        seeds[s] = (val + test, floor)

    pool_names = [r["name"] for r in seeds[0][0]]
    missing = [n for n in pool_names if n not in gmap]
    if missing:
        raise SystemExit(f"{len(missing)} pool images missing from manifest, e.g. {missing[:3]}")
    by_src = {}
    for n in pool_names:
        by_src.setdefault(smap[n], set()).add(gmap[n])
    by_src = {k: sorted(v) for k, v in sorted(by_src.items())}

    rng = np.random.default_rng(SPLIT_SEED)
    splits = []
    for k in range(N_SPLITS):
        val_groups = set()
        for src, groups in by_src.items():
            perm = rng.permutation(len(groups))
            val_groups |= {groups[i] for i in perm[: len(groups) // 2]}
        splits.append(val_groups)

    runs = []
    for k, val_groups in enumerate(splits):
        for s, (pool, floor) in seeds.items():
            v = [r for r in pool if gmap[r["name"]] in val_groups]
            t = [r for r in pool if gmap[r["name"]] not in val_groups]
            res = run_one(v, t, floor)
            t_orig = [r for r in t if r["_orig"] == "test"]
            cb, cc = res.pop("_cfg_b"), res.pop("_cfg_c")
            b2 = ts.evaluate(t_orig, cb["yolo_conf"])
            c2 = ts.evaluate(t_orig, cc["yolo_conf"], cc.get("cls_thr"), cc.get("protect_conf", 1.01))
            res["orig_test_only"] = {"n_images": len(t_orig),
                                     "dFP": c2["fp_per_image"] - b2["fp_per_image"],
                                     "dR": c2["recall"] - b2["recall"]}
            jan_val = sum(len(r["gt"]) for r in v if smap[r["name"]] == "Jan_lwir")
            jan_test = sum(len(r["gt"]) for r in t if smap[r["name"]] == "Jan_lwir")
            res.update({"split": k, "seed": s, "n_val": len(v), "n_test": len(t),
                        "jan_share_val_boxes": jan_val / max(1, sum(len(r["gt"]) for r in v)),
                        "jan_share_test_boxes": jan_test / max(1, sum(len(r["gt"]) for r in t))})
            runs.append(res)
            print(f"split {k:2d} seed {s}: c0={res['c0']:.3f} pi={res['pi']} tau={res['tau']:.2f}"
                  f"{' GUARD' if res['guard'] else ''} | B FP/img {res['B']['fp_per_image']:.3f} R {res['B']['recall']:.3f}"
                  f" | C FP/img {res['C']['fp_per_image']:.3f} R {res['C']['recall']:.3f}"
                  f" | dFP {res['dFP']:+.3f} [{res['dFP_ci95'][0]:+.3f},{res['dFP_ci95'][1]:+.3f}] dR {res['dR']:+.3f}",
                  flush=True)

    n = len(runs)
    dfp = np.array([r["dFP"] for r in runs])
    rel = np.array([r["dFP_rel"] for r in runs])
    dr = np.array([r["dR"] for r in runs])
    per_split_mean = [float(np.mean([r["dFP"] for r in runs if r["split"] == k])) for k in range(N_SPLITS)]
    summary = {
        "n_runs": n, "n_splits": N_SPLITS, "seeds": list(ra.SEEDS), "split_seed": SPLIT_SEED,
        "n_boot": N_BOOT,
        "groups_per_source": {k: len(v) for k, v in by_src.items()},
        "frac_C_fewer_fp": float(np.mean(dfp < 0)),
        "frac_C_fewer_or_equal_fp": float(np.mean(dfp <= 0)),
        "frac_fp_ci_excludes_zero": float(np.mean([r["dFP_ci95"][1] < 0 for r in runs])),
        "frac_dP_ci_excludes_zero": float(np.mean([r["dP_ci95"][0] > 0 for r in runs])),
        "frac_C_worse_fp_ci_excludes_zero": float(np.mean([r["dFP_ci95"][0] > 0 for r in runs])),
        "dFP_median": float(np.median(dfp)), "dFP_iqr": [float(np.percentile(dfp, 25)), float(np.percentile(dfp, 75))],
        "rel_reduction_median": float(-np.median(rel)),
        "rel_reduction_iqr": [float(-np.percentile(rel, 75)), float(-np.percentile(rel, 25))],
        "dR_mean": float(np.mean(dr)), "dR_min": float(np.min(dr)),
        "frac_dR_within_1pt": float(np.mean(dr >= -0.01 - 1e-9)),
        "splits_where_mean_dFP_negative": int(sum(1 for m in per_split_mean if m < 0)),
        "per_split_mean_dFP": per_split_mean,
        "per_seed_frac_C_fewer_fp": {str(s): float(np.mean([r["dFP"] < 0 for r in runs if r["seed"] == s]))
                                     for s in ra.SEEDS},
        "guard_count": int(sum(r["guard"] for r in runs)),
        "orig_test_only_frac_C_fewer_fp": float(np.mean([r["orig_test_only"]["dFP"] < 0 for r in runs])),
        "orig_test_only_dFP_median": float(np.median([r["orig_test_only"]["dFP"] for r in runs])),
        "jan_share_val_boxes_range": [float(min(r["jan_share_val_boxes"] for r in runs)),
                                      float(max(r["jan_share_val_boxes"] for r in runs))],
    }
    res = {"script": "src/analysis/twostage_repartition.py",
           "kind": "robustness check of the rule-A comparison over grouped re-partitions",
           "summary": summary, "runs": runs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "twostage_repartition.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    sm = summary
    L = ["# Two-stage vs single-stage over grouped val/test re-partitions", "",
         "Generated by `src/analysis/twostage_repartition.py`. The 370 evaluation images "
         f"(original val + test) are re-split {N_SPLITS} times, group-wise and stratified by source "
         "(half of each source's groups to validation). On each new validation set the full rule-A "
         "selection is re-run (recall-first c0, then pi/tau, guard, recall-matched arm B); C and B "
         "are scored on the new test set. Detector checkpoints and verifier early stopping are NOT "
         "re-selected (they used the original validation images).", "",
         f"- Runs: {n} ({N_SPLITS} splits x {len(ra.SEEDS)} seeds); guard fallbacks: {sm['guard_count']}.",
         f"- C has fewer FP/img than B in {100*sm['frac_C_fewer_fp']:.0f}% of runs "
         f"(paired 95% CI excludes zero in {100*sm['frac_fp_ci_excludes_zero']:.0f}%; "
         f"C significantly worse in {100*sm['frac_C_worse_fp_ci_excludes_zero']:.0f}%).",
         f"- Median FP/img change {sm['dFP_median']:+.3f} (IQR {sm['dFP_iqr'][0]:+.3f} to {sm['dFP_iqr'][1]:+.3f}); "
         f"median relative reduction {100*sm['rel_reduction_median']:.0f}% "
         f"(IQR {100*sm['rel_reduction_iqr'][0]:.0f}-{100*sm['rel_reduction_iqr'][1]:.0f}%).",
         f"- Recall change C-B: mean {sm['dR_mean']:+.4f}, worst {sm['dR_min']:+.4f}; "
         f"within 1 point in {100*sm['frac_dR_within_1pt']:.0f}% of runs.",
         f"- Mean over seeds of dFP is negative in {sm['splits_where_mean_dFP_negative']}/{N_SPLITS} splits.",
         f"- Per seed, share of splits where C has fewer FP: " +
         ", ".join(f"seed {k} {100*v:.0f}%" for k, v in sm['per_seed_frac_C_fewer_fp'].items()) + ".",
         f"- Restricted to new-test images from the original test set (never used for any selection): "
         f"C has fewer FP in {100*sm['orig_test_only_frac_C_fewer_fp']:.0f}% of runs, median dFP "
         f"{sm['orig_test_only_dFP_median']:+.3f}.",
         f"- Jan share of validation boxes across splits: {100*sm['jan_share_val_boxes_range'][0]:.0f}-"
         f"{100*sm['jan_share_val_boxes_range'][1]:.0f}% (68% in the original split).", "",
         "| split | seed | c0 | pi, tau | B P/R/FP | C P/R/FP | dFP/img [95% CI] | dR |", "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        f3 = lambda m: f"{m['precision']:.3f}/{m['recall']:.3f}/{m['fp_per_image']:.3f}"
        L.append(f"| {r['split']} | {r['seed']} | {r['c0']:.3f} | {r['pi']}, {r['tau']:.2f}{' (guard)' if r['guard'] else ''} | "
                 f"{f3(r['B'])} | {f3(r['C'])} | {r['dFP']:+.3f} [{r['dFP_ci95'][0]:+.3f}, {r['dFP_ci95'][1]:+.3f}] | {r['dR']:+.3f} |")
    (OUT / "twostage_repartition.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
