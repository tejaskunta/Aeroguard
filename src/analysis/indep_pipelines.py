#!/usr/bin/env python3
"""Selection-free replication of the two-stage comparison, plus 5-seed ablations.

Models (scripts/run_indep_models.sh, step B/C): for each seed 0-4 the detector's
FINAL checkpoint (last.pt, no validation checkpoint choice) and a verifier trained
on that seed's own crops (hard negatives mined by that seed's epoch-20 detector)
for a fixed 30 epochs, keeping the final weights (no validation early stopping).
No model choice therefore depends on any validation or test image, which removes
two caveats of the main result: seeds 0-2 sharing verifier crops, and the
re-partition test re-using models selected on the original validation images.

Analyses (all thresholds chosen on validation with the rule-A procedure,
c0 = recall-first deploy confidence re-chosen on the same validation set):
  1. main split: C vs recall-matched B per seed;
  2. ablations per seed: no protection (pi = none), no hard negatives
     (verifier trained without detector-mined false positives);
  3. 20 grouped re-partitions x 5 seeds (same procedure as twostage_repartition.py).

Output: paper_results/analysis/indep_pipelines.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))
import twostage_rule_a as ra  # noqa: E402
import twostage_repartition as rp  # noqa: E402

IND = ROOT / "paper_results" / "stage2_indep"
OUT = ROOT / "paper_results" / "analysis"
FLOOR = 0.005
SEEDS = (0, 1, 2, 3, 4)


def jl(p):
    return json.loads(p.read_text(encoding="utf-8"))


def recs(seed, variant="full"):
    d = IND / f"s{seed}" / ("nohard" if variant == "nohard" else "")
    return jl(d / "raw_preds_val.json"), jl(d / "raw_preds_test.json")


def run(val, test, protect_grid=None):
    old = ra.PROTECT_GRID
    if protect_grid is not None:
        ra.PROTECT_GRID = protect_grid
    try:
        r = rp.run_one(val, test, FLOOR)
    finally:
        ra.PROTECT_GRID = old
    r.pop("_cfg_b"); r.pop("_cfg_c")
    return r


def main():
    gmap, smap = rp.load_groups()
    main_rows, abl = [], []
    for s in SEEDS:
        val, test = recs(s)
        full = run(val, test)
        main_rows.append({"seed": s, **full})
        nop = run(val, test, [None])
        nv, nt = recs(s, "nohard")
        noh = run(nv, nt)
        abl.append({"seed": s, "full": full, "no_protection": nop, "no_hard_negatives": noh})
        print(f"seed {s}: full dFP {full['dFP']:+.3f} | no-protect {nop['dFP']:+.3f} | no-hardneg {noh['dFP']:+.3f}", flush=True)

    # re-partitions with the selection-free models
    pools = {}
    for s in SEEDS:
        v, t = recs(s)
        pools[s] = v + t
    names = [r["name"] for r in pools[0]]
    by_src = {}
    for n in names:
        by_src.setdefault(smap[n], set()).add(gmap[n])
    by_src = {k: sorted(v) for k, v in sorted(by_src.items())}
    rng = np.random.default_rng(rp.SPLIT_SEED)
    runs = []
    for k in range(rp.N_SPLITS):
        vg = set()
        for src, groups in by_src.items():
            perm = rng.permutation(len(groups))
            vg |= {groups[i] for i in perm[: len(groups) // 2]}
        for s in SEEDS:
            v = [r for r in pools[s] if gmap[r["name"]] in vg]
            t = [r for r in pools[s] if gmap[r["name"]] not in vg]
            res = run(v, t)
            runs.append({"split": k, "seed": s, **res})
    dfp = np.array([r["dFP"] for r in runs])
    rep = {"n_runs": len(runs), "frac_C_fewer_fp": float(np.mean(dfp < 0)),
           "frac_fp_ci_excl_zero": float(np.mean([r["dFP_ci95"][1] < 0 for r in runs])),
           "frac_C_worse_ci_excl_zero": float(np.mean([r["dFP_ci95"][0] > 0 for r in runs])),
           "median_rel_reduction": float(-np.median([r["dFP_rel"] for r in runs])),
           "dR_mean": float(np.mean([r["dR"] for r in runs])), "dR_min": float(np.min([r["dR"] for r in runs])),
           "splits_mean_dFP_negative": int(sum(1 for k in range(rp.N_SPLITS)
                                               if np.mean([r["dFP"] for r in runs if r["split"] == k]) < 0)),
           "per_seed_frac_C_fewer_fp": {str(s): float(np.mean([r["dFP"] < 0 for r in runs if r["seed"] == s]))
                                        for s in SEEDS}}
    summ = {
        "main_C_fewer_fp": sum(1 for r in main_rows if r["dFP"] < 0),
        "main_fp_ci_excl_zero": sum(1 for r in main_rows if r["dFP_ci95"][1] < 0),
        "main_rel_reduction_range": [min(-r["dFP_rel"] for r in main_rows), max(-r["dFP_rel"] for r in main_rows)],
        "main_dR_range": [min(r["dR"] for r in main_rows), max(r["dR"] for r in main_rows)],
        "ablation_no_protection_C_fewer_fp": sum(1 for a in abl if a["no_protection"]["dFP"] < 0),
        "ablation_no_hardneg_C_fewer_fp": sum(1 for a in abl if a["no_hard_negatives"]["dFP"] < 0),
        "repartition": rep,
    }
    out = {"script": "src/analysis/indep_pipelines.py", "summary": summ, "main": main_rows,
           "ablations": abl, "repartition_runs": runs}
    (OUT / "indep_pipelines.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    f = lambda m: f"{m['precision']:.3f}/{m['recall']:.3f}/{m['fp_per_image']:.3f}"
    L = ["# Selection-free pipelines (detector last.pt, own-crop verifier, fixed 30 epochs)", "",
         "## Main split", "", "| seed | c0 | pi, tau | B P/R/FP | C P/R/FP | dFP [95% CI] | dR |", "|---|---|---|---|---|---|---|"]
    for r in main_rows:
        L.append(f"| {r['seed']} | {r['c0']} | {r['pi']}, {r['tau']:.2f}{' (guard)' if r['guard'] else ''} | {f(r['B'])} | {f(r['C'])} | "
                 f"{r['dFP']:+.3f} [{r['dFP_ci95'][0]:+.3f}, {r['dFP_ci95'][1]:+.3f}] | {r['dR']:+.3f} |")
    L += ["", "## Ablations (each re-selected on validation; dFP = C minus its own matched B)", "",
          "| seed | full: C FP/img, R, dFP | no protection | no hard negatives |", "|---|---|---|---|"]
    g = lambda m: f"{m['C']['fp_per_image']:.3f}, {m['C']['recall']:.3f}, {m['dFP']:+.3f}"
    for a in abl:
        L.append(f"| {a['seed']} | {g(a['full'])} | {g(a['no_protection'])} | {g(a['no_hard_negatives'])} |")
    L += ["", "## Re-partitions (20 grouped splits x 5 seeds)", "",
          f"C fewer FP in {100*rep['frac_C_fewer_fp']:.0f}% of runs (CI excludes zero {100*rep['frac_fp_ci_excl_zero']:.0f}%, "
          f"significantly worse {100*rep['frac_C_worse_ci_excl_zero']:.0f}%); median reduction {100*rep['median_rel_reduction']:.0f}%; "
          f"dR mean {rep['dR_mean']:+.4f}, worst {rep['dR_min']:+.4f}; mean over seeds negative in {rep['splits_mean_dFP_negative']}/20 splits; "
          f"per seed {rep['per_seed_frac_C_fewer_fp']}.", "", "## Summary", "", json.dumps({k: v for k, v in summ.items() if k != 'repartition'})]
    (OUT / "indep_pipelines.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
