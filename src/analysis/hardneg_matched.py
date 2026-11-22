#!/usr/bin/env python3
"""Review fixes M1 and M4: is the two-stage gain still there on a strong detector, and is the
hard-negative gain more than re-weighting?

Pipelines per seed k (0-2), each under the rule-A procedure re-selected on validation
(twostage_repartition.run_one, floor 0.005):
  base     selection-free detector + verifier (paper_results/stage2_indep/s{k})
  hn_old   hard-negative detector + the base verifier (paper_results/det_hardneg/s{k})
  hn_match hard-negative detector + verifier trained on crops mined by that detector's own
           epoch-20 checkpoint (paper_results/det_hardneg/s{k}/matched), when available
Reported:
  * B vs C for each pipeline on the main split, and over the 20 grouped re-partitions;
  * strong single-stage (hard-negative B) vs the original two-stage (base C): per-image paired
    bootstrap of the FP/img difference, recall of both;
  * hard-negative B vs base B, paired bootstrap, and FP/img by source;
  * random-repeat control (paper_results/det_randrep/s0, seed 0), when available.
Outputs: paper_results/analysis/hardneg_matched.{json,md}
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
import twostage_repartition as rp  # noqa: E402
import indep_pipelines as ip  # noqa: E402

PR = ROOT / "paper_results"
OUT = PR / "analysis"
SEEDS = (0, 1, 2)
N_BOOT = 2000


def jl(p):
    return json.loads(p.read_text(encoding="utf-8"))


def load(tag, k):
    if tag == "base":
        return ip.recs(k)
    d = {"hn_old": PR / "det_hardneg" / f"s{k}", "hn_match": PR / "det_hardneg" / f"s{k}" / "matched",
         "randrep": PR / "det_randrep" / f"s{k}"}[tag]
    if not (d / "raw_preds_test.json").exists():
        return None
    return jl(d / "raw_preds_val.json"), jl(d / "raw_preds_test.json")


def per_image(recs, cfg):
    out = {}
    for r in recs:
        m = ts.evaluate([r], cfg["yolo_conf"], cfg.get("cls_thr"), cfg.get("protect_conf", 1.01))
        out[r["name"]] = (m["tp"], m["fp"], len(r["gt"]))
    return out


def boot_dfp(a, b, seed=0):
    """FP/img(a) - FP/img(b) over the shared images, percentile 95% interval."""
    names = sorted(set(a) & set(b))
    d = np.array([a[n][1] - b[n][1] for n in names], float)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def recall(pi):
    return sum(v[0] for v in pi.values()) / max(1, sum(v[2] for v in pi.values()))


def main_split(val, test):
    r = rp.run_one(val, test, ip.FLOOR)
    cb, cc = r.pop("_cfg_b"), r.pop("_cfg_c")
    return r, cb, cc


def repartitions(pools):
    gmap, smap = rp.load_groups()
    names = [r["name"] for r in next(iter(pools.values()))]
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
        for s, pool in pools.items():
            v = [r for r in pool if gmap[r["name"]] in vg]
            t = [r for r in pool if gmap[r["name"]] not in vg]
            res, _, _ = main_split(v, t)
            runs.append({"split": k, "seed": s, "dFP": res["dFP"], "dFP_rel": res["dFP_rel"], "dR": res["dR"],
                         "ci": res["dFP_ci95"], "B_fp": res["B"]["fp_per_image"], "C_fp": res["C"]["fp_per_image"]})
    return {"n_runs": len(runs),
            "frac_C_fewer_fp": float(np.mean([r["dFP"] < 0 for r in runs])),
            "frac_C_sig_better": float(np.mean([r["ci"][1] < 0 for r in runs])),
            "frac_C_sig_worse": float(np.mean([r["ci"][0] > 0 for r in runs])),
            "median_rel_reduction": float(-np.median([r["dFP_rel"] for r in runs])),
            "mean_B_fp": float(np.mean([r["B_fp"] for r in runs])),
            "mean_C_fp": float(np.mean([r["C_fp"] for r in runs])),
            "dR_mean": float(np.mean([r["dR"] for r in runs]))}, runs


def main():
    _, smap = rp.load_groups()
    res = {"script": "src/analysis/hardneg_matched.py", "seeds": [], "repartition": {}, "randrep": None}
    pools = {"base": {}, "hn_old": {}, "hn_match": {}}
    for k in SEEDS:
        row = {"seed": k}
        cfgs = {}
        for tag in ("base", "hn_old", "hn_match"):
            d = load(tag, k)
            if d is None:
                continue
            val, test = d
            r, cb, cc = main_split(val, test)
            cfgs[tag] = (test, cb, cc)
            pools[tag][k] = val + test
            row[tag] = {x: r[x] for x in ("c0", "pi", "tau", "guard", "b_conf", "B", "C", "dFP", "dFP_rel", "dR",
                                          "dFP_ci95")}
        bt, bcb, bcc = cfgs["base"]
        ht, hcb, _ = cfgs["hn_old"]
        base_B, base_C, hn_B = per_image(bt, bcb), per_image(bt, bcc), per_image(ht, hcb)
        d, ci = boot_dfp(hn_B, base_C, seed=k)
        row["strong1_vs_base2"] = {"dFP": d, "ci95": ci, "recall_strong1": recall(hn_B), "recall_base2": recall(base_C)}
        d, ci = boot_dfp(hn_B, base_B, seed=k)
        row["hnB_vs_baseB"] = {"dFP": d, "ci95": ci, "recall_hn": recall(hn_B), "recall_base": recall(base_B)}
        by = {}
        for src in sorted({smap[n] for n in base_B}):
            ns = [n for n in base_B if smap[n] == src]
            by[src] = {"n": len(ns), "base_B_fp": float(np.mean([base_B[n][1] for n in ns])),
                       "hn_B_fp": float(np.mean([hn_B[n][1] for n in ns]))}
        row["by_source"] = by
        res["seeds"].append(row)
        print(json.dumps({"seed": k, "hn_old_dFP": row["hn_old"]["dFP"],
                          "hn_match_dFP": row.get("hn_match", {}).get("dFP"),
                          "strong1_vs_base2": row["strong1_vs_base2"]}), flush=True)
    rruns = {}
    for tag, p in pools.items():
        if len(p) == len(SEEDS):
            res["repartition"][tag], rruns[tag] = repartitions(p)
            print(tag, json.dumps(res["repartition"][tag]), flush=True)
    # same splits, same seeds: hard-negative detector vs base detector, and strong single-stage vs base two-stage
    b, h = rruns["base"], rruns["hn_old"]
    pair = [(x, y) for x, y in zip(b, h) if (x["split"], x["seed"]) == (y["split"], y["seed"])]
    res["repartition_detector"] = {
        "n_runs": len(pair),
        "frac_hnB_below_baseB": float(np.mean([y["B_fp"] < x["B_fp"] for x, y in pair])),
        "median_rel_hnB_vs_baseB": float(np.median([(x["B_fp"] - y["B_fp"]) / x["B_fp"] for x, y in pair if x["B_fp"]])),
        "frac_hnB_below_baseC": float(np.mean([y["B_fp"] < x["C_fp"] for x, y in pair])),
        "median_rel_hnB_vs_baseC": float(np.median([(x["C_fp"] - y["B_fp"]) / x["C_fp"] for x, y in pair if x["C_fp"]])),
        "frac_hnC_below_baseC": float(np.mean([y["C_fp"] < x["C_fp"] for x, y in pair]))}
    print("detector", json.dumps(res["repartition_detector"]), flush=True)
    if "hn_match" in rruns:
        m = rruns["hn_match"]
        pm = [(x, y) for x, y in zip(b, m) if (x["split"], x["seed"]) == (y["split"], y["seed"])]
        res["repartition_detector"]["frac_hnmatchC_below_baseC"] = float(np.mean([y["C_fp"] < x["C_fp"] for x, y in pm]))
    rr = load("randrep", 0)
    if rr is not None:
        r, cb, _ = main_split(*rr)
        rrB = per_image(rr[1], cb)
        bt, bcb, _ = None, None, None
        base = load("base", 0)
        rb, bcb, _ = main_split(*base)
        baseB = per_image(base[1], bcb)
        hn = load("hn_old", 0)
        rh, hcb, _ = main_split(*hn)
        hnB = per_image(hn[1], hcb)
        res["randrep"] = {"seed": 0,
                          "B_fp": {"base": rb["B"]["fp_per_image"], "randrep": r["B"]["fp_per_image"],
                                   "hardneg": rh["B"]["fp_per_image"]},
                          "B_recall": {"base": rb["B"]["recall"], "randrep": r["B"]["recall"],
                                       "hardneg": rh["B"]["recall"]},
                          "randrep_vs_base": boot_dfp(rrB, baseB), "hardneg_vs_randrep": boot_dfp(hnB, rrB),
                          "C_minus_B": r["dFP"]}
        print("randrep", json.dumps(res["randrep"]), flush=True)
    (OUT / "hardneg_matched.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    f = lambda m: f"{m['precision']:.3f} / {m['recall']:.3f} / {m['fp_per_image']:.3f}"
    L = ["# Hard-negative detector: matched verifier, strong single-stage baseline, controls", "",
         "## Main split (rule A re-selected on validation)", "",
         "| seed | pipeline | B P/R/FP | C P/R/FP | C-B FP/img [95% CI] |", "|---|---|---|---|---|"]
    for row in res["seeds"]:
        for tag in ("base", "hn_old", "hn_match"):
            if tag in row:
                x = row[tag]
                L.append(f"| {row['seed']} | {tag} | {f(x['B'])} | {f(x['C'])} | {x['dFP']:+.3f} "
                         f"[{x['dFP_ci95'][0]:+.3f}, {x['dFP_ci95'][1]:+.3f}] |")
    L += ["", "## Strong single-stage (hard-negative B) vs original two-stage (base C); hard-negative B vs base B", "",
          "| seed | hnB - baseC FP/img [95% CI] | recall hnB / baseC | hnB - baseB FP/img [95% CI] | recall hnB / baseB |",
          "|---|---|---|---|---|"]
    for row in res["seeds"]:
        a, b = row["strong1_vs_base2"], row["hnB_vs_baseB"]
        L.append(f"| {row['seed']} | {a['dFP']:+.3f} [{a['ci95'][0]:+.3f}, {a['ci95'][1]:+.3f}] | "
                 f"{a['recall_strong1']:.3f} / {a['recall_base2']:.3f} | {b['dFP']:+.3f} [{b['ci95'][0]:+.3f}, "
                 f"{b['ci95'][1]:+.3f}] | {b['recall_hn']:.3f} / {b['recall_base']:.3f} |")
    L += ["", "## Single-stage FP/img by source, base -> hard-negative detector", "",
          "| seed | " + " | ".join(sorted(res["seeds"][0]["by_source"])) + " |",
          "|---|" + "---|" * len(res["seeds"][0]["by_source"])]
    for row in res["seeds"]:
        L.append(f"| {row['seed']} | " + " | ".join(
            f"{v['base_B_fp']:.3f} -> {v['hn_B_fp']:.3f} (n={v['n']})" for _, v in sorted(row["by_source"].items())) + " |")
    L += ["", "## 20 grouped re-partitions x 3 seeds", "",
          "| pipeline | C fewer FP | C sig. better | C sig. worse | median reduction | mean FP B / C | mean dR |",
          "|---|---|---|---|---|---|---|"]
    for tag, x in res["repartition"].items():
        L.append(f"| {tag} | {x['frac_C_fewer_fp']:.0%} | {x['frac_C_sig_better']:.0%} | {x['frac_C_sig_worse']:.0%} | "
                 f"{x['median_rel_reduction']:.0%} | {x['mean_B_fp']:.3f} / {x['mean_C_fp']:.3f} | {x['dR_mean']:+.4f} |")
    x = res["repartition_detector"]
    L += ["", f"Same splits: hard-negative B below base B in {x['frac_hnB_below_baseB']:.0%} of runs "
              f"(median reduction {x['median_rel_hnB_vs_baseB']:.0%}); below base C in {x['frac_hnB_below_baseC']:.0%} "
              f"(median {x['median_rel_hnB_vs_baseC']:.0%}); hard-negative C below base C in {x['frac_hnC_below_baseC']:.0%}."]
    if res["randrep"]:
        x = res["randrep"]
        L += ["", "## Random-repeat control (seed 0)", "",
              f"B FP/img base {x['B_fp']['base']:.3f}, random repeats {x['B_fp']['randrep']:.3f}, "
              f"hard negatives {x['B_fp']['hardneg']:.3f}; recall {x['B_recall']['base']:.3f} / "
              f"{x['B_recall']['randrep']:.3f} / {x['B_recall']['hardneg']:.3f}. "
              f"randrep - base {x['randrep_vs_base'][0]:+.3f} {x['randrep_vs_base'][1]}; "
              f"hardneg - randrep {x['hardneg_vs_randrep'][0]:+.3f} {x['hardneg_vs_randrep'][1]}."]
    (OUT / "hardneg_matched.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
