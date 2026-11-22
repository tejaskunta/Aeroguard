#!/usr/bin/env python3
"""A second guard: fall back to single-stage when the verifier is effectively switched off.

The selection-free replication failed at seed 3 because validation chose tau = 0.01: the
verifier then vetoes almost nothing, and the "two-stage" arm is just the detector at a lower
threshold than its recall-matched baseline. The existing guard (fall back if validation FP/img
does not improve) does not catch this. The new guard falls back to single-stage when, on
VALIDATION, the chosen tau vetoes fewer than MIN_VETO of the borderline proposals
(c0 <= s < pi). This is a post-hoc rule (motivated by seed 3); the 20 x 5 re-partitions of
both model sets are the check. A fallback run scores C = detector at c0 and re-matches B.

Runs not affected by the guard keep their stored results (same code, same configs), so only
fallback runs are re-scored.

Inputs : paper_results/analysis/{twostage_rule_a,twostage_repartition,indep_pipelines}.json
Outputs: paper_results/analysis/guard_veto.{json,md}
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
import twostage_rule_a as ra  # noqa: E402
import twostage_repartition as rp  # noqa: E402
import indep_pipelines as ip  # noqa: E402

OUT = ROOT / "paper_results" / "analysis"
THRESHOLDS = (0.05, 0.10, 0.20)
PRIMARY = 0.10


def protect_of(pi):
    return 1.01 if pi in (None, "none") else float(pi)


def veto_share(val, c0, pi, tau):
    protect = protect_of(pi)
    border = [d for r in val for d in r["dets"] if c0 <= d["conf"] < protect]
    if not border:
        return 0.0
    return float(np.mean([d["cls_p"] < tau for d in border]))


def fallback(val, test, c0, n_boot):
    cfg_c = {"yolo_conf": c0}
    cfg_b = {"yolo_conf": ra.arm_b_conf(val, cfg_c)}
    B, C = ts.evaluate(test, cfg_b["yolo_conf"]), ts.evaluate(test, c0)
    pb = ts.paired_bootstrap_diff(test, cfg_c, cfg_b, n_boot=n_boot, seed=ra.BOOT_SEED)
    return {"dFP": C["fp_per_image"] - B["fp_per_image"],
            "dFP_rel": (C["fp_per_image"] - B["fp_per_image"]) / B["fp_per_image"] if B["fp_per_image"] else 0.0,
            "dR": C["recall"] - B["recall"], "dFP_ci95": pb["fp_per_image"]["ci95"]}


def splits(pool_names, gmap, smap):
    by_src = {}
    for n in pool_names:
        by_src.setdefault(smap[n], set()).add(gmap[n])
    by_src = {k: sorted(v) for k, v in sorted(by_src.items())}
    rng = np.random.default_rng(rp.SPLIT_SEED)
    out = []
    for _ in range(rp.N_SPLITS):
        vg = set()
        for src, groups in by_src.items():
            perm = rng.permutation(len(groups))
            vg |= {groups[i] for i in perm[: len(groups) // 2]}
        out.append(vg)
    return out


def summarise(runs):
    dfp = np.array([r["dFP"] for r in runs])
    return {"n": len(runs), "frac_C_fewer_fp": float(np.mean(dfp < 0)),
            "frac_C_fewer_or_equal": float(np.mean(dfp <= 1e-12)),
            "frac_ci_below_zero": float(np.mean([r["dFP_ci95"][1] < 0 for r in runs])),
            "frac_ci_above_zero": float(np.mean([r["dFP_ci95"][0] > 0 for r in runs])),
            "median_rel_reduction": float(-np.median([r["dFP_rel"] for r in runs])),
            "dR_mean": float(np.mean([r["dR"] for r in runs]))}


def at_boundary(tau):
    """tau at either edge of the search grid: 0.01 (verifier vetoes almost nothing) or 1.0
    (verifier vetoes every borderline box). A selection that ends on the edge of its range
    is the classic sign of a degenerate choice."""
    return tau <= 0.01 + 1e-9 or tau >= 1.0 - 1e-9


def apply_guard(runs, pools, gmap, sp, thr, n_boot, floor_of, pred=None):
    out, n_fb = [], 0
    for r in runs:
        pool = pools[r["seed"]]
        v = [x for x in pool if gmap[x["name"]] in sp[r["split"]]] if sp is not None else pool[0]
        t = [x for x in pool if gmap[x["name"]] not in sp[r["split"]]] if sp is not None else pool[1]
        hit = pred(r) if pred is not None else veto_share(v, r["c0"], r["pi"], r["tau"]) < thr
        if not r["guard"] and hit:
            n_fb += 1
            out.append({**r, **fallback(v, t, r["c0"], n_boot), "guard2": True})
        else:
            out.append({**r, "guard2": False})
    return out, n_fb


def main():
    gmap, smap = rp.load_groups()
    res = {"script": "src/analysis/guard_veto.py", "primary_min_veto": PRIMARY, "sets": {}}

    # ---- evaluated models: main split (rule A, stored) and re-partitions
    rule_a = json.loads((OUT / "twostage_rule_a.json").read_text(encoding="utf-8"))
    main_eval = []
    for s in rule_a["seeds"]:
        val, _, _ = ra.records(s["seed"], "val")
        ch = s["rule_a"]["chosen"]
        main_eval.append({"seed": s["seed"], "veto_share": veto_share(val, s["c0"], ch["pi"], ch["tau"]),
                          "tau": ch["tau"], "pi": ch["pi"]})
    rep = json.loads((OUT / "twostage_repartition.json").read_text(encoding="utf-8"))
    pools_e = {}
    for s in ra.SEEDS:
        v, _, _ = ra.records(s, "val")
        t, _, _ = ra.records(s, "test")
        pools_e[s] = v + t
    sp_e = splits([r["name"] for r in pools_e[0]], gmap, smap)

    # ---- selection-free models: main split and re-partitions
    ind = json.loads((OUT / "indep_pipelines.json").read_text(encoding="utf-8"))
    pools_i, mains_i = {}, {}
    for s in ip.SEEDS:
        v, t = ip.recs(s)
        pools_i[s] = v + t
        mains_i[s] = (v, t)
    sp_i = splits([r["name"] for r in pools_i[0]], gmap, smap)

    for thr in THRESHOLDS:
        key = f"min_veto_{thr:.2f}"
        e_runs, e_fb = apply_guard(rep["runs"], pools_e, gmap, sp_e, thr, rp.N_BOOT, None)
        i_main = []
        for r in ind["main"]:
            v, t = mains_i[r["seed"]]
            vs = veto_share(v, r["c0"], r["pi"], r["tau"])
            row = {**r, "veto_share": vs, "guard2": False}
            if not r["guard"] and vs < thr:
                row.update(fallback(v, t, r["c0"], rp.N_BOOT))
                row["guard2"] = True
            i_main.append(row)
        i_runs, i_fb = apply_guard(ind["repartition_runs"], pools_i, gmap, sp_i, thr, rp.N_BOOT, None)
        res["sets"][key] = {
            "evaluated_main": [{**m, "guard2": m["veto_share"] < thr} for m in main_eval],
            "evaluated_repartition": {"fallbacks": e_fb, **summarise(e_runs)},
            "selection_free_main": [{k: row[k] for k in ("seed", "tau", "pi", "veto_share", "guard2", "dFP", "dR",
                                                         "dFP_ci95")} for row in i_main],
            "selection_free_main_C_fewer_fp": sum(1 for r in i_main if r["dFP"] < 0),
            "selection_free_main_C_worse_sig": sum(1 for r in i_main if r["dFP_ci95"][0] > 0),
            "selection_free_repartition": {"fallbacks": i_fb, **summarise(i_runs)},
        }
        print(key, json.dumps({k: v for k, v in res["sets"][key].items()
                               if k in ("evaluated_repartition", "selection_free_repartition",
                                        "selection_free_main_C_fewer_fp", "selection_free_main_C_worse_sig")}),
              flush=True)
    # ---- boundary guard (primary candidate): tau at the edge of its grid
    bpred = lambda r: at_boundary(r["tau"])
    e_runs, e_fb = apply_guard(rep["runs"], pools_e, gmap, sp_e, None, rp.N_BOOT, None, bpred)
    i_runs, i_fb = apply_guard(ind["repartition_runs"], pools_i, gmap, sp_i, None, rp.N_BOOT, None, bpred)
    i_main = []
    for r in ind["main"]:
        v, t = mains_i[r["seed"]]
        row = {**r, "guard2": False}
        if not r["guard"] and at_boundary(r["tau"]):
            row.update(fallback(v, t, r["c0"], rp.N_BOOT)); row["guard2"] = True
        i_main.append(row)
    res["sets"]["boundary"] = {
        "evaluated_main_hits": [m["seed"] for m in main_eval if at_boundary(m["tau"])],
        "evaluated_repartition": {"fallbacks": e_fb, **summarise(e_runs)},
        "selection_free_main": [{k: row[k] for k in ("seed", "tau", "pi", "guard2", "dFP", "dR", "dFP_ci95")}
                                for row in i_main],
        "selection_free_main_C_fewer_fp": sum(1 for r in i_main if r["dFP"] < 0),
        "selection_free_main_C_worse_sig": sum(1 for r in i_main if r["dFP_ci95"][0] > 0),
        "selection_free_repartition": {"fallbacks": i_fb, **summarise(i_runs)},
    }
    print("boundary", json.dumps({k: v for k, v in res["sets"]["boundary"].items() if k != "selection_free_main"}))
    res["no_guard"] = {"evaluated_repartition": summarise(rep["runs"]),
                       "selection_free_repartition": summarise(ind["repartition_runs"])}
    (OUT / "guard_veto.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    L = ["# Second guard: fall back when the verifier vetoes < x of borderline validation proposals", "",
         "| setting | fallbacks | C fewer FP | C sig. worse | median reduction |", "|---|---|---|---|---|"]
    for name, k in (("evaluated, re-partitions", "evaluated_repartition"),
                    ("selection-free, re-partitions", "selection_free_repartition")):
        b = res["no_guard"][k]
        L.append(f"| {name}, no new guard | 0 | {b['frac_C_fewer_fp']:.0%} | {b['frac_ci_above_zero']:.0%} | "
                 f"{b['median_rel_reduction']:.0%} |")
        for thr in THRESHOLDS:
            g = res["sets"][f"min_veto_{thr:.2f}"][k]
            L.append(f"| {name}, guard {thr:.0%} | {g['fallbacks']} | {g['frac_C_fewer_fp']:.0%} | "
                     f"{g['frac_ci_above_zero']:.0%} | {g['median_rel_reduction']:.0%} |")
        if k in res["sets"]["boundary"]:
            g = res["sets"]["boundary"][k]
            L.append(f"| {name}, boundary guard (tau at grid edge) | {g['fallbacks']} | {g['frac_C_fewer_fp']:.0%} | "
                     f"{g['frac_ci_above_zero']:.0%} | {g['median_rel_reduction']:.0%} |")
    bm = res["sets"]["boundary"]
    L += ["", f"Boundary guard, selection-free main split: C fewer FP at {bm['selection_free_main_C_fewer_fp']}/5, "
          f"significantly worse at {bm['selection_free_main_C_worse_sig']}/5 (fallbacks: "
          f"{[r['seed'] for r in bm['selection_free_main'] if r['guard2']]}); evaluated main split hits: "
          f"{bm['evaluated_main_hits']}"]
    p = res["sets"][f"min_veto_{PRIMARY:.2f}"]
    L += ["", "Selection-free main split with the 10% guard: " +
          "; ".join(f"seed {r['seed']} veto {r['veto_share']:.0%}{' -> fallback' if r['guard2'] else ''} "
                    f"dFP {r['dFP']:+.3f}" for r in p["selection_free_main"]),
          "Evaluated main split veto shares: " +
          ", ".join(f"seed {m['seed']} {m['veto_share']:.0%}" for m in p["evaluated_main"])]
    (OUT / "guard_veto.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
