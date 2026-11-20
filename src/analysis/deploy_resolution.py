#!/usr/bin/env python3
"""Thresholds at the deployed 512x288 detector input.

The onboard pipeline runs the detector at 512x288 (16:9, 36% of the pixels of
640x640), but every threshold in the paper was chosen at 640. Records at 512x288
(paper_results/stage2_512x288/s{k}/, dumped by scripts/run_indep_models.sh step A
with the same evaluated detector and verifier per seed) are scored two ways:
  * carried over: the 640-selected rule-A configuration applied unchanged;
  * re-selected: the full validation-only rule A re-run on the 512x288 validation
    records (recall-first c0, pi/tau, guard, recall-matched arm B).
Seed 0's re-selected (c0, pi, tau) is the configuration written to the AeroShield
onboard config.

Output: paper_results/analysis/deploy_resolution.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))
import two_stage_eval as ts  # noqa: E402
import twostage_rule_a as ra  # noqa: E402
import twostage_repartition as rp  # noqa: E402

LOW = ROOT / "paper_results" / "stage2_512x288"
OUT = ROOT / "paper_results" / "analysis"
FLOOR = 0.005


def jl(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    rule = jl(OUT / "twostage_rule_a.json")
    rows = []
    for r in rule["seeds"]:
        s = r["seed"]
        val, test = jl(LOW / f"s{s}" / "raw_preds_val.json"), jl(LOW / f"s{s}" / "raw_preds_test.json")
        arms = r["rule_a"]["test_arms"]
        cb, cc = arms["B"]["cfg"], arms["C"]["cfg"]
        carried = {"B": ra.slim(ts.evaluate(test, cb["yolo_conf"])),
                   "C": ra.slim(ts.evaluate(test, cc["yolo_conf"], cc.get("cls_thr"), cc.get("protect_conf", 1.01))),
                   "C_val_recall": ts.evaluate(val, cc["yolo_conf"], cc.get("cls_thr"), cc.get("protect_conf", 1.01))["recall"]}
        res = rp.run_one(val, test, FLOOR)
        res.pop("_cfg_b"); res.pop("_cfg_c")
        rows.append({"seed": s, "cfg_640": {"B": cb, "C": cc}, "carried_over": carried, "reselected": res,
                     "at_640": {"B": {k: arms["B"][k] for k in ("precision", "recall", "fp_per_image")},
                                "C": {k: arms["C"][k] for k in ("precision", "recall", "fp_per_image")}}})
    summ = {"reselected_C_fewer_fp": sum(1 for x in rows if x["reselected"]["dFP"] < 0),
            "reselected_fp_ci_excl_zero": sum(1 for x in rows if x["reselected"]["dFP_ci95"][1] < 0),
            "reselected_C_recall_range": [min(x["reselected"]["C"]["recall"] for x in rows),
                                          max(x["reselected"]["C"]["recall"] for x in rows)],
            "carried_C_recall_range": [min(x["carried_over"]["C"]["recall"] for x in rows),
                                       max(x["carried_over"]["C"]["recall"] for x in rows)],
            "seed0_deploy_config": {k: rows[0]["reselected"][k] for k in ("c0", "pi", "tau", "b_conf")}}
    (OUT / "deploy_resolution.json").write_text(json.dumps({"script": "src/analysis/deploy_resolution.py",
                                                             "summary": summ, "seeds": rows}, indent=1), encoding="utf-8")
    f = lambda m: f"{m['precision']:.3f}/{m['recall']:.3f}/{m['fp_per_image']:.3f}"
    L = ["# Two-stage at the deployed 512x288 input", "",
         "| seed | 640: C P/R/FP | 512x288 carried-over C | 512x288 re-selected (c0, pi, tau) | re-sel. B | re-sel. C | dFP [95% CI] | dR |",
         "|---|---|---|---|---|---|---|---|"]
    for x in rows:
        q = x["reselected"]
        L.append(f"| {x['seed']} | {f(x['at_640']['C'])} | {f(x['carried_over']['C'])} | ({q['c0']}, {q['pi']}, {q['tau']:.2f}) | "
                 f"{f(q['B'])} | {f(q['C'])} | {q['dFP']:+.3f} [{q['dFP_ci95'][0]:+.3f}, {q['dFP_ci95'][1]:+.3f}] | {q['dR']:+.3f} |")
    L += ["", f"Re-selected: C has fewer FP/img than B at {summ['reselected_C_fewer_fp']}/5 seeds "
          f"(CI excludes zero at {summ['reselected_fp_ci_excl_zero']}/5). C recall {summ['reselected_C_recall_range']} "
          f"vs carried-over {summ['carried_C_recall_range']}.",
          f"Seed-0 onboard config: {summ['seed0_deploy_config']}"]
    (OUT / "deploy_resolution.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
