#!/usr/bin/env python3
"""Sensitivity of the main two-stage results to the Jan video-frame overlap (jan_frame_overlap.py).

Six of the ten Jan test frames (and 24 of 42 Jan validation frames) show >= 50 % of the same ground as
a training frame of the same AMLID video. Settings, for the evaluated (5 seeds, rule A with the
paper's c0) and the selection-free pipelines (5 seeds, recall-first c0):
  full        paper setting (reproduces the committed numbers)
  test_clean  thresholds as selected, overlapping test frames removed from the test set
  both_clean  overlapping frames removed from validation too, thresholds re-selected
  no_jan      every Jan frame removed from the test set (thresholds as selected)
Outputs paper_results/analysis/leak_sensitivity.{json,md}.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))
import two_stage_eval as ts  # noqa: E402
import twostage_rule_a as ra  # noqa: E402
import twostage_repartition as rp  # noqa: E402
import indep_pipelines as ip  # noqa: E402

OUT = ROOT / "paper_results" / "analysis"
ov = json.load(open(OUT / "jan_frame_overlap.json"))
LEAK = {Path(x["image"]).name for x in ov if x["coverage"] >= 0.5}


def evaluate(val, test, cfg_c, cfg_b):
    B = ts.evaluate(test, cfg_b["yolo_conf"])
    C = ts.evaluate(test, cfg_c["yolo_conf"], cfg_c.get("cls_thr"), cfg_c.get("protect_conf", 1.01))
    pb = ts.paired_bootstrap_diff(test, cfg_c, cfg_b, n_boot=2000, seed=ra.BOOT_SEED)
    return {"n_test": len(test), "B": ra.slim(B), "C": ra.slim(C),
            "dFP": C["fp_per_image"] - B["fp_per_image"],
            "dFP_rel": (C["fp_per_image"] - B["fp_per_image"]) / B["fp_per_image"] if B["fp_per_image"] else 0.0,
            "dR": C["recall"] - B["recall"], "ci": pb["fp_per_image"]["ci95"]}


def cfgs_evaluated(val, seed):
    rep = json.load(open(ROOT / "paper_results/twostage" / ra.SEEDS[seed] / "test_report.json"))
    _, _, floor = ra.records(seed, "val")
    c0 = max(float(rep["arm_a_conf"]), round(floor, 4))
    s1, _, ch = ra.select(val, c0)
    cfg_c = {"yolo_conf": c0, "cls_thr": ch["tau"], "protect_conf": ch["protect"]}
    if ch["val_fp_per_image"] >= s1["fp_per_image"] - 1e-12:
        cfg_c = {"yolo_conf": c0, "cls_thr": None, "protect_conf": 1.01}
    return cfg_c, {"yolo_conf": ra.arm_b_conf(val, cfg_c)}


def cfgs_selfree(val, seed):
    r = rp.run_one(val, val, ip.FLOOR)
    return r["_cfg_c"], r["_cfg_b"]


def drop(recs, names):
    return [r for r in recs if r["name"] not in names]


def main():
    res = {"leaked_test": sorted(n for n in LEAK if any(x["split"] == "test" and Path(x["image"]).name == n for x in ov)),
           "n_leaked_valid": sum(1 for x in ov if x["split"] == "valid" and x["coverage"] >= 0.5), "rows": []}
    for pipe in ("evaluated", "selection_free"):
        for k in range(5):
            if pipe == "evaluated":
                val, test = ra.records(k, "val")[0], ra.records(k, "test")[0]
                get = cfgs_evaluated
            else:
                val, test = ip.recs(k)
                get = cfgs_selfree
            jan = {r["name"] for r in test if ra.source_of(r["name"]).startswith("Jan")}
            cc, cb = get(val, k)
            row = {"pipeline": pipe, "seed": k,
                   "full": evaluate(val, test, cc, cb),
                   "test_clean": evaluate(val, drop(test, LEAK), cc, cb),
                   "no_jan": evaluate(val, drop(test, jan), cc, cb)}
            vc = drop(val, LEAK)
            cc2, cb2 = get(vc, k)
            row["both_clean"] = evaluate(vc, drop(test, LEAK), cc2, cb2)
            res["rows"].append(row)
            print(pipe, k, {s: round(row[s]["dFP"], 3) for s in ("full", "test_clean", "both_clean", "no_jan")}, flush=True)
    json.dump(res, open(OUT / "leak_sensitivity.json", "w"), indent=1)
    L = ["# Main results with the Jan frames that overlap training frames removed", "",
         f"Overlapping frames (>= 50 % shared ground with a training frame): test {len(res['leaked_test'])}, "
         f"validation {res['n_leaked_valid']}.", "",
         "| pipeline | seed | setting | test images | B P/R/FP | C P/R/FP | C-B FP/img [95% CI] | rel. |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        for s in ("full", "test_clean", "both_clean", "no_jan"):
            e = r[s]
            f = lambda m: f"{m['precision']:.3f} / {m['recall']:.3f} / {m['fp_per_image']:.3f}"
            L.append(f"| {r['pipeline']} | {r['seed']} | {s} | {e['n_test']} | {f(e['B'])} | {f(e['C'])} | "
                     f"{e['dFP']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}] | {100 * e['dFP_rel']:+.0f}% |")
    L += ["", "| pipeline | setting | seeds with C < B | CI excludes 0 (C better) | median rel. |", "|---|---|---|---|---|"]
    for pipe in ("evaluated", "selection_free"):
        for s in ("full", "test_clean", "both_clean", "no_jan"):
            es = [r[s] for r in res["rows"] if r["pipeline"] == pipe]
            rel = sorted(e["dFP_rel"] for e in es)
            L.append(f"| {pipe} | {s} | {sum(e['dFP'] < 0 for e in es)}/5 | {sum(e['ci'][1] < 0 for e in es)}/5 | "
                     f"{100 * rel[2]:+.0f}% |")
    (OUT / "leak_sensitivity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-10:]))


if __name__ == "__main__":
    main()
