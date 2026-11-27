#!/usr/bin/env python3
"""Cheap verifier variants on existing proposals (CPU only), selection-free pipelines, seeds 0-2.

  mnv3        MobileNet verifier, raw scores (paper setting)
  mnv3_ecdf   MobileNet, scores as percentiles of its training-crop scores
  dino_ecdf   frozen DINOv2 + MLP head, percentile scores
  ens         mean of the two percentile scores (boxes matched by IoU >= 0.9; same detector weights)
  mnv3_small  MobileNet, but boxes < 16 px (longest side) bypass the verifier (cls_p := 1)
  ens_small   ensemble + the same small-box bypass
Rule A re-selected on validation for each variant; 20 grouped re-partitions per seed.
Decision rule set in advance: fully fine-tuning DINOv2 is worth GPU time only if `ens` beats `mnv3`
(fewer FP at matched recall in most re-partitions).
Outputs paper_results/analysis/verifier_variants.{json,md}.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "common"), str(ROOT / "src" / "analysis")]
import hardneg_matched as hm  # noqa: E402

PR = ROOT / "paper_results"
SMALL = 16.0


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def ensemble(ra, rb):
    """Mean of cls_p over boxes matched by IoU; unmatched boxes in ra keep their own score."""
    out = copy.deepcopy(ra)
    bymap = {r["name"]: r for r in rb}
    n_un = 0
    for r in out:
        other = bymap[r["name"]]["dets"]
        for d in r["dets"]:
            m = max(other, key=lambda o: iou(d["box"], o["box"]), default=None)
            if m is not None and iou(d["box"], m["box"]) >= 0.9:
                d["cls_p"] = 0.5 * (d["cls_p"] + m["cls_p"])
            else:
                n_un += 1
    return out, n_un


def bypass_small(recs):
    out = copy.deepcopy(recs)
    for r in out:
        for d in r["dets"]:
            b = d["box"]
            if max(b[2] - b[0], b[3] - b[1]) < SMALL:
                d["cls_p"] = 1.0
    return out


def main():
    res = {"rows": [], "repartition": {}}
    pools = {}
    for k in (0, 1, 2):
        D = PR / "stage2_dino" / f"s{k}"
        v = {"mnv3": (jl(PR / f"stage2_indep/s{k}/raw_preds_val.json"), jl(PR / f"stage2_indep/s{k}/raw_preds_test.json")),
             "mnv3_ecdf": (jl(D / "mnv3_ecdf/raw_preds_val.json"), jl(D / "mnv3_ecdf/raw_preds_test.json")),
             "dino_ecdf": (jl(D / "mlp_ecdf/raw_preds_val.json"), jl(D / "mlp_ecdf/raw_preds_test.json"))}
        ev, uv = ensemble(v["mnv3_ecdf"][0], v["dino_ecdf"][0])
        et, ut = ensemble(v["mnv3_ecdf"][1], v["dino_ecdf"][1])
        v["ens"] = (ev, et)
        v["mnv3_small"] = (bypass_small(v["mnv3"][0]), bypass_small(v["mnv3"][1]))
        v["ens_small"] = (bypass_small(ev), bypass_small(et))
        for tag, (val, test) in v.items():
            r, _, _ = hm.main_split(val, test)
            res["rows"].append({"seed": k, "variant": tag, "B": r["B"], "C": r["C"], "dFP": r["dFP"],
                                "ci": r["dFP_ci95"], "tau": r["tau"], "pi": r["pi"], "guard": r["guard"],
                                "unmatched": (uv, ut) if tag.startswith("ens") else None})
            pools.setdefault(tag, {})[k] = val + test
            print(k, tag, f"dFP {r['dFP']:+.3f} [{r['dFP_ci95'][0]:+.3f}, {r['dFP_ci95'][1]:+.3f}]", flush=True)
    for tag, by_seed in pools.items():
        runs = []
        for k, pool in by_seed.items():
            _, rr = hm.repartitions({k: pool})
            runs += rr
        res["repartition"][tag] = {
            "n": len(runs), "C_fewer": float(np.mean([x["dFP"] < 0 for x in runs])),
            "C_sig_better": float(np.mean([x["ci"][1] < 0 for x in runs])),
            "C_sig_worse": float(np.mean([x["ci"][0] > 0 for x in runs])),
            "median_rel": float(-np.median([x["dFP_rel"] for x in runs])),
            "mean_C_fp": float(np.mean([x["C_fp"] for x in runs])), "mean_B_fp": float(np.mean([x["B_fp"] for x in runs])),
            "mean_dR": float(np.mean([x["dR"] for x in runs])), "C_fp_by_run": [x["C_fp"] for x in runs]}
    base = res["repartition"]["mnv3"]["C_fp_by_run"]
    for tag, r in res["repartition"].items():
        r["C_below_mnv3_C"] = float(np.mean([a < b for a, b in zip(r["C_fp_by_run"], base)]))
    (PR / "analysis" / "verifier_variants.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Verifier variants (selection-free pipelines, seeds 0-2)", "",
         "| seed | variant | B P/R/FP | C P/R/FP | C-B [CI] | tau | pi | guard |", "|---|---|---|---|---|---|---|---|"]
    f = lambda m: f"{m['precision']:.3f} / {m['recall']:.3f} / {m['fp_per_image']:.3f}"
    for r in res["rows"]:
        L.append(f"| {r['seed']} | {r['variant']} | {f(r['B'])} | {f(r['C'])} | {r['dFP']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | "
                 f"{r['tau']:.2f} | {r['pi']} | {r['guard']} |")
    L += ["", "## 20 grouped re-partitions x 3 seeds", "",
          "| variant | C < B | C sig. better | C sig. worse | median reduction | mean FP B / C | mean dR | C below MobileNet C |",
          "|---|---|---|---|---|---|---|---|"]
    for tag, r in res["repartition"].items():
        L.append(f"| {tag} | {r['C_fewer']:.0%} | {r['C_sig_better']:.0%} | {r['C_sig_worse']:.0%} | {r['median_rel']:.0%} | "
                 f"{r['mean_B_fp']:.3f} / {r['mean_C_fp']:.3f} | {r['mean_dR']:+.4f} | {r['C_below_mnv3_C']:.0%} |")
    (PR / "analysis" / "verifier_variants.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-9:]))


if __name__ == "__main__":
    main()
