#!/usr/bin/env python3
"""Session-cluster paired bootstrap for the rule-A comparison (C minus B).

The image bootstrap in twostage_rule_a.py treats the 189 test images as
independent. Every test image is its own audit group, but the 10 Jan test images
come from only two capture sessions (Jan Morning: 8, Jan Afternoon: 2), and Jan
drives most of the false-positive reduction. Here clusters are resampled
instead of images:
  * session: Jan Morning and Jan Afternoon are one cluster each; every ds0/ds1
    image is its own cluster (their capture sessions are not recorded);
  * jan_one: all Jan images form a single cluster (most conservative).
The B and C configurations are read from twostage_rule_a.json (nothing re-chosen).

Output: paper_results/analysis/cluster_bootstrap.{json,md}
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))
import two_stage_eval as ts  # noqa: E402
import twostage_rule_a as ra  # noqa: E402

N_BOOT = 2000
SEED = 42
OUT = ROOT / "paper_results" / "analysis"


def cluster_of(name: str, scheme: str) -> str:
    if name.startswith("Jan_"):
        if scheme == "jan_one":
            return "Jan"
        m = re.match(r"Jan_Jan_(Morning|Afternoon)_\d+", name)
        return m.group(0) if m else "Jan"
    return name


def paired_cluster(records, cfg_c, cfg_b, scheme):
    cc = ts.per_image_counts(records, cfg_c["yolo_conf"], cfg_c.get("cls_thr"), cfg_c.get("protect_conf", 1.01))
    cb = ts.per_image_counts(records, cfg_b["yolo_conf"], cfg_b.get("cls_thr"), cfg_b.get("protect_conf", 1.01))
    labels = [cluster_of(r["name"], scheme) for r in records]
    uniq = sorted(set(labels))
    members = [np.array([i for i, l in enumerate(labels) if l == u]) for u in uniq]
    rng = np.random.default_rng(SEED)
    d = {"fp_per_image": [], "precision": [], "recall": []}
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[k] for k in pick])
        mc, mb = ts.metrics_from_counts(cc[idx]), ts.metrics_from_counts(cb[idx])
        for k in d:
            d[k].append(mc[k] - mb[k])
    return {"n_clusters": len(uniq),
            **{k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()}}


def main():
    rule = json.loads((OUT / "twostage_rule_a.json").read_text(encoding="utf-8"))
    res = []
    for r in rule["seeds"]:
        test, _, _ = ra.records(r["seed"], "test")
        arms = r["rule_a"]["test_arms"]
        cfg_b, cfg_c = arms["B"]["cfg"], arms["C"]["cfg"]
        row = {"seed": r["seed"], "point_dFP": r["rule_a"]["point_C_minus_B"]["fp_per_image"],
               "point_dP": r["rule_a"]["point_C_minus_B"]["precision"],
               "image_ci_dFP": r["rule_a"]["paired_C_minus_B"]["fp_per_image"]["ci95"],
               "image_ci_dP": r["rule_a"]["paired_C_minus_B"]["precision"]["ci95"]}
        for scheme in ("session", "jan_one"):
            row[scheme] = paired_cluster(test, cfg_c, cfg_b, scheme)
        res.append(row)
    summ = {s: {"n_dFP_ci_excl_zero": sum(1 for r in res if r[s]["fp_per_image"][1] < 0),
                "n_dP_ci_excl_zero": sum(1 for r in res if r[s]["precision"][0] > 0)}
            for s in ("session", "jan_one")}
    out = {"script": "src/analysis/cluster_bootstrap.py", "n_boot": N_BOOT, "seed": SEED,
           "summary": summ, "seeds": res}
    (OUT / "cluster_bootstrap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    f = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"
    L = ["# Session-cluster paired bootstrap (C minus B, rule A)", "",
         "| seed | dFP/img | image CI | session CI | Jan-one-cluster CI | dP | image CI | session CI | Jan-one CI |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['seed']} | {r['point_dFP']:+.3f} | {f(r['image_ci_dFP'])} | {f(r['session']['fp_per_image'])} | "
                 f"{f(r['jan_one']['fp_per_image'])} | {r['point_dP']:+.3f} | {f(r['image_ci_dP'])} | "
                 f"{f(r['session']['precision'])} | {f(r['jan_one']['precision'])} |")
    L += ["", f"Session clusters: {res[0]['session']['n_clusters']}; Jan-one clusters: {res[0]['jan_one']['n_clusters']}.",
          f"dFP CI excludes zero: session {summ['session']['n_dFP_ci_excl_zero']}/5, Jan-one {summ['jan_one']['n_dFP_ci_excl_zero']}/5; "
          f"dP CI excludes zero: session {summ['session']['n_dP_ci_excl_zero']}/5, Jan-one {summ['jan_one']['n_dP_ci_excl_zero']}/5."]
    (OUT / "cluster_bootstrap.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
