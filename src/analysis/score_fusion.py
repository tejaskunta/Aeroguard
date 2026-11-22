#!/usr/bin/env python3
"""Learned score fusion instead of the hand-written keep rule (arm F).

Rule C keeps a proposal if s >= c0 and (s >= pi or p >= tau). Arm F instead fits, on the
VALIDATION proposals with s >= c0, a logistic regression that predicts whether a proposal is a
true positive from [logit s, logit p, logit s * logit p], and keeps a proposal if its fused
score >= t, with t the largest threshold whose validation recall stays within 0.005 of stage 1
at c0 (the same recall budget rule C uses). B is re-matched to F's validation recall.

(Temperature or Platt scaling of either score alone is monotone, so it cannot move a single
threshold's operating point; fusion is the calibration step that can.)

Compared on test: F vs its matched B, and F vs C, with paired image bootstraps; for the evaluated
models (main split) and the selection-free models (main split + 20 x 5 re-partitions).
Outputs: paper_results/analysis/score_fusion.{json,md}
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
from guard_veto import splits  # noqa: E402

OUT = ROOT / "paper_results" / "analysis"
N_BOOT, BOOT_SEED, EPS = 1000, 42, 1e-4


def logit(x):
    x = np.clip(x, EPS, 1 - EPS)
    return np.log(x / (1 - x))


def feats(d):
    a, b = logit(d["conf"]), logit(d["cls_p"])
    return [a, b, a * b]


def tp_labels(records, c0):
    X, y = [], []
    for r in records:
        dets = [d for d in r["dets"] if d["conf"] >= c0]
        order = sorted(range(len(dets)), key=lambda i: -dets[i]["conf"])
        hit_gt, lab = set(), [0] * len(dets)
        for i in order:
            best, bi = -1, 0.5
            for j, g in enumerate(r["gt"]):
                if j not in hit_gt:
                    v = ts.iou_xyxy(dets[i]["box"], g)
                    if v >= bi:
                        best, bi = j, v
            if best >= 0:
                hit_gt.add(best)
                lab[i] = 1
        for d, l in zip(dets, lab):
            X.append(feats(d))
            y.append(l)
    return np.array(X, float), np.array(y, float)


def fit_logreg(X, y, l2=1e-3, iters=50):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):                      # Newton-Raphson with a small ridge
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return lambda F: 1 / (1 + np.exp(-(np.hstack([np.ones((len(F), 1)), (F - mu) / sd]) @ w)))


def fused(records, c0, model):
    out = []
    for r in records:
        dets = [d for d in r["dets"] if d["conf"] >= c0]
        sc = model(np.array([feats(d) for d in dets], float)) if dets else []
        out.append({**r, "dets": [{**d, "conf": float(s)} for d, s in zip(dets, sc)]})
    return out


def pick_t(fval, base_recall, drop=0.005):
    best = 0.0
    for t in sorted({round(d["conf"], 4) for r in fval for d in r["dets"]}):
        if ts.evaluate(fval, t)["recall"] >= base_recall - drop:
            best = t
    return best


def paired(test_a, cfg_a, test_b, cfg_b):
    ca = ts.per_image_counts(test_a, cfg_a["yolo_conf"], cfg_a.get("cls_thr"), cfg_a.get("protect_conf", 1.01))
    cb = ts.per_image_counts(test_b, cfg_b["yolo_conf"], cfg_b.get("cls_thr"), cfg_b.get("protect_conf", 1.01))
    rng = np.random.default_rng(BOOT_SEED)
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(ca), len(ca))
        d.append(ts.metrics_from_counts(ca[i])["fp_per_image"] - ts.metrics_from_counts(cb[i])["fp_per_image"])
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def run(val, test, c0, cfg_c):
    X, y = tp_labels(val, c0)
    model = fit_logreg(X, y)
    fval, ftest = fused(val, c0, model), fused(test, c0, model)
    base = ts.evaluate(val, c0)["recall"]
    t = pick_t(fval, base)
    rec_f_val = ts.evaluate(fval, t)["recall"]
    b = ts.yolo_only_at_recall(val, rec_f_val)
    bconf = b["yolo_conf"] if b else c0
    F, B = ts.evaluate(ftest, t), ts.evaluate(test, bconf)
    C = ts.evaluate(test, cfg_c["yolo_conf"], cfg_c.get("cls_thr"), cfg_c.get("protect_conf", 1.01))
    return {"c0": c0, "t": t, "b_conf": bconf,
            "F": {k: F[k] for k in ("precision", "recall", "fp_per_image")},
            "B": {k: B[k] for k in ("precision", "recall", "fp_per_image")},
            "C": {k: C[k] for k in ("precision", "recall", "fp_per_image")},
            "dFP_F_B": F["fp_per_image"] - B["fp_per_image"], "dR_F_B": F["recall"] - B["recall"],
            "dFP_F_B_ci95": paired(ftest, {"yolo_conf": t}, test, {"yolo_conf": bconf}),
            "dFP_F_C": F["fp_per_image"] - C["fp_per_image"], "dR_F_C": F["recall"] - C["recall"],
            "dFP_F_C_ci95": paired(ftest, {"yolo_conf": t}, test, cfg_c)}


def cfg_from(r):
    if r.get("guard"):
        return {"yolo_conf": r["c0"]}
    return {"yolo_conf": r["c0"], "cls_thr": r["tau"], "protect_conf": 1.01 if r["pi"] in (None, "none") else float(r["pi"])}


def summ(rows):
    return {"n": len(rows), "F_fewer_fp_than_B": float(np.mean([r["dFP_F_B"] < 0 for r in rows])),
            "F_vs_B_ci_below": float(np.mean([r["dFP_F_B_ci95"][1] < 0 for r in rows])),
            "F_vs_B_ci_above": float(np.mean([r["dFP_F_B_ci95"][0] > 0 for r in rows])),
            "F_fewer_fp_than_C": float(np.mean([r["dFP_F_C"] < 0 for r in rows])),
            "F_vs_C_ci_below": float(np.mean([r["dFP_F_C_ci95"][1] < 0 for r in rows])),
            "F_vs_C_ci_above": float(np.mean([r["dFP_F_C_ci95"][0] > 0 for r in rows])),
            "mean_dFP_F_C": float(np.mean([r["dFP_F_C"] for r in rows])),
            "mean_dR_F_C": float(np.mean([r["dR_F_C"] for r in rows]))}


def main():
    res = {"script": "src/analysis/score_fusion.py"}
    rule_a = json.loads((OUT / "twostage_rule_a.json").read_text(encoding="utf-8"))
    ev = []
    for s in rule_a["seeds"]:
        val, _, _ = ra.records(s["seed"], "val")
        test, _, _ = ra.records(s["seed"], "test")
        cfg_c = s["rule_a"]["test_arms"]["C"]["cfg"]
        ev.append({"seed": s["seed"], **run(val, test, s["c0"], cfg_c)})
        print("evaluated", s["seed"], round(ev[-1]["dFP_F_B"], 3), round(ev[-1]["dFP_F_C"], 3), flush=True)
    res["evaluated_main"] = ev
    ind = json.loads((OUT / "indep_pipelines.json").read_text(encoding="utf-8"))
    sf = []
    for r in ind["main"]:
        v, t = ip.recs(r["seed"])
        sf.append({"seed": r["seed"], **run(v, t, r["c0"], cfg_from(r))})
        print("selection-free", r["seed"], round(sf[-1]["dFP_F_B"], 3), round(sf[-1]["dFP_F_C"], 3), flush=True)
    res["selection_free_main"] = sf
    gmap, smap = rp.load_groups()
    pools = {s: sum(ip.recs(s), []) for s in ip.SEEDS}
    sp = splits([r["name"] for r in pools[0]], gmap, smap)
    reps = []
    for r in ind["repartition_runs"]:
        pool = pools[r["seed"]]
        v = [x for x in pool if gmap[x["name"]] in sp[r["split"]]]
        t = [x for x in pool if gmap[x["name"]] not in sp[r["split"]]]
        reps.append({"split": r["split"], "seed": r["seed"], **run(v, t, r["c0"], cfg_from(r))})
    res["selection_free_repartition"] = summ(reps)
    res["selection_free_repartition_runs"] = reps
    res["evaluated_main_summary"] = summ(ev)
    res["selection_free_main_summary"] = summ(sf)
    (OUT / "score_fusion.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Learned score fusion (F) vs rule C and matched single-stage B", "",
         "| set | F fewer FP than B | F sig. better/worse than B | F fewer FP than C | F sig. better/worse than C | mean dFP F-C | mean dR F-C |",
         "|---|---|---|---|---|---|---|"]
    for name, k in (("evaluated, main", "evaluated_main_summary"), ("selection-free, main", "selection_free_main_summary"),
                    ("selection-free, 20x5 re-partitions", "selection_free_repartition")):
        m = res[k]
        L.append(f"| {name} | {m['F_fewer_fp_than_B']:.0%} | {m['F_vs_B_ci_below']:.0%} / {m['F_vs_B_ci_above']:.0%} | "
                 f"{m['F_fewer_fp_than_C']:.0%} | {m['F_vs_C_ci_below']:.0%} / {m['F_vs_C_ci_above']:.0%} | "
                 f"{m['mean_dFP_F_C']:+.3f} | {m['mean_dR_F_C']:+.4f} |")
    (OUT / "score_fusion.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
