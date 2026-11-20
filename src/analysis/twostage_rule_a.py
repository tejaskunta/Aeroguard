#!/usr/bin/env python3
"""Two-stage evaluation under the revised validation-only selection rule ("rule A").

Why a revision
--------------
The primary protocol (src/pipeline/phase5_pipeline.py) fed stage 2 with stage-1
proposals at a FIXED conf c0 = 0.05 for every seed, while the single-stage arms
used each detector's own validation-chosen confidence. At seeds 2 and 4 that
detector confidence (0.21, 0.125) is ABOVE 0.05, so the two-stage arm was asked
to clean a larger, dirtier proposal pool than the baseline ever saw, and it
regressed (see src/analysis/a4_s4_conf_diagnostic.py).

Rule A removes that asymmetry, using validation data only:
  * c0  = the detector's own validation-chosen deploy confidence (arm A conf);
  * for each protection threshold pi in {0.4, 0.6, 0.8, none}: tau = largest
    classifier threshold whose VAL recall stays within 0.005 of stage-1 recall
    (same rule as the primary run, ts.pick_cls_threshold);
  * choose the (pi, tau) with the lowest VAL FP/image (same tie-break as primary);
  * guard: if the chosen two-stage point does not lower VAL FP/image versus
    stage 1 at c0, fall back to single-stage (no classifier).
  * arm B = YOLO-only threshold chosen on VAL to match the two-stage VAL recall.

This rule was written AFTER the seed-4 regression was seen, so it is reported
as a protocol revision, alongside the primary-rule numbers, never instead of them.

Also reported (disclosure):
  * the primary-rule numbers, recomputed from the same records (sanity check);
  * a classifier-off control: YOLO-only at conf >= max(c0, pi);
  * an ORACLE comparison on test: minimum FP at a given TP count for YOLO-only
    (any threshold) versus the two-stage family at the chosen (c0, pi) (any tau).
    The oracle uses test labels to pick thresholds and is NOT a deployable
    result; it shows whether the two-stage curve dominates.

Inputs (no GPU, no images): paper_results/stage2/s2_ratio1_s{0..4}/raw_preds_{val,test}.json
(seed 1 from s2_ratio1_s1_conf001/ when present, because its arm-A conf 0.01 is
below the 0.02 floor of the original dump), paper_results/twostage/<seed>/test_report.json
for the arm-A confidences.

Outputs: paper_results/analysis/twostage_rule_a.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.stdout.reconfigure(encoding="utf-8")
import two_stage_eval as ts  # noqa: E402

PR = ROOT / "paper_results"
OUT = PR / "analysis"
SEEDS = {0: "s0", 1: "s1_aligned", 2: "s2_aligned", 3: "s3", 4: "s4"}
PROTECT_GRID = [0.4, 0.6, 0.8, None]
MAX_RECALL_DROP = 0.005
PRIMARY_C0 = 0.05
N_BOOT = 2000
BOOT_SEED = 42
SOURCES = ("ds0", "ds1", "Jan")
TP_TARGETS = (243, 245, 246)


def jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def records(seed: int, split: str):
    """Return (records, path, dump_conf). dump_conf is the proposal floor the records were built at."""
    alt = PR / "stage2" / f"s2_ratio1_s{seed}_conf001" / f"raw_preds_{split}.json"
    base = PR / "stage2" / f"s2_ratio1_s{seed}" / f"raw_preds_{split}.json"
    p, floor = (alt, 0.01) if alt.exists() else (base, 0.02)
    return jload(p), str(p.relative_to(ROOT)).replace("\\", "/"), floor


def source_of(name: str) -> str:
    return name.split("_")[0]


def select(val, c0):
    """Primary selection rule at stage-1 conf c0 (validation only)."""
    s1 = ts.evaluate(val, c0)
    cands = []
    for P in PROTECT_GRID:
        protect = 1.01 if P is None else float(P)
        tau = ts.pick_cls_threshold(val, c0, protect, MAX_RECALL_DROP)
        m = ts.evaluate(val, c0, tau, protect)
        cands.append({"pi": "none" if P is None else P, "protect": protect, "tau": tau,
                      "val_recall": m["recall"], "val_precision": m["precision"],
                      "val_fp_per_image": m["fp_per_image"],
                      "recall_drop": s1["recall"] - m["recall"]})
    ok = [c for c in cands if c["recall_drop"] <= MAX_RECALL_DROP + 1e-9] or \
        [max(cands, key=lambda c: c["val_recall"])]
    chosen = min(ok, key=lambda c: (c["val_fp_per_image"],
                                    -float(c["pi"] if c["pi"] != "none" else 0)))
    return s1, cands, chosen


def arm_b_conf(val, cfg_c):
    two = ts.evaluate(val, cfg_c["yolo_conf"], cfg_c.get("cls_thr"), cfg_c.get("protect_conf", 1.01))
    b = ts.yolo_only_at_recall(val, two["recall"])
    return b["yolo_conf"] if b else cfg_c["yolo_conf"]


def slim(m):
    keys = ("tp", "fp", "fn", "precision", "recall", "f2", "fp_per_image",
            "img_tp", "img_fp", "img_fn", "img_tn")
    return {k: m[k] for k in keys}


def per_source(test, cfg):
    out = {}
    for s in SOURCES:
        sub = [r for r in test if source_of(r["name"]) == s]
        if sub:
            out[s] = slim(ts.evaluate(sub, cfg["yolo_conf"], cfg.get("cls_thr"),
                                      cfg.get("protect_conf", 1.01)))
            out[s]["n_images"] = len(sub)
    return out


def min_fp_at_tp(points, target):
    ok = [fp for tp, fp in points if tp >= target]
    return min(ok) if ok else None


def oracle(test, c0, protect):
    """Test-label oracle: (tp, fp) along each curve. NOT deployable."""
    confs = sorted({d["conf"] for r in test for d in r["dets"] if d["conf"] >= c0})
    yolo = []
    for t in confs:
        m = ts.evaluate(test, t)
        yolo.append((m["tp"], m["fp"]))
    taus = sorted({round(d["cls_p"], 4) for r in test for d in r["dets"]
                   if c0 <= d["conf"] < protect})
    two = []
    for tau in [0.0] + taus + [1.01]:
        m = ts.evaluate(test, c0, tau, protect)
        two.append((m["tp"], m["fp"]))
    return yolo, two


def run_seed(seed: int, tag: str):
    val, val_src, floor = records(seed, "val")
    test, test_src, _ = records(seed, "test")
    rep = jload(PR / "twostage" / tag / "test_report.json")
    arm_a = float(rep["arm_a_conf"])
    c0 = arm_a
    c0_note = None
    if arm_a < floor - 1e-6:
        c0 = round(floor, 4)
        c0_note = f"arm-A conf {arm_a} is below the record floor {floor}; used c0={c0}"

    out = {"seed": seed, "twostage_dir": tag, "records": {"val": val_src, "test": test_src},
           "dump_conf": floor, "arm_a_conf": arm_a, "c0": c0, "c0_note": c0_note}

    # ---- primary rule, recomputed (sanity check vs committed test_report.json)
    _, _, ch_p = select(val, PRIMARY_C0)
    cfg_cp = {"yolo_conf": PRIMARY_C0, "cls_thr": ch_p["tau"], "protect_conf": ch_p["protect"]}
    b_p = arm_b_conf(val, cfg_cp)
    out["primary_recomputed"] = {
        "chosen": ch_p, "arm_b_conf": b_p,
        "B": slim(ts.evaluate(test, b_p)),
        "C": slim(ts.evaluate(test, **cfg_cp)),
        "committed_C": {k: rep["arms"]["C_two_stage"][k] for k in ("precision", "recall", "fp_per_image")},
        "committed_B": {k: rep["arms"]["B_yolo_only_matched_recall"][k]
                        for k in ("precision", "recall", "fp_per_image")},
    }

    # ---- rule A
    s1_val, cands, ch = select(val, c0)
    cfg_c = {"yolo_conf": c0, "cls_thr": ch["tau"], "protect_conf": ch["protect"]}
    guard_fallback = ch["val_fp_per_image"] >= s1_val["fp_per_image"] - 1e-12
    if guard_fallback:
        cfg_c = {"yolo_conf": c0, "cls_thr": None, "protect_conf": 1.01}
    b = arm_b_conf(val, cfg_c)
    cfg_a = {"yolo_conf": arm_a if arm_a >= floor - 1e-6 else c0}
    cfg_b = {"yolo_conf": b}
    cfg_off = {"yolo_conf": max(c0, ch["protect"]) if ch["pi"] != "none" else c0}

    arms = {}
    for name, cfg in (("A", cfg_a), ("B", cfg_b), ("C", cfg_c), ("classifier_off", cfg_off)):
        m = ts.evaluate(test, cfg["yolo_conf"], cfg.get("cls_thr"), cfg.get("protect_conf", 1.01))
        ci = ts.bootstrap(test, cfg["yolo_conf"], cfg.get("cls_thr"), cfg.get("protect_conf", 1.01),
                          n_boot=N_BOOT, seed=BOOT_SEED)
        arms[name] = {"cfg": cfg, **slim(m), **ci}
    out["rule_a"] = {
        "val_stage1": slim(s1_val), "val_sweep": cands, "chosen": ch,
        "guard_fallback_to_single_stage": guard_fallback,
        "val_two_stage": slim(ts.evaluate(val, cfg_c["yolo_conf"], cfg_c.get("cls_thr"),
                                          cfg_c.get("protect_conf", 1.01))),
        "val_classifier_off": slim(ts.evaluate(val, cfg_off["yolo_conf"])),
        "val_recall_lost_by_classifier_off": s1_val["recall"] - ts.evaluate(val, cfg_off["yolo_conf"])["recall"],
        "test_arms": arms,
        # point estimates (C minus B on the full test set); the bootstrap below gives the CI
        "point_C_minus_B": {k: arms["C"][k] - arms["B"][k] for k in ("precision", "recall", "fp_per_image")},
        "point_C_minus_B_excluding_Jan": (lambda sub: {
            k: (ts.evaluate(sub, cfg_c["yolo_conf"], cfg_c.get("cls_thr"), cfg_c.get("protect_conf", 1.01))[k]
                - ts.evaluate(sub, cfg_b["yolo_conf"])[k]) for k in ("precision", "recall", "fp_per_image")})(
            [r for r in test if source_of(r["name"]) != "Jan"]),
        "paired_C_minus_B": ts.paired_bootstrap_diff(test, cfg_c, cfg_b, n_boot=N_BOOT, seed=BOOT_SEED),
        "paired_C_minus_A": ts.paired_bootstrap_diff(test, cfg_c, cfg_a, n_boot=N_BOOT, seed=BOOT_SEED),
        "per_source": {k: per_source(test, cfg) for k, cfg in
                       (("A", cfg_a), ("B", cfg_b), ("C", cfg_c))},
    }

    # ---- oracle disclosure (test labels pick thresholds; not deployable)
    yolo_pts, two_pts = oracle(test, c0, ch["protect"])
    out["oracle_test"] = {
        "note": "test-label oracle; NOT a deployable result",
        "min_fp_at_tp": {str(t): {"yolo": min_fp_at_tp(yolo_pts, t),
                                  "two_stage": min_fp_at_tp(two_pts, t)} for t in TP_TARGETS},
        "two_stage_at_its_test_tp": {
            "tp": arms["C"]["tp"], "fp": arms["C"]["fp"],
            "yolo_min_fp_at_same_tp": min_fp_at_tp(yolo_pts, arms["C"]["tp"])},
        "curve_yolo": yolo_pts, "curve_two_stage": two_pts,
    }
    return out


def fmt(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def write_md(res, path: Path):
    L = ["# Two-stage results under the revised validation-only rule (rule A)", "",
         "Generated by `src/analysis/twostage_rule_a.py` from saved raw predictions. "
         "Rule A sets stage-1 conf c0 to each detector's own val-chosen deploy conf; "
         "(pi, tau) chosen on val; guard falls back to single-stage if val FP/img does not improve. "
         "This rule was defined after the seed-4 regression under the primary rule (c0=0.05) "
         "and is a protocol revision.", "",
         "## Test arms (P / R / FP-per-image)", "",
         "| seed | c0 | pi, tau | A | B (conf) | C two-stage | classifier-off | dP C-B [95% CI] | dFP/img C-B [95% CI] | dR C-B |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["seeds"]:
        a = r["rule_a"]
        t = a["test_arms"]
        d = a["paired_C_minus_B"]
        pt = a["point_C_minus_B"]
        s = lambda m: f"{m['precision']:.3f}/{m['recall']:.3f}/{m['fp_per_image']:.3f}"
        L.append(f"| {r['seed']} | {r['c0']} | {a['chosen']['pi']}, {a['chosen']['tau']:.2f}"
                 f"{' (guard)' if a['guard_fallback_to_single_stage'] else ''} | {s(t['A'])} | "
                 f"{s(t['B'])} ({t['B']['cfg']['yolo_conf']:.3f}) | {s(t['C'])} | {s(t['classifier_off'])} | "
                 f"{pt['precision']:+.3f} [{d['precision']['ci95'][0]:+.3f}, {d['precision']['ci95'][1]:+.3f}] | "
                 f"{pt['fp_per_image']:+.3f} [{d['fp_per_image']['ci95'][0]:+.3f}, {d['fp_per_image']['ci95'][1]:+.3f}] | "
                 f"{pt['recall']:+.3f} |")
    L += ["", "Differences are point estimates (C minus B on the full test set); intervals are "
          "paired image-bootstrap percentile 95% CIs."]
    L += ["", "## Per-source FP counts (B -> C) and TP (B -> C)", "",
          "| seed | ds0 FP | ds1 FP | Jan FP | ds0 TP | ds1 TP | Jan TP |", "|---|---|---|---|---|---|---|"]
    for r in res["seeds"]:
        ps = r["rule_a"]["per_source"]
        row = [str(r["seed"])]
        for k in ("fp", "tp"):
            for s in SOURCES:
                row.append(f"{ps['B'][s][k]} -> {ps['C'][s][k]}")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## Oracle disclosure (test labels choose thresholds; not deployable)", "",
          "| seed | " + " | ".join(f"min FP @ TP>={t} (YOLO / 2-stage)" for t in TP_TARGETS)
          + " | C at its TP: FP vs YOLO min FP |", "|---|" + "---|" * (len(TP_TARGETS) + 1)]
    for r in res["seeds"]:
        o = r["oracle_test"]
        cells = [f"{o['min_fp_at_tp'][str(t)]['yolo']} / {o['min_fp_at_tp'][str(t)]['two_stage']}"
                 for t in TP_TARGETS]
        w = o["two_stage_at_its_test_tp"]
        L.append(f"| {r['seed']} | " + " | ".join(cells) +
                 f" | TP {w['tp']}: {w['fp']} vs {w['yolo_min_fp_at_same_tp']} |")
    L += ["", "## Sanity check: primary rule recomputed vs committed test_report.json (C arm)", "",
          "| seed | recomputed C P/R/FP | committed C P/R/FP | recomputed B | committed B |", "|---|---|---|---|---|"]
    for r in res["seeds"]:
        p = r["primary_recomputed"]
        s = lambda m: f"{m['precision']:.3f}/{m['recall']:.3f}/{m['fp_per_image']:.3f}"
        L.append(f"| {r['seed']} | {s(p['C'])} | {s(p['committed_C'])} | {s(p['B'])} | {s(p['committed_B'])} |")
    sm = res["summary"]
    L += ["", "## Summary", "",
          f"- C beats B on FP/img with CI excluding zero at {sm['n_fp_ci_excl_zero']}/5 seeds.",
          f"- FP/img reduction C vs B: {sm['fp_reduction_abs_range'][0]:.3f}-{sm['fp_reduction_abs_range'][1]:.3f} "
          f"({100*sm['fp_reduction_rel_range'][0]:.0f}-{100*sm['fp_reduction_rel_range'][1]:.0f}%).",
          f"- dP range {sm['dP_range'][0]:+.3f} to {sm['dP_range'][1]:+.3f}; mean recall cost {sm['mean_recall_cost']:.4f}.",
          f"- Oracle: at C's own test TP, YOLO-only (test-tuned) has fewer FP at {sm['oracle_yolo_better_count']}/5 seeds."]
    for r in res["seeds"]:
        if r["c0_note"]:
            L.append(f"- seed {r['seed']}: {r['c0_note']}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    seeds = [run_seed(s, tag) for s, tag in SEEDS.items()]
    d_fp = [r["rule_a"]["paired_C_minus_B"]["fp_per_image"] for r in seeds]
    b_fp = [r["rule_a"]["test_arms"]["B"]["fp_per_image"] for r in seeds]
    c_fp = [r["rule_a"]["test_arms"]["C"]["fp_per_image"] for r in seeds]
    dp = [r["rule_a"]["paired_C_minus_B"]["precision"]["mean_diff"] for r in seeds]
    dr = [r["rule_a"]["test_arms"]["C"]["recall"] - r["rule_a"]["test_arms"]["B"]["recall"] for r in seeds]
    red_abs = [b - c for b, c in zip(b_fp, c_fp)]
    red_rel = [(b - c) / b if b else 0.0 for b, c in zip(b_fp, c_fp)]
    orc = [r["oracle_test"]["two_stage_at_its_test_tp"] for r in seeds]
    summary = {
        "n_fp_ci_excl_zero": sum(1 for d in d_fp if d["ci95"][1] < 0),
        "n_dP_ci_excl_zero": sum(1 for r in seeds
                                 if r["rule_a"]["paired_C_minus_B"]["precision"]["ci95"][0] > 0),
        "fp_reduction_abs_range": [min(red_abs), max(red_abs)],
        "fp_reduction_rel_range": [min(red_rel), max(red_rel)],
        "dP_range": [min(dp), max(dp)],
        "recall_cost_per_seed": [-x for x in dr],
        "mean_recall_cost": float(-np.mean(dr)),
        "oracle_yolo_better_count": sum(1 for o in orc if o["yolo_min_fp_at_same_tp"] is not None
                                        and o["yolo_min_fp_at_same_tp"] < o["fp"]),
        "guard_fallbacks": [r["seed"] for r in seeds if r["rule_a"]["guard_fallback_to_single_stage"]],
        "dP_point_range": [min(r["rule_a"]["point_C_minus_B"]["precision"] for r in seeds),
                           max(r["rule_a"]["point_C_minus_B"]["precision"] for r in seeds)],
        "seed_level_dFP": (lambda v: {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                                      "t95": [float(np.mean(v) - 2.776 * np.std(v, ddof=1) / np.sqrt(len(v))),
                                              float(np.mean(v) + 2.776 * np.std(v, ddof=1) / np.sqrt(len(v)))]})(
            [r["rule_a"]["point_C_minus_B"]["fp_per_image"] for r in seeds]),
        "jan_share_of_fp_reduction": [
            (r["rule_a"]["per_source"]["B"]["Jan"]["fp"] - r["rule_a"]["per_source"]["C"]["Jan"]["fp"])
            / max(1, r["rule_a"]["test_arms"]["B"]["fp"] - r["rule_a"]["test_arms"]["C"]["fp"]) for r in seeds],
        "excluding_Jan_point_dFP": [r["rule_a"]["point_C_minus_B_excluding_Jan"]["fp_per_image"] for r in seeds],
        "val_recall_lost_by_classifier_off": [r["rule_a"]["val_recall_lost_by_classifier_off"] for r in seeds],
        "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
    }
    res = {"script": "src/analysis/twostage_rule_a.py", "kind": "protocol revision (post-hoc rule)",
           "summary": summary, "seeds": seeds}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "twostage_rule_a.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_md(res, OUT / "twostage_rule_a.md")
    print((OUT / "twostage_rule_a.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
