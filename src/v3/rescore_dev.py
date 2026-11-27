#!/usr/bin/env python3
"""Plan Step 3: re-score existing models with the frozen v3 rule on DEV data only, then Gate 1.

Models: BASE s0-4 (PC), R s0 (PC), hnbg s0 (Kaggle T4: cross-track, shown for reference only), and the
paper's two-stage pipeline (seed 0, MobileNet verifier, rule-A tau/pi chosen on val) as a secondary row.
Sets: v2 test (heavily reused -> development only), grass dev, SULAND test_iid dev, SULAND test_ood dev.
Each model's threshold is chosen on v2 val (largest conf with box recall >= 0.95; no fallback).
Also the "operating-point trap": the same models at the OLD rule (val target 0.97 with silent fallback
to 0.95, 0.005 grid), which produced the 0.96 -> 0.12 claim.
Gate 1 (FINAL_PLAN §4, applied literally on the pooled grass + SULAND dev images):
  pass  <=>  FP/img(R s0) < FP/img(BASE s0)  and  min(BASE s0-4) <= FP/img(R s0) <= max(BASE s0-4)
Outputs paper_results/v3/dev_scores.{json,md}.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import dump as D  # noqa: E402
import protocol as P  # noqa: E402
import twostage_repartition as rp  # noqa: E402

SETS = ("v2_test", "grass_dev", "suland_iid_dev", "suland_ood_dev")
PC = ["base_s0", "base_s1", "base_s2", "base_s3", "base_s4", "R_s0"]
REF = ["hnbg_s0"]


def score(model):
    ck = D.choose_ckpt(model)
    val = D.get(model, ck, "v2_valid")
    t = P.thr95(val)
    assert t is not None and P.point(val, t)["recall"] >= 0.95, f"{model}: val recall 0.95 not reached"
    old_t, old_target = rp.recall_first_conf(val, 0.005)
    row = {"ckpt": ck, "thr95": t, "val": P.point(val, t), "old_rule": {"conf": old_t, "target": old_target}}
    recs = {s: D.get(model, ck, s) for s in SETS}
    for s, r in recs.items():
        row[s] = P.point(r, t)
        row[s]["old_rule"] = P.point(r, old_t)
        if s != "grass_dev":
            row[s]["nauc"] = P.nauc(r)
    pool = recs["grass_dev"] + recs["suland_iid_dev"] + recs["suland_ood_dev"]
    row["pool_dev"] = P.point(pool, t)
    return row, recs


def two_stage_rows():
    """Paper two-stage, seed 0: YOLO last.pt + MobileNet (selection-free pipeline s0); tau/pi from rule A on val."""
    import two_stage_eval as ts
    d = C.ROOT / "paper_results" / "stage2_indep" / "s0"
    val = json.loads((d / "raw_preds_val.json").read_text())
    test = json.loads((d / "raw_preds_test.json").read_text())
    r = rp.run_one(val, test, 0.005)
    tau, pi = r["tau"], r["pi"]
    pi = 1.01 if pi is None or r["guard"] else pi

    def filt(recs):  # verifier as a filter, then the v3 threshold rule on the YOLO confidence
        return [{**x, "dets": [d for d in x["dets"] if r["guard"] or d["conf"] >= pi or d["cls_p"] >= tau]} for x in recs]

    fv = filt(val)
    t = P.thr95(fv)
    out = {"tau": tau, "pi": pi, "guard": r["guard"], "thr95": t, "val": P.point(fv, t),
           "v2_test": P.point(filt(test), t), "old_rule_C": r["C"], "old_rule_B": r["B"]}
    cache = C.V3 / "preds" / "twostage_s0"
    cache.mkdir(parents=True, exist_ok=True)
    w = C.ROOT / "runs/detect/runs/detect/landmine_yolov8s_75ep_s0_v2/weights/last.pt"
    cls = C.ROOT / "paper_results/stage2_indep/s0/cls/best.pt"
    for s in ("grass_dev", "suland_iid_dev", "suland_ood_dev"):
        f = cache / f"{s}.json"
        if not f.exists():
            ims, labs = D.set_items(s)
            recs = []
            for dirpath in sorted({p.parent for p in ims}):
                names = [p.name for p in ims if p.parent == dirpath]
                recs += ts.build_records(str(w), str(cls), str(dirpath), str(dirpath.parent / "labels"), conf=0.005,
                                         crop_size=224, device="cpu", names=names)
            f.write_text(json.dumps(recs))
        out[s] = P.point(filt(json.loads(f.read_text())), t)
    return out


def main():
    res = {"models": {}, "paired_vs_base_s0": {}}
    recs = {}
    for m in PC + REF:
        res["models"][m], recs[m] = score(m)
        print(m, {k: (round(v["fp_per_image"], 3), v["recall"] and round(v["recall"], 3)) for k, v in res["models"][m].items()
                  if isinstance(v, dict) and "fp_per_image" in v}, flush=True)
    for m in ("R_s0", "hnbg_s0"):
        res["paired_vs_base_s0"][m] = {s: P.paired(recs[m][s], recs["base_s0"][s], res["models"][m]["thr95"],
                                                   res["models"]["base_s0"]["thr95"]) for s in SETS}
    res["two_stage_s0"] = two_stage_rows()
    base = [res["models"][f"base_s{k}"]["pool_dev"]["fp_per_image"] for k in range(5)]
    r0 = res["models"]["R_s0"]["pool_dev"]["fp_per_image"]
    g = {"R_s0": r0, "base_s0": base[0], "base_range": [min(base), max(base)],
         "lower_than_base_s0": r0 < base[0], "inside_base_range": min(base) <= r0 <= max(base)}
    g["pass"] = g["lower_than_base_s0"] and g["inside_base_range"]
    res["gate1"] = g
    (C.V3 / "dev_scores.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    f = lambda p: f"{p['fp_per_image']:.3f} / {p['recall']:.3f}" if p["recall"] is not None else f"{p['fp_per_image']:.3f} / -"
    L = ["# v3 dev scores (fixed rule: val box recall >= 0.95, no fallback)", "",
         "FP/img / recall at each model's own v2-val threshold. v2 test is development-only (reused many times).", "",
         "| model | ckpt | thr95 | val R | v2 test | v2 test nAUC | grass dev | SULAND-IID dev | SULAND-OOD dev | pooled dev (grass+SULAND) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in res["models"].items():
        na = r["v2_test"]["nauc"]
        L.append(f"| {m}{' (T4, ref.)' if m in REF else ''} | {r['ckpt']} | {r['thr95']} | {r['val']['recall']:.3f} | "
                 f"{f(r['v2_test'])} | {na if na is None else round(na, 3)} | {f(r['grass_dev'])} | {f(r['suland_iid_dev'])} | "
                 f"{f(r['suland_ood_dev'])} | {r['pool_dev']['fp_per_image']:.3f} |")
    L += ["", "## Operating-point trap: the same models at the OLD rule (target 0.97, silent fallback to 0.95)", "",
          "| model | old conf (target reached) | v2 test FP/img / recall (old) | v2 test FP/img / recall (fixed rule) |", "|---|---|---|---|"]
    for m, r in res["models"].items():
        L.append(f"| {m} | {r['old_rule']['conf']} ({r['old_rule']['target']}) | {f(r['v2_test']['old_rule'])} | {f(r['v2_test'])} |")
    L += ["", "## Paired vs BASE s0 (per-image bootstrap, B = 2000)", "", "| model | set | dFP/img [95% CI] | d recall [95% CI] |",
          "|---|---|---|---|"]
    for m, by in res["paired_vs_base_s0"].items():
        for s, d in by.items():
            dr = f"{d['d_recall']:+.3f} [{d['d_recall_ci'][0]:+.3f}, {d['d_recall_ci'][1]:+.3f}]" if "d_recall" in d else "-"
            L.append(f"| {m} | {s} | {d['d_fp']:+.3f} [{d['d_fp_ci'][0]:+.3f}, {d['d_fp_ci'][1]:+.3f}] | {dr} |")
    t2 = res["two_stage_s0"]
    L += ["", "## Two-stage (paper pipeline, seed 0; secondary)", "",
          f"rule-A verifier tau {t2['tau']}, protect pi {t2['pi']}, guard {t2['guard']}; YOLO conf by the fixed rule {t2['thr95']} "
          f"(val recall {t2['val']['recall']:.3f}).", "",
          f"v2 test {f(t2['v2_test'])}; grass dev {f(t2['grass_dev'])}; SULAND-IID dev {f(t2['suland_iid_dev'])}; "
          f"SULAND-OOD dev {f(t2['suland_ood_dev'])}. Old rule-A C on v2 test: FP/img {t2['old_rule_C']['fp_per_image']:.3f}, "
          f"recall {t2['old_rule_C']['recall']:.3f}.",
          "", "## Gate 1", "", f"pooled dev FP/img: R s0 {g['R_s0']:.3f}, BASE s0 {g['base_s0']:.3f}, BASE s0-4 range "
          f"[{g['base_range'][0]:.3f}, {g['base_range'][1]:.3f}] -> lower than BASE s0: {g['lower_than_base_s0']}; "
          f"inside range: {g['inside_base_range']} -> **{'PASS' if g['pass'] else 'FAIL'}**"]
    (C.V3 / "dev_scores.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
