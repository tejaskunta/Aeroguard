#!/usr/bin/env python3
"""Ladder step 2 (RUN_LOG v3 amendment 3): the S-matched crop verifier V_S on top of S, dev selection, freeze,
and ONE disclosed second sealed pass. Rules are fixed in RUN_LOG amendment 3 and repeated here.

    python src/v3/score_vs.py selftest
    python src/v3/score_vs.py records --mode dev --seed K      # V1+V2 records on v2 valid, SULAND valid, dev halves
    python src/v3/score_vs.py dev                              # variant choice + stop rule -> vs_dev.{json,md}
    python src/v3/score_vs.py freeze                           # thresholds + hashes -> frozen_vs.json (once)
    python src/v3/score_vs.py records --mode sealed --seed K   # chosen variant on the sealed halves (hash-checked)
    python src/v3/score_vs.py sealed [--deviation "reason"]    # the one pass -> sealed_vs.{json,md} + RUN_LOG row

Pipeline per seed k (S_sk = frozen detector, V_S{k} = paper_results/stage2_v3S/s{k}/cls_r{1|3}/best.pt):
  records  two_stage_eval.build_records(S weights from frozen.json, V_S, conf 0.005, crop 224, CPU)
  c0       twostage_repartition.recall_first_conf(v2 valid records, floor 0.005)
  pi, tau  twostage_rule_a.select(VALC, c0), VALC = v2 valid + SULAND valid; guard: verifier off if the chosen
           point does not lower VALC FP/img versus stage 1 at c0
  filter   keep a box iff guard or conf >= pi or cls_p >= tau (as score_sealed.verifier_rows)
  thr95    protocol.thr95(filtered v2 valid records); S alone keeps its frozen thr95
Primary (sealed): d FP/img (S+V_S minus S) on all SULAND images (IID + OOD), paired image bootstrap stratified by
seed (images resampled within each seed, the same draw for both arms, B = 2000, rng seed 42), mean over seeds;
WIN iff CI upper < 0 and the guards hold: per SULAND set d recall >= -0.02 and CI lower >= -0.04; grass mean
d FP <= +0.02; no seed with d recall < -0.05 on either SULAND set.
Dev: same statistics on the dev halves for V1 (ratio 1) and V2 (ratio 3); the variant with the lower pooled d FP
among those passing the recall guards (ties within 0.005 -> V1). Stop rule: chosen variant switched off by the
guard for >= 2 of 3 seeds, or no variant passes the dev recall guards -> no sealed pass.
Before any statistic the checker-off records must reproduce S's frozen points exactly (dev_arms.json on dev,
sealed_scores.json on sealed): same detector, same images, same threshold.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import dump as D  # noqa: E402
import protocol as P  # noqa: E402

sys.path.insert(0, str(C.ROOT / "src" / "common"))
sys.path.insert(0, str(C.ROOT / "src" / "analysis"))

SEEDS = (0, 1, 2)
VARIANTS = {"V1": 1, "V2": 3}          # name -> --ratio
FAMS = ("grass", "suland_iid", "suland_ood")
VS = C.ROOT / "paper_results" / "stage2_v3S"
PRED = C.V3 / "vs_preds"
SPRED = C.V3 / "vs_sealed_preds"
FROZEN = C.V3 / "frozen_vs.json"
B, BOOT_SEED = 2000, 42
REC_PT, REC_CI, SEED_FLOOR, GRASS_MAX = -0.02, -0.04, -0.05, 0.02


def cls_path(k, var):
    return VS / f"s{k}" / f"cls_r{VARIANTS[var]}" / "best.pt"


def frozen_main():
    return json.loads((C.V3 / "frozen.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ records
def items(setname):
    if setname == "v2_valid":
        return D.set_items("v2_valid")
    if setname == "suland_valid":
        ims = C.images(C.SULAND / "valid" / "images")
        return ims, [C.SULAND / "valid" / "labels" / (p.stem + ".txt") for p in ims]
    fam, half = setname.rsplit("_", 1)
    if half == "dev":
        return D.set_items(setname)
    import score_sealed as S
    return S.half_items(fam, "sealed")


def build(m, cls, setname):
    import two_stage_eval as ts
    ims, _ = items(setname)
    w = frozen_main()["models"][m]["weights"]
    r = []
    for d in sorted({q.parent for q in ims}, key=str):
        names = [q.name for q in ims if q.parent == d]
        r += ts.build_records(str(w), str(cls), str(d), str(d.parent / "labels"), conf=0.005, crop_size=224,
                              device="cpu", names=names)
    order = {q.name: i for i, q in enumerate(ims)}
    r.sort(key=lambda x: order[x["name"]])
    assert [x["name"] for x in r] == [q.name for q in ims]
    return r


def get(k, var, setname, sealed=False):
    m = f"S_s{k}"
    f = (SPRED if sealed else PRED) / f"{m}+{var}" / f"{setname}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    assert sealed == setname.endswith("_sealed"), setname
    r = build(m, cls_path(k, var), setname)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r), encoding="utf-8")
    return r


# ------------------------------------------------------------------ thresholds and filter
def thresholds(val, sul_val):
    import twostage_rule_a as ra
    import twostage_repartition as rp
    import two_stage_eval as ts
    c0, _ = rp.recall_first_conf(val, 0.005)
    valc = val + sul_val
    s1, cands, ch = ra.select(valc, c0)
    guard = ch["val_fp_per_image"] >= s1["fp_per_image"] - 1e-12
    th = {"c0": c0, "pi": ch["pi"], "protect": ch["protect"], "tau": ch["tau"], "guard": bool(guard),
          "valc_fp_stage1": s1["fp_per_image"], "valc_fp_two_stage": ch["val_fp_per_image"],
          "valc_recall_stage1": s1["recall"], "valc_recall_two_stage": ch["val_recall"]}
    th["thr95"] = P.thr95(filt(val, th))
    th["v2val_check"] = ts.evaluate(val, c0)["recall"]
    return th


def filt(R, th):
    if th["guard"]:
        return R
    return [{**x, "dets": [d for d in x["dets"] if d["conf"] >= th["protect"] or d["cls_p"] >= th["tau"]]} for x in R]


# ------------------------------------------------------------------ statistics
def per_image(recs, t):
    c = P.counts(recs, t)
    return c[:, 0].astype(float), c[:, 1].astype(float), c[:, 2].astype(float)   # tp, fp, gt per image


def strat_boot(pairs):
    """pairs: per seed (arm_recs, t_arm, base_recs, t_base) over the same images. Point and seed-stratified
    paired bootstrap of the mean-over-seeds d FP/img and d recall."""
    rng = np.random.default_rng(BOOT_SEED)
    P_ = []
    for a, ta, b, tb in pairs:
        tpa, fpa, gt = per_image(a, ta)
        tpb, fpb, gtb = per_image(b, tb)
        assert np.array_equal(gt, gtb), "arm and base must share images and labels"
        P_.append((tpa, fpa, tpb, fpb, gt))

    def d_of(idx_list):
        dfp, drec = [], []
        for (tpa, fpa, tpb, fpb, gt), ix in zip(P_, idx_list):
            dfp.append(fpa[ix].mean() - fpb[ix].mean())
            g = gt[ix].sum()
            drec.append((tpa[ix].sum() - tpb[ix].sum()) / g if g else np.nan)
        return dfp, drec

    full = [np.arange(len(p[0])) for p in P_]
    dfp0, drec0 = d_of(full)
    bf, br = [], []
    for _ in range(B):
        ix = [rng.integers(0, len(p[0]), len(p[0])) for p in P_]
        f, r = d_of(ix)
        bf.append(np.mean(f))
        br.append(np.nanmean(r))
    has_gt = all(p[4].sum() > 0 for p in P_)
    return {"d_fp": float(np.mean(dfp0)), "d_fp_ci": [float(np.percentile(bf, 2.5)), float(np.percentile(bf, 97.5))],
            "d_recall": float(np.mean(drec0)) if has_gt else None,
            "d_recall_ci": [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))] if has_gt else None,
            "per_seed_d_fp": [float(x) for x in dfp0],
            "per_seed_d_recall": [float(x) for x in drec0] if has_gt else None,
            "across_d_fp": P.across(dfp0), "across_d_recall": P.across(drec0) if has_gt else None}


def evaluate(arm, base, tarm, tbase):
    """arm/base: {k: {fam: recs}}; tarm/tbase: {k: thr}. Returns pooled SULAND + per-set statistics and guards."""
    out = {}
    for name, fams in (("suland_pooled", ("suland_iid", "suland_ood")), ("suland_iid", ("suland_iid",)),
                       ("suland_ood", ("suland_ood",)), ("grass", ("grass",))):
        pairs = [(sum((arm[k][f] for f in fams), []), tarm[k], sum((base[k][f] for f in fams), []), tbase[k])
                 for k in SEEDS]
        out[name] = strat_boot(pairs)
    g = {}
    for s in ("suland_iid", "suland_ood"):
        x = out[s]
        g[f"{s}_recall_point"] = x["d_recall"] >= REC_PT
        g[f"{s}_recall_ci"] = x["d_recall_ci"][0] >= REC_CI
        g[f"{s}_seed_floor"] = min(x["per_seed_d_recall"]) >= SEED_FLOOR
    g["grass_fp"] = out["grass"]["d_fp"] <= GRASS_MAX
    out["guards"] = g
    out["recall_guards_ok"] = all(v for kk, v in g.items() if kk != "grass_fp")
    out["win"] = bool(out["suland_pooled"]["d_fp_ci"][1] < 0 and all(g.values()))
    return out


def assert_same(recs, t, ref, what):
    p = P.point(recs, t)
    for key in ("fp_per_image", "recall"):
        a, b = p[key], ref[key]
        assert (a is None and b is None) or abs(a - b) < 1e-12, f"{what}: checker-off {key} {a} != frozen {b}"


# ------------------------------------------------------------------ commands
def cmd_records(a):
    import torch
    torch.set_num_threads(a.threads)
    k = a.seed
    if a.mode == "dev":
        for var in VARIANTS:
            assert cls_path(k, var).exists(), f"missing {cls_path(k, var)}"
            for s in ("v2_valid", "suland_valid") + tuple(f"{f}_dev" for f in FAMS):
                get(k, var, s)
                print("records", k, var, s, flush=True)
    else:
        fz = check_frozen_all()
        var = fz["variant"]
        for f in FAMS:
            get(k, var, f"{f}_sealed", sealed=True)
            print("sealed records", k, var, f, flush=True)


def dev_arms_ref():
    return json.loads((C.V3 / "dev_arms.json").read_text(encoding="utf-8"))["models"]


def cmd_dev(a):
    fz = frozen_main()
    ref = dev_arms_ref()
    res = {"variants": {}, "made_at": dt.datetime.now().isoformat(timespec="seconds")}
    for var in VARIANTS:
        th, arm, base, tarm, tbase = {}, {}, {}, {}, {}
        for k in SEEDS:
            m = f"S_s{k}"
            th[k] = thresholds(get(k, var, "v2_valid"), get(k, var, "suland_valid"))
            arm[k], base[k] = {}, {}
            for f in FAMS:
                R = get(k, var, f"{f}_dev")
                assert_same(R, fz["models"][m]["thr95"], ref[m][f], f"{m} {f} dev")
                base[k][f], arm[k][f] = R, filt(R, th[k])
            tbase[k], tarm[k] = fz["models"][m]["thr95"], th[k]["thr95"]
            assert tarm[k] is not None, f"{m}+{var}: thr95 not reached on filtered v2 val"
        ev = evaluate(arm, base, tarm, tbase)
        ev["thresholds"] = {str(k): v for k, v in th.items()}
        ev["n_guard_off"] = sum(th[k]["guard"] for k in SEEDS)
        res["variants"][var] = ev
    ok = [v for v in VARIANTS if res["variants"][v]["recall_guards_ok"]]
    if not ok:
        chosen = None
    else:
        best = min(ok, key=lambda v: res["variants"][v]["suland_pooled"]["d_fp"])
        chosen = "V1" if "V1" in ok and res["variants"]["V1"]["suland_pooled"]["d_fp"] - \
            res["variants"][best]["suland_pooled"]["d_fp"] <= 0.005 else best
    stop = chosen is None or res["variants"][chosen]["n_guard_off"] >= 2
    res.update({"chosen": chosen, "stop": stop})
    (C.V3 / "vs_dev.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_md(res, C.V3 / "vs_dev.md", "DEV halves (selection only; not a test result)")


def check_frozen_all():
    import freeze as F
    import score_sealed as S
    assert FROZEN.exists(), "no frozen_vs.json: run `score_vs.py freeze` first"
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    errs = S.check_frozen(frozen_main())
    if F.sha(C.V3 / "frozen.json") != fz["frozen_main_sha256"]:
        errs.append("frozen.json changed")
    if F.sha(Path(__file__)) != fz["code_sha256"]:
        errs.append("score_vs.py changed since freeze")
    for k, r in fz["seeds"].items():
        if F.sha(r["cls"]) != r["cls_sha256"]:
            errs.append(f"V_S weights changed: seed {k}")
    assert not errs, "frozen state violated: " + "; ".join(errs)
    return fz


def cmd_freeze(a):
    import freeze as F
    assert not FROZEN.exists(), "frozen_vs.json exists: the freeze happens once"
    dev = json.loads((C.V3 / "vs_dev.json").read_text(encoding="utf-8"))
    assert not dev["stop"], "stop rule fired on dev: no sealed pass (RUN_LOG amendment 3)"
    var = dev["chosen"]
    fz = {"frozen_at": dt.datetime.now().isoformat(timespec="seconds"), "variant": var,
          "frozen_main_sha256": F.sha(C.V3 / "frozen.json"), "code_sha256": F.sha(Path(__file__)),
          "vs_dev_sha256": F.sha(C.V3 / "vs_dev.json"), "seeds": {}}
    for k in SEEDS:
        th = dev["variants"][var]["thresholds"][str(k)]
        fz["seeds"][str(k)] = {**th, "cls": str(cls_path(k, var)), "cls_sha256": F.sha(cls_path(k, var))}
    FROZEN.write_text(json.dumps(fz, indent=1), encoding="utf-8")
    row = (f"| {fz['frozen_at'][:10]} | **v3 amendment 3: V_S FREEZE** | `paper_results/v3/frozen_vs.json` sha256 "
           f"`{F.sha(FROZEN)[:16]}`; variant {var} (dev rule); per-seed (c0, pi, tau, guard, thr95) = "
           + "; ".join(f"s{k}: ({r['c0']}, {r['pi']}, {r['tau']}, {r['guard']}, {r['thr95']})" for k, r in fz["seeds"].items())
           + "; verifier weights and score_vs.py hashed. No change after this. | No (no sealed V_S record) |\n")
    with open(C.ROOT / "RUN_LOG.md", "a", encoding="utf-8") as f:
        f.write(row)
    print(json.dumps(fz, indent=1))


def cmd_sealed(a):
    fz = check_frozen_all()
    out_json = C.V3 / "sealed_vs.json"
    assert not out_json.exists() or a.deviation, "second sealed pass already ran; re-run only with --deviation"
    main_fz = frozen_main()
    ss = json.loads((C.V3 / "sealed_scores.json").read_text(encoding="utf-8"))
    var = fz["variant"]
    arm, base, tarm, tbase = {}, {}, {}, {}
    for k in SEEDS:
        m, th = f"S_s{k}", fz["seeds"][str(k)]
        arm[k], base[k] = {}, {}
        for f in FAMS:
            R = get(k, var, f"{f}_sealed", sealed=True)
            assert_same(R, main_fz["models"][m]["thr95"], ss["models"][m][f], f"{m} {f} sealed")
            base[k][f], arm[k][f] = R, filt(R, th)
        tbase[k], tarm[k] = main_fz["models"][m]["thr95"], th["thr95"]
    ev = evaluate(arm, base, tarm, tbase)
    pts = {f"S_s{k}": {f: {"S": P.point(base[k][f], tbase[k]), "S+V_S": P.point(arm[k][f], tarm[k])} for f in FAMS}
           for k in SEEDS}
    base_ood = np.mean([ss["models"][f"base_s{k}"]["suland_ood"]["fp_per_image"] for k in SEEDS])
    vs_ood = np.mean([pts[f"S_s{k}"]["suland_ood"]["S+V_S"]["fp_per_image"] for k in SEEDS])
    res = {"half": "sealed", "variant": var, "scored_at": dt.datetime.now().isoformat(timespec="seconds"),
           "deviation": a.deviation, "eval": ev, "points": pts,
           "ladder_ood_guard": {"S+V_S_mean_ood_fp": float(vs_ood), "base_mean_ood_fp": float(base_ood),
                                "limit_1.10x": float(1.10 * base_ood), "ok": bool(vs_ood <= 1.10 * base_ood)},
           "old_verifier_S_s0": ss.get("verifier", {}).get("S_s0")}
    out_json.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    write_md({"variants": {var: ev}, "chosen": var, "stop": False, "points": pts,
              "ladder_ood_guard": res["ladder_ood_guard"]}, C.V3 / "sealed_vs.md",
             "SEALED halves: the one disclosed second pass (RUN_LOG amendment 3)")
    p = ev["suland_pooled"]
    row = (f"| {res['scored_at'][:10]} | **v3 amendment 3: second sealed pass (V_S)**"
           f"{' DEVIATION: ' + a.deviation if a.deviation else ''} | S+V_S vs S, variant {var}, 3 seeds: pooled SULAND "
           f"d FP/img {p['d_fp']:+.3f} [{p['d_fp_ci'][0]:+.3f}, {p['d_fp_ci'][1]:+.3f}]; IID d recall "
           f"{ev['suland_iid']['d_recall']:+.3f}, OOD d recall {ev['suland_ood']['d_recall']:+.3f}; guards "
           f"{'ok' if all(ev['guards'].values()) else 'FAIL ' + str([g for g, v in ev['guards'].items() if not v])}; "
           f"verdict **{'WIN' if ev['win'] else 'no win'}**; S+V_S mean OOD FP {vs_ood:.3f} vs 1.10 x base "
           f"{1.10 * base_ood:.3f}. sealed_vs.json. | Yes (second, disclosed) |\n")
    with open(C.ROOT / "RUN_LOG.md", "a", encoding="utf-8") as f:
        f.write(row)


def write_md(res, path, title):
    ci = lambda x, ks: "-" if x[ks[0]] is None else f"{x[ks[0]]:+.3f} [{x[ks[1]][0]:+.3f}, {x[ks[1]][1]:+.3f}]"
    L = [f"# S-matched crop verifier V_S on S ({title})", "",
         "d = (S + V_S) - S, same detector, same images; mean over seeds 0-2, seed-stratified paired bootstrap "
         "(B = 2000). Rules: RUN_LOG v3 amendment 3.", ""]
    for var, ev in res["variants"].items():
        L += [f"## {var} (ratio {VARIANTS[var]})", "",
              "| set | d FP/img [95% CI] | d recall [95% CI] | per-seed d FP | per-seed d recall | across-seed d FP [t-CI] |",
              "|---|---|---|---|---|---|"]
        for s in ("suland_pooled", "suland_iid", "suland_ood", "grass"):
            x = ev[s]
            ps = lambda v: "-" if v is None else ", ".join(f"{u:+.3f}" for u in v)
            ac = x["across_d_fp"]
            L.append(f"| {s} | {ci(x, ('d_fp', 'd_fp_ci'))} | {ci(x, ('d_recall', 'd_recall_ci'))} | "
                     f"{ps(x['per_seed_d_fp'])} | {ps(x['per_seed_d_recall'])} | "
                     f"{ac['mean']:+.3f} [{ac['ci'][0]:+.3f}, {ac['ci'][1]:+.3f}] |")
        L += ["", "Guards: " + ", ".join(f"{g} {'ok' if v else 'FAIL'}" for g, v in ev["guards"].items()),
              f"Primary (pooled SULAND d FP CI upper < 0 and all guards): **{'WIN' if ev['win'] else 'no win'}**", ""]
        if "thresholds" in ev:
            L += ["| seed | c0 | pi | tau | guard (verifier off) | thr95 S+V_S | VALC FP stage1 -> two-stage | VALC recall stage1 -> two-stage |",
                  "|---|---|---|---|---|---|---|---|"]
            for k, t in ev["thresholds"].items():
                L.append(f"| {k} | {t['c0']} | {t['pi']} | {t['tau']} | {t['guard']} | {t['thr95']} | "
                         f"{t['valc_fp_stage1']:.3f} -> {t['valc_fp_two_stage']:.3f} | "
                         f"{t['valc_recall_stage1']:.3f} -> {t['valc_recall_two_stage']:.3f} |")
            L.append("")
    if "points" in res:
        L += ["## Per-seed points (FP/img / recall)", "", "| model | set | S | S + V_S |", "|---|---|---|---|"]
        fm = lambda p: f"{p['fp_per_image']:.3f}" + ("" if p["recall"] is None else f" / {p['recall']:.3f}")
        for m, by in res["points"].items():
            for f, v in by.items():
                L.append(f"| {m} | {f} | {fm(v['S'])} | {fm(v['S+V_S'])} |")
        g = res["ladder_ood_guard"]
        L += ["", f"Ladder OOD false-alarm guard: S+V_S mean OOD FP {g['S+V_S_mean_ood_fp']:.3f} vs 1.10 x base "
              f"{g['limit_1.10x']:.3f} -> {'ok' if g['ok'] else 'FAIL'}", ""]
    if "chosen" in res and "points" not in res:
        L += [f"Chosen variant (dev rule): **{res['chosen']}**; stop rule fired: **{res['stop']}**", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def cmd_selftest(a):
    gt = [[0, 0, 10, 10]]
    mk = lambda dets: {"name": "x", "gt": gt, "dets": dets}
    hit = {"box": [0, 0, 10, 10], "conf": 0.9, "cls_p": 0.9}
    fa = {"box": [50, 50, 60, 60], "conf": 0.9, "cls_p": 0.01}
    base = [mk([hit, fa]), mk([hit])] * 5               # 10 images, 5 false alarms
    th = {"guard": False, "protect": 1.01, "tau": 0.5}
    arm = filt(base, th)                                 # removes exactly the 5 false alarms
    r = strat_boot([(arm, 0.5, base, 0.5)] * 3)
    assert abs(r["d_fp"] - (-0.5)) < 1e-12 and r["d_recall"] == 0.0, r
    assert filt(base, {"guard": True}) is base
    print("selftest ok", r["d_fp"], r["d_recall"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "records", "dev", "freeze", "sealed"))
    ap.add_argument("--mode", choices=("dev", "sealed"), default="dev")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--deviation", default=None)
    a = ap.parse_args()
    {"selftest": cmd_selftest, "records": cmd_records, "dev": cmd_dev, "freeze": cmd_freeze,
     "sealed": cmd_sealed}[a.cmd](a)


if __name__ == "__main__":
    main()
