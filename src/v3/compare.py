"""Arm-vs-baseline comparisons shared by the dev check (dev_arms.py) and the single sealed pass
(score_sealed.py), so the sealed code path is exercised on dev data first. All rules below were written
on 2026-11-25, before any new arm (R s1-4, N, C, BASE-T4) was scored on dev or sealed data.

Tracks (never mixed; FINAL_PLAN_2DAY §1):
  PC   BASE s0-4  vs  R s0-4, N s0-4        (seed-paired: arm s_k - base s_k)
  T4   BASE-T4 s0-2  vs  C s0-2
  HW   appendix only: same seed, PC vs T4 (BASE s0-2, R s1-2)
Per comparison and set: per-seed paired image bootstrap (protocol.paired) and the across-seed mean
difference with a Student-t 95% interval and a two-sided one-sample t-test p-value (df = seeds - 1).

The 9 arm x set comparisons (3 arms x {grass, SULAND-IID, SULAND-OOD}), metric fixed per arm:
  N, R  FP/img difference on every set
  C     recall difference on SULAND-IID and SULAND-OOD, FP/img difference on grass
Primary tests: N-grass, R-grass, C-SULAND-OOD. Holm correction runs over all 9 p-values; a secondary
result is a headline only if its Holm-adjusted p < 0.05.
Win rules:
  N, R  across-seed 95% CI of d FP/img on grass entirely below 0, AND mean recall difference >= -0.01,
        where recall is measured on the mine-containing sets of the same half (SULAND-IID + SULAND-OOD
        pooled; grass has no mines)
  C     across-seed 95% CI of d recall on SULAND-OOD entirely above 0, AND mean arm FP/img on SULAND-OOD
        <= 1.10 x mean BASE-T4 FP/img there
A seed whose model cannot reach val recall 0.95 has no operating point: it is dropped from that
comparison and listed under "not_reached".

Improvement ladder (RUN_LOG amendment 2, written before any S/SP result; seeds 0-2, seed-paired):
  S      S_s{k}  vs base_s{k}   (PC)  row 1: + SULAND training videos          primary d recall SULAND-OOD
  SP     SP_s{k} vs base_s{k}   (PC)  headline: + SULAND + P2 head             primary d recall SULAND-OOD
  SPvsS  SP_s{k} vs S_s{k}      (PC)  row 2: the P2 head alone                 primary d recall SULAND-IID
  *_t4   the same three on the Kaggle T4 track (replication: reported, not part of the Holm family)
  Metric: recall difference on SULAND-IID/OOD, FP/img difference on grass (as C).
  Win: across-seed 95% CI of d recall on the primary set entirely above 0, AND mean arm FP/img on SULAND-OOD
       <= 1.10 x mean comparison FP/img there, AND mean d FP/img on grass <= +0.05; SPvsS also needs mean
       d recall on SULAND-OOD >= -0.01. "Replicated" = the T4 primary CI lies on the same side of 0.
Holm runs over every arm x set test of the primary-track comparisons present (R, N, C, S, SP, SPvsS).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol as P  # noqa: E402

FAMILIES = ("grass", "suland_iid", "suland_ood")
TRACKS = {
    "R": {"arm": [f"R_s{k}" for k in range(5)], "base": [f"base_s{k}" for k in range(5)]},
    "N": {"arm": [f"N_s{k}" for k in range(5)], "base": [f"base_s{k}" for k in range(5)]},
    "C": {"arm": [f"C_s{k}" for k in range(3)], "base": [f"base_s{k}_t4" for k in range(3)]},
    "S": {"arm": [f"S_s{k}" for k in range(3)], "base": [f"base_s{k}" for k in range(3)]},
    "SP": {"arm": [f"SP_s{k}" for k in range(3)], "base": [f"base_s{k}" for k in range(3)]},
    "SPvsS": {"arm": [f"SP_s{k}" for k in range(3)], "base": [f"S_s{k}" for k in range(3)]},
    "S_t4": {"arm": [f"S_s{k}_t4" for k in range(3)], "base": [f"base_s{k}_t4" for k in range(3)]},
    "SP_t4": {"arm": [f"SP_s{k}_t4" for k in range(3)], "base": [f"base_s{k}_t4" for k in range(3)]},
    "SPvsS_t4": {"arm": [f"SP_s{k}_t4" for k in range(3)], "base": [f"S_s{k}_t4" for k in range(3)]},
}
LADDER = ("S", "SP", "SPvsS", "S_t4", "SP_t4", "SPvsS_t4")
REPLICATION = ("S_t4", "SP_t4", "SPvsS_t4")
RECALL_ARMS = ("C",) + LADDER
HW_PAIRS = [(f"base_s{k}", f"base_s{k}_t4") for k in range(3)] + [(f"R_s{k}", f"R_s{k}_t4") for k in (1, 2)]
PRIMARY = {"R": "grass", "N": "grass", "C": "suland_ood", "S": "suland_ood", "SP": "suland_ood", "SPvsS": "suland_iid",
           "S_t4": "suland_ood", "SP_t4": "suland_ood", "SPvsS_t4": "suland_iid"}
# (model, set family) pairs whose full grass-B / SULAND-test numbers were seen in round 2 (mismatched
# thresholds, nothing selected on them): their sealed results carry a "previously viewed" flag.
PREVIOUSLY_VIEWED = {("base_s0", "grass"), ("R_s0", "grass")} | {
    (f"base_s{k}", f) for k in range(3) for f in ("suland_iid", "suland_ood")}


def metric(arm, fam):
    return "recall" if arm in RECALL_ARMS and fam != "grass" else "fp_per_image"


# ---- Student t two-sided p-value (no scipy): p = I_{df/(df+t^2)}(df/2, 1/2) ----
def _betacf(a, b, x, itmax=300, eps=1e-14):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1 + aa / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1) < eps:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def t_p_two_sided(t, df):
    return betainc(df / 2, 0.5, df / (df + t * t))


def ttest(ds):
    """One-sample two-sided t-test of mean(ds) = 0, with the protocol's t-interval."""
    a = P.across(ds)
    if a["n"] < 2:
        return {**a, "p": None}
    if a["sd"] == 0:
        return {**a, "p": 0.0 if a["mean"] != 0 else 1.0}
    t = a["mean"] / (a["sd"] / math.sqrt(a["n"]))
    return {**a, "t": t, "p": t_p_two_sided(t, a["n"] - 1)}


def holm(pvals):
    """{key: p} -> {key: Holm-adjusted p} (step-down, monotone, capped at 1). None stays None."""
    items = sorted(((p, k) for k, p in pvals.items() if p is not None))
    m, out, run = len(items), {k: None for k in pvals}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


# ---- comparisons ----
def compare(arm_models, base_models, recs, thr, fams, seeds_mask=None):
    """recs[model][family] -> records; thr[model] -> val threshold or None.
    Returns per family: per-seed points + paired bootstraps, across-seed tests of d FP/img and d recall."""
    out = {"not_reached": [m for m in arm_models + base_models if thr.get(m) is None]}
    pairs = [(a, b) for i, (a, b) in enumerate(zip(arm_models, base_models))
             if thr.get(a) is not None and thr.get(b) is not None and (seeds_mask is None or i in seeds_mask)]
    out["pairs"] = pairs
    for fam in fams:
        rows, dfp, drec, fa, fb = [], [], [], [], []
        for a, b in pairs:
            pa, pb = P.point(recs[a][fam], thr[a]), P.point(recs[b][fam], thr[b])
            bt = P.paired(recs[a][fam], recs[b][fam], thr[a], thr[b])
            rows.append({"arm": a, "base": b, "arm_point": pa, "base_point": pb, "paired": bt,
                         "arm_nauc": P.nauc(recs[a][fam]) if pa["recall"] is not None else None,
                         "base_nauc": P.nauc(recs[b][fam]) if pb["recall"] is not None else None})
            dfp.append(pa["fp_per_image"] - pb["fp_per_image"])
            fa.append(pa["fp_per_image"])
            fb.append(pb["fp_per_image"])
            if pa["recall"] is not None:
                drec.append(pa["recall"] - pb["recall"])
        out[fam] = {"seeds": rows, "d_fp": ttest(dfp), "d_recall": ttest(drec) if drec else None,
                    "arm_fp_mean": sum(fa) / len(fa) if fa else None, "base_fp_mean": sum(fb) / len(fb) if fb else None}
    return out


def pooled_recall_diff(arm_models, base_models, recs, thr, fams=("suland_iid", "suland_ood"), seeds_mask=None):
    """Across-seed difference of recall on the pooled mine-containing sets (the N/R recall guard)."""
    ds = []
    for i, (a, b) in enumerate(zip(arm_models, base_models)):
        if thr.get(a) is None or thr.get(b) is None or (seeds_mask is not None and i not in seeds_mask):
            continue
        ra = P.point(sum((recs[a][f] for f in fams), []), thr[a])["recall"]
        rb = P.point(sum((recs[b][f] for f in fams), []), thr[b])["recall"]
        ds.append(ra - rb)
    return ttest(ds)


def verdict(arm, res, guard=None):
    """Win / tie-or-loss for the arm's primary test (rules in the module docstring)."""
    fam = PRIMARY[arm]
    r = res[fam]
    if arm in LADDER:
        d = r["d_recall"]
        ok_ci = d is not None and d["ci"][0] is not None and d["ci"][0] > 0
        o, g = res["suland_ood"], res["grass"]
        ok_fp = o["arm_fp_mean"] is not None and o["arm_fp_mean"] <= 1.10 * o["base_fp_mean"]
        ok_grass = g["d_fp"]["mean"] is not None and g["d_fp"]["mean"] <= 0.05
        ok_ood = True
        if arm.startswith("SPvsS"):
            ok_ood = o["d_recall"] is not None and o["d_recall"]["mean"] is not None and o["d_recall"]["mean"] >= -0.01
        return {"set": fam, "ci_condition": ok_ci, "guard_condition": bool(ok_fp and ok_grass and ok_ood),
                "guard_ood_fp": ok_fp, "guard_grass_fp": ok_grass, "guard_ood_recall": ok_ood,
                "win": bool(ok_ci and ok_fp and ok_grass and ok_ood)}
    if arm == "C":
        d = r["d_recall"]
        ok_ci = d is not None and d["ci"][0] is not None and d["ci"][0] > 0
        ok_fp = r["arm_fp_mean"] is not None and r["arm_fp_mean"] <= 1.10 * r["base_fp_mean"]
        return {"set": fam, "ci_condition": ok_ci, "guard_condition": ok_fp, "win": bool(ok_ci and ok_fp)}
    d = r["d_fp"]
    ok_ci = d["ci"][0] is not None and d["ci"][1] < 0
    ok_rec = guard is not None and guard["mean"] >= -0.01
    return {"set": fam, "ci_condition": ok_ci, "guard_condition": ok_rec,
            "guard_recall_diff": guard and guard["mean"], "win": bool(ok_ci and ok_rec)}


def nine(results):
    """Every arm x set test of the primary-track comparisons present (the original 9 for N, R, C, plus the ladder's
    S, SP, SPvsS), with its fixed metric, raw p and Holm-adjusted p across all of them."""
    raw = {}
    for arm in ("N", "R", "C", "S", "SP", "SPvsS"):
        if arm not in results:
            continue
        for fam in FAMILIES:
            r = results[arm][fam]
            t = r["d_recall"] if metric(arm, fam) == "recall" else r["d_fp"]
            raw[f"{arm}:{fam}"] = t and t.get("p")
    adj = holm(raw)
    return {k: {"metric": metric(k.split(":")[0], k.split(":")[1]), "p": raw[k], "p_holm": adj[k],
                "primary": PRIMARY[k.split(":")[0]] == k.split(":")[1]} for k in raw}


if __name__ == "__main__":   # self-test of the statistics helpers
    for df, q in P.T975.items():
        assert abs(t_p_two_sided(q, df) - 0.05) < 1e-6, (df, t_p_two_sided(q, df))
    assert abs(t_p_two_sided(0.0, 4) - 1.0) < 1e-12
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert abs(h["a"] - 0.03) < 1e-12 and abs(h["c"] - 0.06) < 1e-12 and abs(h["b"] - 0.06) < 1e-12 and h["d"] is None
    tt = ttest([1.0, 2.0, 3.0])        # mean 2, sd 1, t = 2 * sqrt(3) = 3.4641, df 2 -> p = 0.07418
    assert abs(tt["p"] - 0.074180) < 1e-5, tt
    # ladder verdict on hand-made results
    mk = lambda dr, afp, bfp, dfp: {"d_recall": dr and ttest(dr), "arm_fp_mean": afp, "base_fp_mean": bfp, "d_fp": ttest(dfp)}
    good = {"suland_ood": mk([0.30, 0.35, 0.40], 0.10, 0.10, [0, 0, 0]), "suland_iid": mk([0.10, 0.12, 0.14], 1, 1, [0, 0, 0]),
            "grass": mk(None, 0.02, 0.01, [0.01, 0.01, 0.01])}
    assert verdict("S", good)["win"] and verdict("SPvsS", good)["win"]
    assert not verdict("S", {**good, "suland_ood": mk([0.30, 0.35, 0.40], 0.12, 0.10, [0, 0, 0])})["win"]   # OOD FP guard
    assert not verdict("S", {**good, "grass": mk(None, 0.1, 0.01, [0.09, 0.09, 0.09])})["win"]               # grass guard
    assert not verdict("S", {**good, "suland_ood": mk([-0.1, 0.2, 0.5], 0.1, 0.1, [0, 0, 0])})["win"]       # CI crosses 0
    assert not verdict("SPvsS", {**good, "suland_ood": mk([-0.03, -0.02, -0.04], 0.1, 0.1, [0, 0, 0])})["win"]  # OOD drop
    assert verdict("S", {**good, "suland_iid": mk([-0.5, -0.4, -0.3], 1, 1, [0, 0, 0])})["win"]             # IID not primary for S
    assert metric("SP", "grass") == "fp_per_image" and metric("SPvsS_t4", "suland_iid") == "recall"
    print("compare.py self-test OK")
