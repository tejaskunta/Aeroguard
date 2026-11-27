#!/usr/bin/env python3
"""Supplement tables for the v3 paper, generated from paper_results/v3/*.json -> paper/supp_tables.tex.

    python src/v3/make_supplement.py
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

V3 = C.V3
J = lambda n: json.loads((V3 / n).read_text(encoding="utf-8"))
OUT = C.ROOT / "paper" / "supp_tables.tex"


def esc(s):
    return str(s).replace("_", "\\_")


def n3(x):
    return "--" if x is None else f"{x:.3f}"


def sg(x):
    return "--" if x is None else (f"$-${abs(x):.3f}" if x < 0 else f"$+${x:.3f}")


def ci(c):
    return "--" if c is None or c[0] is None else f"[{sg(c[0])}, {sg(c[1])}]"


def pt(p):
    if p is None:
        return "n.r."
    return n3(p["fp_per_image"]) if p.get("recall") is None else f"{n3(p['fp_per_image'])} / {n3(p['recall'])}"


def table(caption, label, cols, header, rows, star=False, size="\\scriptsize"):
    env = "table*" if star else "table"
    L = [f"\\begin{{{env}}}[!htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size,
         "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{cols}}}", "\\toprule", header + " \\\\", "\\midrule"]
    L += [r + " \\\\" for r in rows]
    L += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}", ""]
    return "\n".join(L)


def main():
    ss, sv, vd, si, idv, mp, sb = (J("sealed_scores.json"), J("sealed_vs.json"), J("vs_dev.json"), J("sealed_infer.json"),
                                   J("infer_dev.json"), J("map_suland.json"), J("size_bins.json"))
    T = []

    # S1 every model, sealed
    rows = []
    for m, r in ss["models"].items():
        pv = "*" if r.get("previously_viewed") else ""
        rows.append(f"{esc(m)}{pv} & {r['track']} & {r['thr95']} & {pt(r['grass'])} & {pt(r['suland_iid'])} & {pt(r['suland_ood'])}")
    T.append(table("Look 1: every model on the sealed halves at its thr95. FP/img / recall. "
                   "* = some (model, set) pairs of this model were scored before the dev/sealed split (Section~S2).",
                   "tab:s-all", "llcccc", "Model & Track & thr95 & Grass FP & SULAND-IID & SULAND-OOD", rows))

    # S2 Holm table
    rows = []
    for k, r in ss["nine"].items():
        arm, fam = k.split(":")
        c = ss["compare"][arm][fam]["d_fp" if r["metric"] == "fp_per_image" else "d_recall"]
        rows.append(f"{esc(arm)} vs base, {esc(fam)} & {esc(r['metric'])} & {sg(c['mean'])} {ci(c['ci'])} & {r['p']:.4f} & "
                    f"{r['p_holm']:.4f} & {'yes' if r['primary'] else ''}")
    T.append(table("Look 1: the 18 arm-by-set comparisons of the primary (PC) track, across-seed $t$ test, "
                   "Holm-corrected. SPvsS compares SP with S. C is on the T4 track.",
                   "tab:s-holm", "llcccc", "Comparison & Metric & $\\Delta$ [95\\% $t$-CI] & $p$ & $p$ (Holm) & Primary", rows))

    # S3 per-seed bootstraps, S and SP vs base
    rows = []
    for arm in ("S", "SP", "S_t4", "SP_t4"):
        c = ss["compare"][arm]
        for fam in ("grass", "suland_iid", "suland_ood"):
            for sd in c[fam]["seeds"]:
                p = sd["paired"]
                dr = f"{sg(p['d_recall'])} {ci(p['d_recall_ci'])}" if p.get("d_recall") is not None else "--"
                rows.append(f"{esc(sd['arm'])} & {esc(sd['base'])} & {esc(fam)} & {sg(p['d_fp'])} {ci(p['d_fp_ci'])} & {dr}")
    T.append(table("Look 1: per-seed paired image bootstraps ($B=2000$) for the ladder models against the base model.",
                   "tab:s-seeds", "lllcc", "Model & Base & Set & $\\Delta$FP/img [95\\% CI] & $\\Delta$recall [95\\% CI]", rows))

    # S4 hardware pairs
    rows = []
    for k, v in ss["hardware"].items():
        rows.append(f"{esc(k)} & " + " & ".join(f"{pt(v[f]['pc'])} $\\rightarrow$ {pt(v[f]['t4'])}"
                                                  for f in ("grass", "suland_iid", "suland_ood")))
    T.append(table("Same seed, same recipe, two machines (sealed). FP/img / recall, PC $\\rightarrow$ T4.",
                   "tab:s-hw", "lccc", "Pair & Grass FP & SULAND-IID & SULAND-OOD", rows, star=True))

    # S5 retrained verifier: dev (both variants) and sealed
    rows = []
    for tag, src in (("dev V1", vd["variants"]["V1"]), ("dev V2", vd["variants"]["V2"]), ("sealed V2", sv["eval"])):
        for fam in ("suland_pooled", "suland_iid", "suland_ood", "grass"):
            e = src[fam]
            dr = f"{sg(e['d_recall'])} {ci(e['d_recall_ci'])}" if e.get("d_recall") is not None else "--"
            rows.append(f"{tag} & {esc(fam)} & {sg(e['d_fp'])} {ci(e['d_fp_ci'])} & {dr} & "
                        + ", ".join(sg(x) for x in e["per_seed_d_fp"]))
    T.append(table("Look 2: crop verifier retrained for S (S + V$_S$ $-$ S), seed-stratified bootstrap over seeds 0--2. "
                   "V1: one negative per positive per epoch; V2: three. V2 was chosen on dev by the pre-declared rule.",
                   "tab:s-vs", "llccc", "Variant & Set & $\\Delta$FP/img [95\\% CI] & $\\Delta$recall [95\\% CI] & per-seed $\\Delta$FP",
                   rows, star=True))
    rows = []
    for k, r in vd["variants"]["V2"]["thresholds"].items():
        rows.append(f"{k} & {r['c0']} & {r['pi'] if r['pi'] is not None else 'none'} & {r['tau']} & {r['thr95']} & "
                    f"{r['valc_fp_stage1']:.2f} $\\rightarrow$ {r['valc_fp_two_stage']:.2f} & "
                    f"{r['valc_recall_stage1']:.3f} $\\rightarrow$ {r['valc_recall_two_stage']:.3f}")
    T.append(table("Look 2: frozen verifier settings per seed (variant V2), chosen on validation images only.",
                   "tab:s-vsthr", "cccccc c", "Seed & $c_0$ & $\\pi$ & $\\tau$ & thr95 & VALC FP/img & VALC recall", rows))

    # S6 inference candidates on dev
    rows = []
    for c, r in idv["cands"].items():
        per = "; ".join(f"{r['rows'][k]['pooled_map']['plain']['map50']:.3f}$\\rightarrow${r['rows'][k]['pooled_map']['cand']['map50']:.3f}"
                        for k in ("0", "1", "2"))
        g = r["guards"]
        gtxt = ", ".join(sg(v) for v in g.values()) if g else "thr95 n.r."
        rows.append(f"{c} & {per} & {sg(r['gain_map50_95_across']['mean'])} & {gtxt} & {'yes' if r['qualifies'] else 'no'}")
    T.append(table("Look 3 selection on the dev halves: pooled dev SULAND mAP$_{50}$ per seed (S $\\rightarrow$ S + candidate), "
                   "mean mAP$_{50:95}$ gain, guards ($\\Delta$ IID recall, OOD recall, OOD FP/img, grass FP/img) and qualification. "
                   f"Selected: {idv['selected']}.",
                   "tab:s-cand", "lcccc", "Cand. & pooled mAP$_{50}$, seeds 0/1/2 & $\\Delta$mAP$_{50:95}$ & Guards & Qualifies",
                   rows, star=True))

    # S7 look 3 per seed sealed
    rows = []
    for k, r in si["rows"].items():
        rows.append(f"{k} & {r['pooled_map50']['plain']:.3f} $\\rightarrow$ {r['pooled_map50']['cand']:.3f} & "
                    + " & ".join(f"{pt(r[f]['pt_plain'])} $\\rightarrow$ {pt(r[f]['pt_cand'])}" for f in ("suland_iid", "suland_ood", "grass")))
    T.append(table(f"Look 3 on the sealed halves, per S seed (S $\\rightarrow$ S + W). Primary: pooled $\\Delta$mAP$_{{50}}$ "
                   f"{sg(si['primary']['d_map50'])} {ci(si['primary']['ci'])}; verdict {si['verdict']}.",
                   "tab:s-w", "lcccc", "Seed & pooled mAP$_{50}$ & SULAND-IID & SULAND-OOD & Grass FP", rows, star=True))

    # S8 mAP per model
    rows = []
    for m, r in mp["models"].items():
        rows.append(f"{esc(m)} & {r['suland_iid']['map50']:.3f} & {r['suland_iid']['map50_95']:.3f} & "
                    f"{r['suland_ood']['map50']:.3f} & {r['suland_ood']['map50_95']:.3f}")
    T.append(table("mAP of every model on the full SULAND test sets (dev + sealed halves; descriptive).",
                   "tab:s-map", "lcccc", "Model & IID mAP$_{50}$ & IID mAP$_{50:95}$ & OOD mAP$_{50}$ & OOD mAP$_{50:95}$", rows))

    # S9 size bins
    rows = []
    for tr in ("PC", "T4"):
        mm = sb["tracks"][tr]["mean"]
        for fam in ("suland_iid", "suland_ood", "v2_test"):
            rows.append(f"{tr} & {esc(fam)} & $n$ & " + " & ".join(str(int(x)) for x in mm["base"]["n"][fam]))
            for arm in ("base", "S", "SP"):
                rows.append(f" & & {arm} & " + " & ".join(f"{x:.2f}" for x in mm[arm][fam]))
    T.append(table("Recall by mine size (pixels), mean over seeds 0--2 at each model's thr95. SULAND sets: sealed halves; "
                   "v2\\_test: development only.", "tab:s-size", "lllcccc",
                   "Track & Set & & $<16$ & 16--32 & 32--64 & $\\ge 64$", rows))

    # amendment 5: robustness and controls (descriptive)
    if (V3 / "cluster_boot.json").exists():
        cb = J("cluster_boot.json")
        rows = []
        for k, lab in (("S", "S $-$ base, OOD recall (look 1)"), ("W", "W $-$ S, pooled mAP$_{50}$ (look 3)")):
            r = cb[k]
            rows.append(f"{lab} & {sg(r['point'])} & {ci(r['cluster_ci'])} & {len(r['units'])} & "
                        f"{sg(r['lovo_min'])} to {sg(r['lovo_max'])}")
        T.append(table("Video-level robustness of the two primaries the claims rest on (amendment 5c): whole videos "
                       "resampled (same draw for every seed, $B=2000$) and leave-one-video-out range. Cached sealed "
                       "predictions only.", "tab:s-cluster", "lcccc",
                       "Result & Point & Video-cluster 95\\% CI & Videos & Leave-one-out range", rows, star=True))
    if (V3 / "nms_ensemble.json").exists():
        ne = J("nms_ensemble.json")
        rows = []
        for n, r in ne["rows"].items():
            p = r["points"]
            rows.append(f"{n} & {r['pooled_map50']:.3f} & " + ", ".join(sg(x) for x in r["gain_map50_per_seed"])
                        + f" & {sg(r['gain_map50_95']['mean'])} & {r['thr95']} & {pt(p['suland_ood_dev'])} & {pt(p['grass_dev'])}")
        T.append(table("NMS merging vs weighted box fusion of the same three S seeds, dev halves (amendment 5b). "
                       f"S alone: pooled dev mAP$_{{50}}$ {ne['S_mean_pooled_map50']:.3f} (mean of seeds).",
                       "tab:s-nms", "lcccccc", "Merging & pooled mAP$_{50}$ & gain per seed & $\\Delta$mAP$_{50:95}$ & "
                       "thr95 & dev OOD FP / R & dev grass FP", rows, star=True))
    if (V3 / "so_dev.json").exists():
        so = J("so_dev.json")
        rows = []
        for m, r in so["models"].items():
            p = r.get("points")
            rows.append(f"{esc(m)} & {r['ckpt']} & {r['thr95'] if r['thr95'] is not None else 'n.r.'} & "
                        f"{r['iid']['map50']:.3f} & {r['ood']['map50']:.3f} & {r['pooled']['map50']:.3f} & "
                        f"{pt(p['suland_ood_dev']) if p else 'n.r.'} & {pt(p['v2_test']) if p else 'n.r.'}")
        T.append(table("SULAND-only control SO vs S and base, dev halves and the drone corpus's development test split "
                       "(amendment 5a).", "tab:s-so", "lccccccc",
                       "Model & ckpt & thr95 & dev IID mAP$_{50}$ & dev OOD mAP$_{50}$ & pooled & dev OOD FP / R & v2 test FP / R",
                       rows, star=True))

    OUT.write_text("% Generated by src/v3/make_supplement.py -- do not edit by hand.\n" + "\n".join(T), encoding="utf-8")
    print(f"wrote {OUT} ({len(T)} tables)")


if __name__ == "__main__":
    main()
