#!/usr/bin/env python3
"""The single sealed scoring pass (FINAL_PLAN_2DAY §4, D2-1). The ONLY code that reads sealed images.

    python src/v3/score_sealed.py                       # the one pass (needs paper_results/v3/frozen.json)
    python src/v3/score_sealed.py --dry-dev             # identical pipeline on the DEV halves (code test;
                                                        #   reads no sealed image, writes to scratch names)
    python src/v3/score_sealed.py --deviation "reason"  # re-run after a code bug; logged as a deviation

Before scoring it checks frozen.json: sealed-manifest sha256, scoring-code sha256 and every weights
sha256 must match; models and thresholds come only from frozen.json. Rules: compare.py docstring.
Outputs: paper_results/v3/sealed_scores.{json,md}, sealed predictions cached in
paper_results/v3/sealed_preds/<model>/<family>.json (for A1/A3), and a RUN_LOG.md row.
"""
import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import compare as K  # noqa: E402
import dump as D  # noqa: E402
import protocol as P  # noqa: E402

SETS = {"grass": ("grass_rumex", "grass_cofly"), "suland_iid": ("suland_test_iid",), "suland_ood": ("suland_test_ood",)}


def half_items(fam, half):
    rows = [r for r in csv.DictReader(open(C.V3 / "sealed_manifest.csv", encoding="utf-8"))
            if r["set"] in SETS[fam] and r["half"] == half]
    ims, labs = [], []
    for r in rows:
        base = C.SULAND / r["set"][len("suland_"):] if r["set"].startswith("suland") else C.EG / r["set"][len("grass_"):]
        ims.append(base / "images" / r["image"])
        labs.append(base / "labels" / (Path(r["image"]).stem + ".txt"))
    assert ims and len({p.name for p in ims}) == len(ims), f"{fam}/{half}: empty or duplicate names"
    return ims, labs


def check_frozen(fz):
    import freeze as F
    errs = []
    if F.sha(C.V3 / "sealed_manifest.csv") != fz["sealed_manifest_sha256"]:
        errs.append("sealed manifest changed")
    for c, h in fz["code_sha256"].items():
        if F.sha(C.ROOT / c) != h:
            errs.append(f"code changed since freeze: {c}")
    for m, r in fz["models"].items():
        if F.sha(r["weights"]) != r["weights_sha256"]:
            errs.append(f"weights changed: {m}")
    if "verifier_weights_sha256" in fz and F.sha(F.VERIFIER) != fz["verifier_weights_sha256"]:
        errs.append("crop-verifier weights changed")
    return errs


def frozen_dev_stand_in():
    """--dry-dev without a freeze: the same fields, built from the dev-time choices (dump.choose_ckpt)."""
    import dev_arms as A
    import freeze as F
    ms = [m for m in F.models() if A.available(m)]
    out = {"models": {}}
    for m in ms:
        ck = D.choose_ckpt(m)
        out["models"][m] = {"track": F.track(m), "ckpt": ck, "weights": str(D.run_dir(m) / "weights" / f"{ck}.pt"),
                            "thr95": P.thr95(D.get(m, ck, "v2_valid"))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-dev", action="store_true")
    ap.add_argument("--deviation", default=None)
    ap.add_argument("--skip-verifier", action="store_true", help="dry runs only: skip the slow crop-verifier row")
    a = ap.parse_args()
    half = "dev" if a.dry_dev else "sealed"
    tag = "drydev_" if a.dry_dev else ""
    out_json, out_md = C.V3 / f"{tag}sealed_scores.json", C.V3 / f"{tag}sealed_scores.md"
    cache = C.V3 / f"{tag}sealed_preds"
    fzp = C.V3 / "frozen.json"
    if a.dry_dev:
        fz = json.loads(fzp.read_text()) if fzp.exists() else frozen_dev_stand_in()
    else:
        assert fzp.exists(), "no frozen.json: run src/v3/freeze.py first"
        fz = json.loads(fzp.read_text())
        errs = check_frozen(fz)
        assert not errs, "frozen state violated: " + "; ".join(errs)
        assert not out_json.exists() or a.deviation, "sealed pass already ran; re-run only with --deviation \"reason\""
    thr = {m: r["thr95"] for m, r in fz["models"].items()}
    items = {fam: half_items(fam, half) for fam in K.FAMILIES}
    recs = {}
    for m, r in fz["models"].items():
        recs[m] = {}
        for fam in K.FAMILIES:
            f = cache / m / f"{fam}.json"
            if a.dry_dev:                 # dev predictions already cached by dump.py; the loader is checked on them
                recs[m][fam] = D.get(m, r["ckpt"], f"{fam}_dev")
                assert [x["name"] for x in recs[m][fam]] == [p.name for p in items[fam][0]], f"{m}/{fam}: loader mismatch"
            elif f.exists():              # predictions are deterministic; a crash or a --deviation re-run reuses them
                recs[m][fam] = json.loads(f.read_text(encoding="utf-8"))
            else:
                recs[m][fam] = D.predict(r["weights"], *items[fam])
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(recs[m][fam]), encoding="utf-8")
        print("predicted", m, flush=True)

    res = {"half": half, "scored_at": dt.datetime.now().isoformat(timespec="seconds"),
           "n_img": {fam: len(items[fam][0]) for fam in K.FAMILIES},
           "n_gt": {fam: sum(len(x["gt"]) for x in recs[next(iter(recs))][fam]) for fam in K.FAMILIES},
           "models": {}, "compare": {}, "deviation": a.deviation}
    for m in fz["models"]:
        t = thr[m]
        res["models"][m] = {"track": fz["models"][m]["track"], "thr95": t,
                            **{fam: (P.point(recs[m][fam], t) if t is not None else None) for fam in K.FAMILIES},
                            **{f"{fam}_nauc": P.nauc(recs[m][fam]) for fam in ("suland_iid", "suland_ood")},
                            "previously_viewed": sorted(f for f in K.FAMILIES if (m, f) in K.PREVIOUSLY_VIEWED)}
    for arm, tr in K.TRACKS.items():
        if not all(m in fz["models"] for m in tr["arm"] + tr["base"]):
            continue
        c = K.compare(tr["arm"], tr["base"], recs, thr, K.FAMILIES)
        c["recall_guard"] = K.pooled_recall_diff(tr["arm"], tr["base"], recs, thr) if arm in ("N", "R") else None
        c["verdict"] = K.verdict(arm, c, c["recall_guard"])
        res["compare"][arm] = c
    if "R" in res["compare"]:      # R's primary test on the never-viewed seeds only (s0 grass was seen in round 2)
        tr = K.TRACKS["R"]
        c = K.compare(tr["arm"], tr["base"], recs, thr, ("grass",), seeds_mask={1, 2, 3, 4})
        g = K.pooled_recall_diff(tr["arm"], tr["base"], recs, thr, seeds_mask={1, 2, 3, 4})
        res["R_s1_4_only"] = {"grass": c["grass"], "pairs": c["pairs"], "recall_guard": g, "verdict": K.verdict("R", c, g)}
    res["nine"] = K.nine(res["compare"])
    res["ladder"] = ladder(res["models"])
    res["verifier"] = None if a.skip_verifier else verifier_rows(fz, items, thr, cache)
    res["hardware"] = {f"{p} vs {q}": {fam: {"pc": P.point(recs[p][fam], thr[p]), "t4": P.point(recs[q][fam], thr[q])}
                                       for fam in K.FAMILIES}
                       for p, q in K.HW_PAIRS if p in thr and q in thr and thr[p] is not None and thr[q] is not None}
    out_json.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    write_md(res, out_md)
    if not a.dry_dev:
        import freeze as F
        row = (f"| {res['scored_at'][:10]} | **v3 sealed scoring pass{' (DEVIATION: ' + a.deviation + ')' if a.deviation else ''}** | "
               f"`src/v3/score_sealed.py` on the sealed halves (grass {res['n_img']['grass']}, SULAND-IID "
               f"{res['n_img']['suland_iid']}, SULAND-OOD {res['n_img']['suland_ood']} images); frozen.json sha256 "
               f"`{F.sha(fzp)[:16]}`, manifest `{fz['sealed_manifest_sha256'][:16]}`; verdicts: "
               + "; ".join(f"{k} {'WIN' if v['verdict']['win'] else 'no win'}" for k, v in res["compare"].items())
               + f". Output `paper_results/v3/sealed_scores.md`. |\n")
        with open(C.ROOT / "RUN_LOG.md", "a", encoding="utf-8") as f:
            f.write(row)
    print(out_md.read_text(encoding="utf-8"))


LADDER_ROWS = (("base", "row 0: base YOLOv8s"), ("S", "row 1: + SULAND training videos"), ("SP", "row 2: + P2 head"))


def ladder(models):
    """Mean over seeds 0-2 of FP/img and recall per set, per ladder row and track (descriptive; tests are in compare)."""
    out = {}
    for tr, suf in (("PC", ""), ("T4", "_t4")):
        for arm, label in LADDER_ROWS:
            ms = [f"{arm}_s{k}{suf}" for k in range(3)
                  if f"{arm}_s{k}{suf}" in models and models[f"{arm}_s{k}{suf}"]["thr95"] is not None]
            if not ms:
                continue
            row = {"label": label, "models": ms}
            for fam in K.FAMILIES:
                pts = [models[m][fam] for m in ms]
                row[fam] = {"fp_per_image": sum(q["fp_per_image"] for q in pts) / len(pts),
                            "recall": None if pts[0]["recall"] is None else sum(q["recall"] for q in pts) / len(pts)}
            out[f"{tr}:{arm}"] = row
    return out


def verifier_rows(fz, items, thr, cache):
    """Ladder row 3 (secondary): the paper's MobileNet crop verifier (stage2_indep s0) on base_s0, S_s0 and SP_s0.
    Per model: records with verifier scores on v2 val/test (conf 0.005), rule-A tau/pi chosen on val exactly as the
    paper pipeline (twostage_repartition.run_one), then the fixed v3 threshold rule on the filtered val records; the
    same filter on the sealed halves. Reported next to the same model without the verifier, paired bootstrap."""
    import two_stage_eval as ts
    import twostage_repartition as rp
    cls = C.ROOT / "paper_results" / "stage2_indep" / "s0" / "cls" / "best.pt"
    out = {}
    for m in ("base_s0", "S_s0", "SP_s0"):
        if m not in fz["models"] or thr.get(m) is None:
            continue
        w = fz["models"][m]["weights"]
        cdir = cache / f"{m}+verifier"          # drydev_sealed_preds on a dry run
        cdir.mkdir(parents=True, exist_ok=True)

        def recs_for(key, ims):
            f = cdir / f"{key}.json"
            if f.exists():
                return json.loads(f.read_text(encoding="utf-8"))
            r = []
            for d in sorted({q.parent for q in ims}, key=str):
                names = [q.name for q in ims if q.parent == d]
                r += ts.build_records(str(w), str(cls), str(d), str(d.parent / "labels"), conf=0.005, crop_size=224,
                                      device="cpu", names=names)
            order = {q.name: i for i, q in enumerate(ims)}
            r.sort(key=lambda x: order[x["name"]])
            f.write_text(json.dumps(r), encoding="utf-8")
            return r

        val = recs_for("v2_valid", C.images(C.V2 / "valid" / "images"))
        test = recs_for("v2_test", C.images(C.V2 / "test" / "images"))
        r = rp.run_one(val, test, 0.005)
        tau, pi = r["tau"], (1.01 if r["pi"] is None or r["guard"] else r["pi"])

        def filt(R):
            return [{**x, "dets": [d for d in x["dets"] if r["guard"] or d["conf"] >= pi or d["cls_p"] >= tau]} for x in R]

        t = P.thr95(filt(val))
        row = {"tau": tau, "pi": pi, "guard": r["guard"], "thr95": t, "thr95_without": thr[m]}
        for fam in K.FAMILIES:
            R = recs_for(fam, items[fam][0])
            row[fam] = {"with": P.point(filt(R), t) if t is not None else None, "without": P.point(R, thr[m]),
                        "paired": P.paired(filt(R), R, t, thr[m]) if t is not None else None}
        out[m] = row
    return out


def write_md(res, path):
    f = lambda p: "-" if p is None else (f"{p['fp_per_image']:.3f} / {p['recall']:.3f}" if p["recall"] is not None
                                         else f"{p['fp_per_image']:.3f}")
    ci = lambda t: "-" if t is None or t["ci"][0] is None else f"{t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]"
    pv = lambda p: "-" if p is None else f"{p:.4f}"
    L = [f"# {'DRY RUN ON DEV HALVES (code test, not results)' if res['half'] == 'dev' else 'Sealed scores (single pass)'}", "",
         f"Images: grass {res['n_img']['grass']}, SULAND-IID {res['n_img']['suland_iid']} ({res['n_gt']['suland_iid']} mines), "
         f"SULAND-OOD {res['n_img']['suland_ood']} ({res['n_gt']['suland_ood']} mines). FP/img / recall at each model's frozen "
         f"val threshold. * = this (model, set) was seen in round 2 (previously viewed).", "",
         "| model | track | thr95 | grass FP PC → T4 | SULAND-IID | SULAND-OOD | nAUC IID | nAUC OOD |", "|---|---|---|---|---|---|---|---|"]
    for m, r in res["models"].items():
        s = lambda fam: f(r[fam]) + ("*" if fam in r["previously_viewed"] else "")
        na = lambda k: "n.r." if r[k] is None else f"{r[k]:.3f}"
        L.append(f"| {m} | {r['track']} | {r['thr95'] if r['thr95'] is not None else 'not reached'} | {s('grass')} | "
                 f"{s('suland_iid')} | {s('suland_ood')} | {na('suland_iid_nauc')} | {na('suland_ood_nauc')} |")
    L += ["", "## Primary tests", "", "| arm | set | seeds | across-seed difference [95% t-CI] | guard | verdict |", "|---|---|---|---|---|---|"]
    for arm, c in res["compare"].items():
        v = c["verdict"]
        rec = arm in K.RECALL_ARMS
        d = c[v["set"]]["d_recall"] if rec else c[v["set"]]["d_fp"]
        o = c["suland_ood"]
        if arm in K.LADDER:
            g = (f"OOD FP {o['arm_fp_mean']:.3f} vs 1.10 x {o['base_fp_mean']:.3f} ({'ok' if v['guard_ood_fp'] else 'FAIL'}); "
                 f"grass d FP {c['grass']['d_fp']['mean']:+.3f} ({'ok' if v['guard_grass_fp'] else 'FAIL'})"
                 + (f"; OOD d recall {ci(o['d_recall'])} ({'ok' if v['guard_ood_recall'] else 'FAIL'})"
                    if arm.startswith("SPvsS") else ""))
        elif arm == "C":
            g = f"arm FP {o['arm_fp_mean']:.3f} vs 1.10 x {o['base_fp_mean']:.3f}"
        else:
            g = f"pooled SULAND d recall {ci(c['recall_guard'])}"
        role = " (T4 replication)" if arm in K.REPLICATION else ""
        L.append(f"| {arm}{role} | {v['set']} | {len(c['pairs'])} | {'d recall' if rec else 'd FP/img'} {ci(d)} | {g} | "
                 f"**{'WIN' if v['win'] else 'no win'}** |")
    if "R_s1_4_only" in res:
        x = res["R_s1_4_only"]
        L.append(f"| R (s1-4 only, never viewed) | grass | {len(x['pairs'])} | d FP/img {ci(x['grass']['d_fp'])} | "
                 f"pooled SULAND d recall {ci(x['recall_guard'])} | **{'WIN' if x['verdict']['win'] else 'no win'}** |")
    L += ["", "## Improvement ladder (mean over seeds 0-2; FP/img / recall at each model's frozen threshold)", "",
          "| track | row | models | grass FP | SULAND-IID | SULAND-OOD |", "|---|---|---|---|---|---|"]
    for k, r in res.get("ladder", {}).items():
        L.append(f"| {k.split(':')[0]} | {r['label']} | {len(r['models'])} | {f(r['grass'])} | {f(r['suland_iid'])} | "
                 f"{f(r['suland_ood'])} |")
    if res.get("verifier"):
        L += ["", "## Row 3 (secondary): crop verifier, seed 0", "",
              "| model | tau / pi | thr95 with / without | set | with verifier | without | d FP/img [95% CI] | d recall [95% CI] |",
              "|---|---|---|---|---|---|---|---|"]
        for m, r in res["verifier"].items():
            for fam in K.FAMILIES:
                x, b = r[fam], r[fam]["paired"]
                dr = ("-" if b is None or "d_recall" not in b
                      else f"{b['d_recall']:+.3f} [{b['d_recall_ci'][0]:+.3f}, {b['d_recall_ci'][1]:+.3f}]")
                dfp = "-" if b is None else f"{b['d_fp']:+.3f} [{b['d_fp_ci'][0]:+.3f}, {b['d_fp_ci'][1]:+.3f}]"
                L.append(f"| {m} | {r['tau']} / {r['pi']} | {r['thr95']} / {r['thr95_without']} | {fam} | {f(x['with'])} | "
                         f"{f(x['without'])} | {dfp} | {dr} |")
    L += ["", f"## All {len(res['nine'])} arm x set comparisons of the primary track (Holm across {len(res['nine'])})", "", "| comparison | metric | d [95% t-CI] | p | p (Holm) | primary |",
          "|---|---|---|---|---|---|"]
    for k, v in res["nine"].items():
        arm, fam = k.split(":")
        c = res["compare"][arm][fam]
        L.append(f"| {arm} vs base, {fam} | {v['metric']} | {ci(c['d_recall'] if v['metric'] == 'recall' else c['d_fp'])} | "
                 f"{pv(v['p'])} | {pv(v['p_holm'])} | {'yes' if v['primary'] else ''} |")
    L += ["", "## Per-seed paired bootstraps (image-level, B = 2000)", "", "| arm | base | set | d FP/img [95% CI] | d recall [95% CI] |",
          "|---|---|---|---|---|"]
    for arm, c in res["compare"].items():
        for fam in K.FAMILIES:
            for s in c[fam]["seeds"]:
                b = s["paired"]
                dr = f"{b['d_recall']:+.3f} [{b['d_recall_ci'][0]:+.3f}, {b['d_recall_ci'][1]:+.3f}]" if "d_recall" in b else "-"
                L.append(f"| {s['arm']} | {s['base']} | {fam} | {b['d_fp']:+.3f} [{b['d_fp_ci'][0]:+.3f}, {b['d_fp_ci'][1]:+.3f}] | {dr} |")
    L += ["", "## Hardware appendix: same seed, PC vs T4", "", "| pair | grass FP PC → T4 | SULAND-IID PC → T4 | SULAND-OOD PC → T4 |",
          "|---|---|---|---|"]
    for k, v in res["hardware"].items():
        L.append(f"| {k} | {f(v['grass']['pc'])} → {f(v['grass']['t4'])} | {f(v['suland_iid']['pc'])} → {f(v['suland_iid']['t4'])} | "
                 f"{f(v['suland_ood']['pc'])} → {f(v['suland_ood']['t4'])} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import torch
    torch.set_num_threads(6)
    main()
