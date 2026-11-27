#!/usr/bin/env python3
"""RUN_LOG v3 amendment 4: the ONE disclosed third sealed look, for the inference-only candidate that
infer_dev.py selected on the dev halves.

    python src/v3/infer_sealed.py selftest   fast AP50 == map_eval.map_of on dev records (no sealed read)
    python src/v3/infer_sealed.py freeze     -> frozen_infer.json (selected candidate + hashes); once
    python src/v3/infer_sealed.py sealed     -> sealed_infer.{json,md} + RUN_LOG row; once
Primary: d mAP50 (candidate - S_sk) on pooled sealed SULAND (IID+OOD), mean over seeds 0-2, seed-stratified
image bootstrap (B 2000, seed 42; the same resampled images for both arms of a seed). Win iff CI lower > 0 and
guards: recall@thr95 d >= -0.02 on IID and OOD, OOD and grass FP/img@thr95 d <= +0.02 (means over seeds).
Plain S sealed records are the main pass's cached sealed_preds (same frozen checkpoints).
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import dump as D  # noqa: E402
import infer_dev as I  # noqa: E402
import map_eval as M  # noqa: E402
import protocol as P  # noqa: E402

FROZEN = C.V3 / "frozen_infer.json"
OUT = C.V3 / "sealed_infer.json"
CACHE = C.V3 / "infer_sealed_preds"
B, BOOT_SEED = 2000, 42
FAMS = ("grass", "suland_iid", "suland_ood")


def per_image_ap50(recs):
    """Per image: (confs, tp flags at IoU 0.5 with greedy one-to-one matching, n_gt) -- identical to map_of."""
    out = []
    for r in recs:
        g, dets = r["gt"], r["dets"]
        if not dets:
            out.append((np.zeros(0), np.zeros(0, bool), len(g)))
            continue
        order = np.argsort([-d["conf"] for d in dets], kind="stable")
        dets = [dets[i] for i in order]
        tp = np.zeros(len(dets), bool)
        if g:
            Mx = M.iou_mat([d["box"] for d in dets], g)
            taken = np.zeros(len(g), bool)
            for i in range(len(dets)):
                cand = np.where((Mx[i] >= 0.5) & ~taken)[0]
                if len(cand):
                    taken[cand[np.argmax(Mx[i, cand])]] = True
                    tp[i] = True
        out.append((np.array([d["conf"] for d in dets]), tp, len(g)))
    return out


def ap50_from(per, idx):
    confs = np.concatenate([per[i][0] for i in idx])
    tp = np.concatenate([per[i][1] for i in idx])
    n_gt = sum(per[i][2] for i in idx)
    if not n_gt:
        return np.nan
    o = np.argsort(-confs, kind="stable")
    tp = tp[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    return M.ap_curve(ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-12))


def selftest():
    import json as J
    fz = J.loads((C.V3 / "frozen.json").read_text(encoding="utf-8"))
    for k in range(3):
        recs = I.plain(fz, k, "suland_iid_dev") + I.plain(fz, k, "suland_ood_dev")
        per = per_image_ap50(recs)
        a, b = ap50_from(per, range(len(per))), M.map_of(recs)["map50"]
        print(k, a, b)
        assert abs(a - b) < 1e-9
    print("selftest OK")


def check_frozen():
    import freeze as F
    import score_sealed as S
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    errs = S.check_frozen(json.loads((C.V3 / "frozen.json").read_text(encoding="utf-8")))
    for f, key in ((C.V3 / "frozen.json", "frozen_main_sha256"), (C.V3 / "infer_dev.json", "infer_dev_sha256"),
                   (Path(I.__file__), "infer_dev_code_sha256"), (Path(__file__), "code_sha256")):
        if F.sha(f) != fz[key]:
            errs.append(f"{f.name} changed since freeze")
    assert not errs, "frozen state violated: " + "; ".join(errs)
    return fz


def cmd_freeze():
    import freeze as F
    assert not FROZEN.exists(), "frozen_infer.json exists: the freeze happens once"
    dev = json.loads((C.V3 / "infer_dev.json").read_text(encoding="utf-8"))
    assert set(dev["cands"]) == {"H", "T", "W", "A"}, "infer_dev.json must contain all four candidates"
    assert not dev["stop"] and dev["selected"], "no candidate qualified on dev: STOP (amendment 4)"
    fz = {"frozen_at": dt.datetime.now().isoformat(timespec="seconds"), "selected": dev["selected"],
          "frozen_main_sha256": F.sha(C.V3 / "frozen.json"), "infer_dev_sha256": F.sha(C.V3 / "infer_dev.json"),
          "infer_dev_code_sha256": F.sha(Path(I.__file__)), "code_sha256": F.sha(Path(__file__))}
    FROZEN.write_text(json.dumps(fz, indent=1), encoding="utf-8")
    with open(C.ROOT / "RUN_LOG.md", "a", encoding="utf-8") as f:
        f.write(f"| {dt.date.today()} | **v3 amendment 4: inference-candidate FREEZE** | `paper_results/v3/frozen_infer.json` "
                f"sha256 `{F.sha(FROZEN)[:16]}`; selected on dev: {dev['selected']}; no sealed image read yet. |\n")
    print(json.dumps(fz, indent=1))


def cmd_sealed():
    import score_sealed as S
    import freeze as F
    assert not OUT.exists(), "sealed_infer.json exists: this pass runs once"
    fzi = check_frozen()
    c = fzi["selected"]
    fz = json.loads((C.V3 / "frozen.json").read_text(encoding="utf-8"))
    items = {fam: S.half_items(fam, "sealed") for fam in FAMS}
    plain = {k: {fam: json.loads((C.V3 / "sealed_preds" / f"S_s{k}" / f"{fam}.json").read_text(encoding="utf-8"))
                 for fam in FAMS} for k in I.SEEDS}
    for k in I.SEEDS:
        for fam in FAMS:
            assert [r["name"] for r in plain[k][fam]] == [p.name for p in items[fam][0]], "sealed order mismatch"

    def cand(k, fam):
        if c == "W":
            return I.cached(CACHE / "W" / f"{fam}.json", lambda: I.wbf_records([plain[j][fam] for j in I.SEEDS]))
        if c == "T":
            from ultralytics import YOLO  # noqa: F401
            import tta_dev as TT
            return I.cached(CACHE / "T" / f"S_s{k}" / f"{fam}.json",
                            lambda: TT.predict_tta(fz["models"][f"S_s{k}"]["weights"], *items[fam]))
        from ultralytics import YOLO
        fn = {"H": I.predict_H, "A": I.predict_A}[c]
        return I.cached(CACHE / c / f"S_s{k}" / f"{fam}.json",
                        lambda: fn(YOLO(fz["models"][f"S_s{k}"]["weights"]), *items[fam]))

    candr = {k: {fam: cand(k, fam) for fam in FAMS} for k in I.SEEDS}
    thr = {k: {"plain": P.thr95(I.plain(fz, k, "v2_valid")),
               "cand": P.thr95(I.cand_recs(c, fz, k, "v2_valid", lambda: D.set_items("v2_valid")))} for k in I.SEEDS}
    for k in I.SEEDS:
        assert thr[k]["plain"] == fz["models"][f"S_s{k}"]["thr95"] if "thr95" in fz["models"][f"S_s{k}"] else True

    # primary: pooled SULAND mAP50, seed-stratified bootstrap
    pooled = {k: (per_image_ap50(plain[k]["suland_iid"] + plain[k]["suland_ood"]),
                  per_image_ap50(candr[k]["suland_iid"] + candr[k]["suland_ood"])) for k in I.SEEDS}
    full = {k: np.arange(len(pooled[k][0])) for k in I.SEEDS}
    d0 = [ap50_from(pooled[k][1], full[k]) - ap50_from(pooled[k][0], full[k]) for k in I.SEEDS]
    rng = np.random.default_rng(BOOT_SEED)
    bs = []
    for _ in range(B):
        ds = []
        for k in I.SEEDS:
            ix = rng.integers(0, len(full[k]), len(full[k]))
            ds.append(ap50_from(pooled[k][1], ix) - ap50_from(pooled[k][0], ix))
        bs.append(np.mean(ds))
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    rows, guards = {}, {}
    for k in I.SEEDS:
        r = {"thr95": thr[k], "pooled_map50": {"plain": ap50_from(pooled[k][0], full[k]),
                                               "cand": ap50_from(pooled[k][1], full[k])}}
        for fam in FAMS:
            r[fam] = {"pt_plain": P.point(plain[k][fam], thr[k]["plain"]),
                      "pt_cand": P.point(candr[k][fam], thr[k]["cand"]),
                      "map_plain": M.map_of(plain[k][fam]), "map_cand": M.map_of(candr[k][fam])}
        rows[k] = r
    mean = lambda f: float(np.mean([f(rows[k]) for k in I.SEEDS]))
    for fam in ("suland_iid", "suland_ood"):
        guards[f"{fam}_recall"] = mean(lambda r: r[fam]["pt_cand"]["recall"] - r[fam]["pt_plain"]["recall"])
    for fam in ("suland_ood", "grass"):
        guards[f"{fam}_fp"] = mean(lambda r: r[fam]["pt_cand"]["fp_per_image"] - r[fam]["pt_plain"]["fp_per_image"])
    gpass = (guards["suland_iid_recall"] >= -0.02 and guards["suland_ood_recall"] >= -0.02
             and guards["suland_ood_fp"] <= 0.02 and guards["grass_fp"] <= 0.02)
    win = bool(ci[0] > 0 and gpass)
    desc = {}
    for fam in ("suland_iid", "suland_ood"):
        for key in ("map50", "map50_95"):
            desc[f"{fam}_{key}"] = P.across([rows[k][fam]["map_cand"][key] - rows[k][fam]["map_plain"][key] for k in I.SEEDS])
    res = {"scored_at": dt.datetime.now().isoformat(timespec="seconds"), "selected": c,
           "primary": {"d_map50_per_seed": d0, "d_map50": float(np.mean(d0)), "ci": ci},
           "guards": guards, "guards_pass": bool(gpass), "verdict": "WIN" if win else "no win",
           "descriptive": desc, "rows": rows}
    OUT.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    fd = lambda x: f"{x['mean']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
    L = [f"# Third sealed look (RUN_LOG amendment 4): S + {c} vs S, sealed halves", "",
         f"Primary: pooled SULAND mAP50 d = {np.mean(d0):+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] (per seed "
         + ", ".join(f"{x:+.4f}" for x in d0) + f"); guards {', '.join(f'{k} {v:+.3f}' for k, v in guards.items())}",
         f"**Verdict: {res['verdict']}**", "", "| seed | pooled SULAND mAP50 S -> S+cand | IID R | OOD R | OOD FP | grass FP |",
         "|---|---|---|---|---|---|"]
    for k, r in rows.items():
        pp = lambda fam, key: f"{r[fam]['pt_plain'][key]:.3f} -> {r[fam]['pt_cand'][key]:.3f}"
        L.append(f"| {k} | {r['pooled_map50']['plain']:.3f} -> {r['pooled_map50']['cand']:.3f} | {pp('suland_iid','recall')} | "
                 f"{pp('suland_ood','recall')} | {pp('suland_ood','fp_per_image')} | {pp('grass','fp_per_image')} |")
    L += ["", "Descriptive (across-seed t-CI):", ""] + [f"- {k}: {fd(v)}" for k, v in desc.items()]
    (C.V3 / "sealed_infer.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(C.ROOT / "RUN_LOG.md", "a", encoding="utf-8") as f:
        f.write(f"| {dt.date.today()} | **v3 amendment 4: third sealed look (disclosed)** | `src/v3/infer_sealed.py`; "
                f"frozen_infer.json sha256 `{F.sha(FROZEN)[:16]}`; S + {c} vs S pooled sealed SULAND d mAP50 "
                f"{np.mean(d0):+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]; guards pass {gpass}; verdict **{res['verdict']}** |\n")
    print("\n".join(L))


if __name__ == "__main__":
    import torch
    torch.set_num_threads(16)
    {"selftest": selftest, "freeze": cmd_freeze, "sealed": cmd_sealed}[sys.argv[1]]()
