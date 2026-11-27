#!/usr/bin/env python3
"""Every number the v3 paper quotes, generated from committed result files -> paper/facts.tex (LaTeX macros)
and paper_results/v3/paper_facts.{json,md}.

Also computes two DESCRIPTIVE, not pre-registered quantities from cached predictions only (no model is run, no
new image is read): (i) mAP of S + W on the full SULAND test sets (dev + sealed), (ii) the same W fusion applied
to the T4 replication models S_s{0,1,2}_t4 on their cached sealed predictions.

    python src/v3/make_facts.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import dump as D  # noqa: E402
import infer_dev as I  # noqa: E402
import infer_sealed as IS  # noqa: E402
import map_eval as M  # noqa: E402
import protocol as P  # noqa: E402

V3 = C.V3
J = lambda n: json.loads((V3 / n).read_text(encoding="utf-8"))


def f3(x):
    return f"{x:.3f}"


def fs(x, d=3):
    return f"{x:+.{d}f}".replace("-", "$-$") if x < 0 else f"$+${x:.{d}f}"


def ci(lo, hi, d=3):
    return f"[{fs(lo, d)}, {fs(hi, d)}]"


def pts(x):  # mAP fraction -> points with one decimal
    return f"{100 * x:.1f}"


def main():
    fz = J("frozen.json")
    ss, sv, si, idv, mp = J("sealed_scores.json"), J("sealed_vs.json"), J("sealed_infer.json"), J("infer_dev.json"), J("map_suland.json")
    da, sb = J("dev_arms.json"), J("size_bins.json")
    F = {}

    # sealed set sizes
    for fam in ("grass", "suland_iid", "suland_ood"):
        F[f"n{fam.replace('_', '')}"] = str(ss["n_img"][fam])
    F["ngtiid"], F["ngtood"] = str(ss["n_gt"]["suland_iid"]), str(ss["n_gt"]["suland_ood"])

    # ladder rows (sealed, mean over seeds 0-2)
    for tr in ("PC", "T4"):
        for arm in ("base", "S", "SP"):
            r = ss["ladder"][f"{tr}:{arm}"]
            k = f"{tr.lower()}{arm.lower()}"
            F[f"{k}grassfp"] = f3(r["grass"]["fp_per_image"])
            for fam, s in (("suland_iid", "iid"), ("suland_ood", "ood")):
                F[f"{k}{s}fp"] = f3(r[fam]["fp_per_image"])
                F[f"{k}{s}r"] = f3(r[fam]["recall"])
    # S + W (one fused model; same point for every seed pair)
    w = si["rows"]["0"]
    F["wgrassfp"] = f3(w["grass"]["pt_cand"]["fp_per_image"])
    for fam, s in (("suland_iid", "iid"), ("suland_ood", "ood")):
        F[f"w{s}fp"] = f3(w[fam]["pt_cand"]["fp_per_image"])
        F[f"w{s}r"] = f3(w[fam]["pt_cand"]["recall"])
    F["wthr"] = str(w["thr95"]["cand"])

    # primary tests, main pass
    for arm in ("S", "SP", "SPvsS", "S_t4", "SP_t4"):
        c = ss["compare"][arm]
        fam = "suland_iid" if arm.startswith("SPvsS") else "suland_ood"
        d = c[fam]["d_recall"]
        k = arm.replace("_", "").lower()
        F[f"{k}dr"] = fs(d["mean"])
        F[f"{k}drci"] = ci(*d["ci"])
    F["sdriid"] = fs(ss["compare"]["S"]["suland_iid"]["d_recall"]["mean"])
    F["sdriidci"] = ci(*ss["compare"]["S"]["suland_iid"]["d_recall"]["ci"])
    F["spholm"] = f"{ss['nine']['S:suland_ood']['p_holm']:.4f}"
    F["ooodceil"] = f3(1.10 * ss["ladder"]["PC:base"]["suland_ood"]["fp_per_image"])
    for arm in ("R", "N"):
        c = ss["compare"][arm]
        F[f"{arm.lower()}dfp"] = fs(c["grass"]["d_fp"]["mean"])
        F[f"{arm.lower()}dfpci"] = ci(*c["grass"]["d_fp"]["ci"])
        F[f"{arm.lower()}guard"] = fs(c["recall_guard"]["mean"])
    F["cdr"] = fs(ss["compare"]["C"]["suland_ood"]["d_recall"]["mean"])
    F["cdrci"] = ci(*ss["compare"]["C"]["suland_ood"]["d_recall"]["ci"])

    # old verifier on S_s0 (secondary row 3)
    vr = ss["verifier"]["S_s0"]
    F["ovooddfp"] = fs(vr["suland_ood"]["paired"]["d_fp"])
    F["oviiddr"] = fs(vr["suland_iid"]["paired"]["d_recall"])

    # V_S second pass
    ev = sv["eval"]
    F["vsdfp"] = fs(ev["suland_pooled"]["d_fp"])
    F["vsdfpci"] = ci(*ev["suland_pooled"]["d_fp_ci"])
    F["vsgrassdfp"] = fs(ev["grass"]["d_fp"])
    F["vsgrassdfpci"] = ci(*ev["grass"]["d_fp_ci"])
    F["vsdevdfp"] = fs(J("vs_dev.json")["variants"]["V2"]["suland_pooled"]["d_fp"])

    # W third pass
    pr = si["primary"]
    F["wdmap"] = fs(pr["d_map50"])
    F["wdmapci"] = ci(*pr["ci"])
    F["wdmappts"] = f"{100 * pr['d_map50']:.1f}"
    F["wdmapptsci"] = f"{100 * pr['ci'][0]:.1f}--{100 * pr['ci'][1]:.1f}"
    F["wdmapseeds"] = ", ".join(f"{100 * x:+.1f}".replace("-", "$-$") for x in pr["d_map50_per_seed"])
    for k, v in si["guards"].items():
        F["wg" + k.replace("_", "").replace("suland", "")] = fs(v)
    F["woodmapdesc"] = fs(si["descriptive"]["suland_ood_map50"]["mean"])
    F["woodmapdescci"] = ci(*si["descriptive"]["suland_ood_map50"]["ci"])
    F["wiidmapdesc"] = fs(si["descriptive"]["suland_iid_map50"]["mean"])
    F["wiidmapdescci"] = ci(*si["descriptive"]["suland_iid_map50"]["ci"])
    F["wpooledS"] = f3(np.mean([si["rows"][k]["pooled_map50"]["plain"] for k in ("0", "1", "2")]))
    F["wpooledW"] = f3(si["rows"]["0"]["pooled_map50"]["cand"])

    # dev candidates
    names = {"H": "devH", "T": "devT", "W": "devW", "A": "devA"}
    for c, k in names.items():
        F[k] = fs(idv["cands"][c]["gain_map50_across"]["mean"])
        F[k + "seeds"] = ", ".join(f"{x:+.3f}".replace("-", "$-$") for x in idv["cands"][c]["gain_map50"])
    F["devAfp"] = fs(idv["cands"]["A"]["guards"]["grass_dev_fp"])

    # mAP on the full SULAND test (descriptive)
    for tr in ("PC", "T4"):
        for arm in ("base", "S", "SP"):
            r = mp["rows"][f"{tr}:{arm}"]
            k = f"map{tr.lower()}{arm.lower()}"
            for fam, s in (("suland_iid", "iid"), ("suland_ood", "ood")):
                F[f"{k}{s}"] = f3(r[f"{fam}_map50"]["mean"])
                F[f"{k}{s}c"] = f3(r[f"{fam}_map50_95"]["mean"])
        for hi, lo in (("S", "base"), ("SP", "S")):
            r = mp["rows"][f"{tr}:{hi}-{lo}"]
            k = f"map{tr.lower()}{hi.lower()}{lo.lower()}"
            for fam, s in (("suland_iid", "iid"), ("suland_ood", "ood")):
                F[f"{k}{s}"] = fs(r[f"{fam}_map50"]["mean"])
                F[f"{k}{s}ci"] = ci(*r[f"{fam}_map50"]["ci"])
    chk = mp["check"]
    F["mapchkS"] = f"{chk['S_s0']['ours']['map50']:.3f} vs {chk['S_s0']['ultralytics']['map50']:.3f}"
    F["mapchkB"] = f"{chk['base_s0']['ours']['map50']:.3f} vs {chk['base_s0']['ultralytics']['map50']:.3f}"

    # descriptive: W on full SULAND test (PC) and W on T4 models (sealed, cached)
    desc = {}
    for fam in ("suland_iid", "suland_ood"):
        dev = I.cached(I.OUT / "W" / f"{fam}_dev.json", lambda: None)
        sea = json.loads((IS.CACHE / "W" / f"{fam}.json").read_text(encoding="utf-8"))
        mm = M.map_of(dev + sea)
        desc[f"pc_full_{fam}"] = mm
        F[f"mapw{fam[-3:]}"] = f3(mm["map50"])
        F[f"mapw{fam[-3:]}c"] = f3(mm["map50_95"])
    t4 = {}
    for fam in ("grass", "suland_iid", "suland_ood"):
        t4[fam] = [json.loads((V3 / "sealed_preds" / f"S_s{k}_t4" / f"{fam}.json").read_text(encoding="utf-8")) for k in range(3)]
    wt4 = {fam: I.wbf_records(t4[fam]) for fam in t4}
    val = [D.get(f"S_s{k}_t4", fz["models"][f"S_s{k}_t4"]["ckpt"], "v2_valid") for k in range(3)]
    thr_w = P.thr95(I.wbf_records(val))
    thr_p = [P.thr95(v) for v in val]
    pooled_w = IS.per_image_ap50(wt4["suland_iid"] + wt4["suland_ood"])
    dl = []
    for k in range(3):
        pp = IS.per_image_ap50(t4["suland_iid"][k] + t4["suland_ood"][k])
        ix = np.arange(len(pp))
        dl.append(IS.ap50_from(pooled_w, ix) - IS.ap50_from(pp, ix))
    desc["t4_dmap50_per_seed"] = dl
    desc["t4_dmap50"] = P.across(dl)
    desc["t4_w_points"] = {fam: P.point(wt4[fam], thr_w) for fam in wt4}
    desc["t4_s_points_mean"] = {fam: {"fp_per_image": float(np.mean([P.point(t4[fam][k], thr_p[k])["fp_per_image"] for k in range(3)]))}
                                for fam in wt4}
    F["wtfourdmap"] = f"{100 * desc['t4_dmap50']['mean']:.1f}"
    F["wtfourdmapseeds"] = ", ".join(f"{100 * x:+.1f}".replace("-", "$-$") for x in dl)
    F["wtfouroodfp"] = f3(desc["t4_w_points"]["suland_ood"]["fp_per_image"])
    F["wtfouroodr"] = f3(desc["t4_w_points"]["suland_ood"]["recall"])
    F["stfouroodfpmean"] = f3(desc["t4_s_points_mean"]["suland_ood"]["fp_per_image"])

    # v2 test (development only): S does not forget the drone corpus
    for arm in ("base", "S"):
        rs = [da["models"][f"{arm}_s{k}"]["v2_test"] for k in range(3)]
        F[f"vtwo{arm.lower()}fp"] = f3(np.mean([r["fp_per_image"] for r in rs]))
        F[f"vtwo{arm.lower()}r"] = f3(np.mean([r["recall"] for r in rs]))

    # recall by size, sealed OOD, PC
    desc["size_bins"] = sb["tracks"]
    bn = ("a", "b", "c", "d")
    for fam, s_ in (("suland_iid", "iid"), ("suland_ood", "ood")):
        mm = sb["tracks"]["PC"]["mean"]
        for i, b in enumerate(bn):
            F[f"sbn{s_}{b}"] = str(int(mm["base"]["n"][fam][i]))
            F[f"sbbase{s_}{b}"] = f"{mm['base'][fam][i]:.2f}"
            F[f"sbs{s_}{b}"] = f"{mm['S'][fam][i]:.2f}"
    F["wtfouriidfp"] = f3(desc["t4_w_points"]["suland_iid"]["fp_per_image"])
    F["wtfouriidr"] = f3(desc["t4_w_points"]["suland_iid"]["recall"])
    F["wtfourgrassfp"] = f3(desc["t4_w_points"]["grass"]["fp_per_image"])
    F["wtfourdmapci"] = f"{100 * desc['t4_dmap50']['ci'][0]:.1f}--{100 * desc['t4_dmap50']['ci'][1]:.1f}"
    F["thrS"] = ", ".join(str(fz["models"][f"S_s{k}"]["thr95"]) for k in range(3))
    F["oodfpS"] = ", ".join(f3(ss["models"][f"S_s{k}"]["suland_ood"]["fp_per_image"]) for k in range(3))

    # base pooled sealed mAP50 (descriptive, for the ladder table), mean over seeds 0-2
    bp = []
    for k in range(3):
        rr = [json.loads((V3 / "sealed_preds" / f"base_s{k}" / f"{fam}.json").read_text(encoding="utf-8"))
              for fam in ("suland_iid", "suland_ood")]
        per = IS.per_image_ap50(rr[0] + rr[1])
        bp.append(IS.ap50_from(per, np.arange(len(per))))
    F["wpooledBase"] = f3(float(np.mean(bp)))

    # amendment 5: video-level robustness, NMS-vs-WBF control, SULAND-only control
    cb = J("cluster_boot.json")
    F["cbsci"] = ci(*cb["S"]["cluster_ci"])
    F["cbslovo"] = f"{fs(cb['S']['lovo_min'])} to {fs(cb['S']['lovo_max'])}"
    F["cbwci"] = f"{100 * cb['W']['cluster_ci'][0]:.1f}--{100 * cb['W']['cluster_ci'][1]:.1f}"
    F["cbwlovo"] = f"{100 * cb['W']['lovo_min']:.1f} to {100 * cb['W']['lovo_max']:.1f}"
    ne = J("nms_ensemble.json")
    F["nmsdev"] = fs(ne["rows"]["NMS"]["gain_map50"]["mean"])
    F["wbfdev"] = fs(ne["rows"]["WBF"]["gain_map50"]["mean"])
    F["nmsdevc"] = fs(ne["rows"]["NMS"]["gain_map50_95"]["mean"])
    F["wbfdevc"] = fs(ne["rows"]["WBF"]["gain_map50_95"]["mean"])
    F["nmsoodr"] = f3(ne["rows"]["NMS"]["points"]["suland_ood_dev"]["recall"])
    F["wbfoodr"] = f3(ne["rows"]["WBF"]["points"]["suland_ood_dev"]["recall"])
    if (V3 / "so_dev.json").exists():
        so = J("so_dev.json")
        for k, v in so["macros"].items():
            F[k] = v
    (V3 / "paper_facts.json").write_text(json.dumps({"macros": F, "descriptive": desc}, indent=1, default=str), encoding="utf-8")
    roman = lambda s: "".join({"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
                               "7": "seven", "8": "eight", "9": "nine"}.get(ch, ch) for ch in s)
    L = ["% Generated by src/v3/make_facts.py from paper_results/v3/*.json -- do not edit by hand."]
    for k, v in F.items():
        L.append(f"\\newcommand{{\\F{roman(k)}}}{{{v}}}")
    (C.ROOT / "paper" / "facts.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(json.dumps({k: v for k, v in desc.items() if k != "size_bins"}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
