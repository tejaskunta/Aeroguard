#!/usr/bin/env python3
"""Round-2 evaluation (CPU only): better hard negatives, mine-free ground, SULAND, leave-one-source-out.

A. Full-corpus detectors, seed 0, each with the seed-0 selection-free MobileNet verifier:
   base (selection-free), hn (paper's hard-negative detector), r2 runs hnbg / hnrep / ground / suland.
   Main split (rule A re-selected on validation), top recall on validation, fixed-conf (0.05) test FP
   and Jan FP, B vs base B paired CI, 20 grouped re-partitions, and FP/img on the held-out (B) half of
   the mine-free ground sites at each pipeline's frozen thresholds.
B. Leave-one-source-out (single-stage detector): recall and FP/img on the held-out source at conf 0.05
   and at the conf that gives 0.97 recall on the fold's own validation set:
   AMLID (Jan+May) held out: ds0+ds1 (existing det_xsrc_A) vs ds0+ds1+SULAND (r2 loamlid)
   ds1 held out:            ds0+AMLID (det_xsrc_B)        vs + SULAND (r2 lods1)
   ds0 held out:            ds1+AMLID (r2 lods0n)          vs + SULAND (r2 lods0)
   SULAND held out:         ds0+ds1+AMLID (base, seeds 0-2) on SULAND test_iid / test_ood, with the
                            in-domain r2 suland detector as reference.
Missing models are skipped, so this can be re-run as trainings finish.
    python src/analysis/round2_eval.py
Outputs paper_results/analysis/round2.{json,md}; dumps cached under paper_results/round2/.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "common"), str(ROOT / "src" / "analysis")]
import two_stage_eval as ts  # noqa: E402
import twostage_repartition as rp  # noqa: E402
import indep_pipelines as ip  # noqa: E402
import hardneg_matched as hm  # noqa: E402
from domain_negatives import halves  # noqa: E402

PR = ROOT / "paper_results"
R = ROOT / "runs/detect/runs/detect"
R2 = PR / "round2"
GD = PR / "gpu_datasets"
EG = PR / "empty_ground"
SU = Path(r"C:\Users\Delta\Downloads\ext_data\suland\sub")
CLS0 = PR / "stage2_indep/s0/cls/best.pt"
FLOOR = 0.005
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def weights(name):
    c = sorted(R.glob(f"{name}*/weights/last.pt"), key=lambda p: p.stat().st_mtime)
    return c[-1] if c else None


def dump(det, out: Path, data=None, splits="valid,test", cls=CLS0):
    need = [out / f"raw_preds_{'val' if s == 'valid' else s}.json" for s in splits.split(",")]
    if all(p.exists() for p in need):
        return [jl(p) for p in need]
    cmd = [str(ROOT / ".venv/Scripts/python"), str(ROOT / "src/analysis/dump_raw_stage2.py"), "--yolo", str(det),
           "--cls", str(cls), "--out", str(out), "--conf", str(FLOOR), "--splits", splits]
    if data:
        cmd += ["--data", str(data)]
    subprocess.run(cmd, check=True, env=ENV, cwd=ROOT)
    return [jl(p) for p in need]


def ground_recs(det, tag):
    out = R2 / tag / "ground.json"
    if out.exists():
        return jl(out)
    import torch
    torch.set_num_threads(8)
    rec = {}
    for ds in ("rumex", "cofly"):
        b = halves(ds)[1]
        rec[ds] = ts.build_records(str(det), str(CLS0), str(EG / ds / "images"), str(EG / ds / "labels"),
                                   conf=FLOOR, crop_size=224, device="cpu", names=b)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def fp_img(recs, cfg):
    return float(np.mean([sum(ts.keep(d, cfg["yolo_conf"], cfg.get("cls_thr"), cfg.get("protect_conf", 1.01))
                              for d in r["dets"]) for r in recs]))


def part_a():
    pipes = {"base": (PR / "stage2_indep/s0", R / "landmine_yolov8s_75ep_s0_v2/weights/last.pt"),
             "hn": (PR / "det_hardneg/s0", weights("det_hardneg_s0"))}
    for run in ("hnbg_s0", "hnrep_s0", "ground_s0", "suland_s0"):
        w = weights(f"det_r2_{run}")
        if w and (PR / "gpu_done" / f"det_r2_{run}").exists():
            dump(w, R2 / run)
            pipes[run.rsplit("_s", 1)[0]] = (R2 / run, w)
    rows, pools = {}, {}
    base_pi = None
    for tag, (d, w) in pipes.items():
        val, test = jl(d / "raw_preds_val.json"), jl(d / "raw_preds_test.json")
        pools[tag] = val + test
        r, cb, cc = hm.main_split(val, test)
        pib = hm.per_image(test, cb)
        base_pi = base_pi or pib
        jan = [x for x in test if x["name"].startswith("Jan")]
        g = ground_recs(w, tag)
        rows[tag] = {
            "B": r["B"], "C": r["C"], "dFP": r["dFP"], "dFP_ci95": r["dFP_ci95"], "b_conf": r["b_conf"],
            "c0": r["c0"], "tau": r["tau"], "pi": r["pi"], "guard": r["guard"],
            "val_max_recall": ts.evaluate(val, FLOOR)["recall"],
            "test_conf005": ts.evaluate(test, 0.05), "jan_fp_conf005": ts.evaluate(jan, 0.05)["fp_per_image"],
            "B_minus_baseB": hm.boot_dfp(pib, base_pi),
            "ground_B": {ds: fp_img(g[ds], cb) for ds in g}, "ground_C": {ds: fp_img(g[ds], cc) for ds in g}}
        print(tag, {k: rows[tag][k] for k in ("dFP", "val_max_recall", "B_minus_baseB", "ground_B", "ground_C")}, flush=True)
    summ, runs = hm.repartitions(pools)
    per = {}
    for tag in pools:
        rr = [x for x in runs if x["seed"] == tag]
        bb = {x["split"]: x["B_fp"] for x in runs if x["seed"] == "base"}
        bc = {x["split"]: x["C_fp"] for x in runs if x["seed"] == "base"}
        per[tag] = {"C_fewer_than_B": float(np.mean([x["dFP"] < 0 for x in rr])),
                    "C_sig_worse": float(np.mean([x["ci"][0] > 0 for x in rr])),
                    "B_below_baseB": float(np.mean([x["B_fp"] < bb[x["split"]] for x in rr])),
                    "B_below_baseC": float(np.mean([x["B_fp"] < bc[x["split"]] for x in rr])),
                    "C_below_baseC": float(np.mean([x["C_fp"] < bc[x["split"]] for x in rr])),
                    "mean_B_fp": float(np.mean([x["B_fp"] for x in rr])),
                    "mean_C_fp": float(np.mean([x["C_fp"] for x in rr]))}
    return {"main": rows, "repartition": per}


def held_out_metrics(val, test):
    c97, _ = rp.recall_first_conf(val, FLOOR)
    out = {"conf_val97": c97}
    for name, c in (("conf005", 0.05), ("val97", c97)):
        m = ts.evaluate(test, c)
        out[name] = {k: m[k] for k in ("recall", "precision", "fp_per_image")}
    return out


def test_only_dataset(name, prefixes):
    """All images of the given sources (every split) as test, for held-out evaluation."""
    d = GD / name
    if (d / "test" / "images").exists():
        return d
    import csv
    import shutil
    V2 = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2")
    for sub in ("images", "labels"):
        (d / "test" / sub).mkdir(parents=True)
    for row in csv.DictReader(open(PR / "split_v2/split_manifest.csv")):
        n = row["image"].split("/")[-1]
        if any(n.startswith(p) for p in prefixes):
            sp = row["split"]
            shutil.copy2(V2 / sp / "images" / n, d / "test" / "images" / n)
            lab = V2 / sp / "labels" / (Path(n).stem + ".txt")
            if lab.exists():
                shutil.copy2(lab, d / "test" / "labels" / lab.name)
    return d


def part_b():
    res = {}
    folds = {
        "amlid": (GD / "xsrc_A", [("ds0+ds1", "det_xsrc_A", GD / "xsrc_A"), ("+SULAND", "det_r2_loamlid_s0", GD / "r2_loamlid_s0")]),
        "ds1": (GD / "xsrc_B", [("ds0+AMLID", "det_xsrc_B", GD / "xsrc_B"), ("+SULAND", "det_r2_lods1_s0", GD / "r2_lods1_s0")]),
        "ds0": (test_only_dataset("xsrc_C", ["ds0_"]), [("ds1+AMLID", "det_r2_lods0n_s0", GD / "r2_lods0n_s0"),
                                                         ("+SULAND", "det_r2_lods0_s0", GD / "r2_lods0_s0")]),
    }
    for fold, (test_data, models) in folds.items():
        res[fold] = {}
        for label, name, own in models:
            w = weights(name)
            if w is None or (name.startswith("det_r2") and not (PR / "gpu_done" / name).exists()):
                continue
            (val,) = dump(w, R2 / "loso" / name, data=own, splits="valid")
            (test,) = dump(w, R2 / "loso" / f"{name}_on_{fold}", data=test_data, splits="test")
            res[fold][label] = held_out_metrics(val, test)
            print(fold, label, res[fold][label], flush=True)
    res["suland"] = {}
    for k in (0, 1, 2):
        d = PR / "suland_eval" / f"s{k}"
        if (d / "raw_preds_test_ood.json").exists():
            val = jl(PR / "stage2_indep" / f"s{k}" / "raw_preds_val.json")
            res["suland"][f"base_s{k}"] = {s: held_out_metrics(val, jl(d / f"raw_preds_{s}.json"))
                                         for s in ("test_iid", "test_ood")}
    w = weights("det_r2_suland_s0")
    if w and (PR / "gpu_done" / "det_r2_suland_s0").exists():
        (val,) = dump(w, R2 / "suland_s0", splits="valid")
        ti, to = dump(w, R2 / "suland_s0_on_suland", data=SU, splits="test_iid,test_ood")
        res["suland"]["suland_s0 (in-domain)"] = {"test_iid": held_out_metrics(val, ti), "test_ood": held_out_metrics(val, to)}
    print("suland", json.dumps(res["suland"])[:600], flush=True)
    return res


def write_md(res):
    f = lambda m: f"{m['precision']:.3f} / {m['recall']:.3f} / {m['fp_per_image']:.3f}"
    L = ["# Round 2: improving the drone's YOLO (seed 0 unless stated)", "",
         "## A. Full-corpus detectors (+ seed-0 MobileNet verifier), main split", "",
         "| detector | val max recall | B P/R/FP | C P/R/FP | C-B [CI] | B - base B [CI] | test FP @0.05 (Jan) | grass FP B/C | soil FP B/C |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t, r in res["A"]["main"].items():
        L.append(f"| {t} | {r['val_max_recall']:.3f} | {f(r['B'])} | {f(r['C'])} | {r['dFP']:+.3f} [{r['dFP_ci95'][0]:+.3f}, {r['dFP_ci95'][1]:+.3f}] | "
                 f"{r['B_minus_baseB'][0]:+.3f} [{r['B_minus_baseB'][1][0]:+.3f}, {r['B_minus_baseB'][1][1]:+.3f}] | "
                 f"{r['test_conf005']['fp_per_image']:.3f} ({r['jan_fp_conf005']:.1f}) | "
                 f"{r['ground_B']['rumex']:.2f} / {r['ground_C']['rumex']:.2f} | {r['ground_B']['cofly']:.2f} / {r['ground_C']['cofly']:.2f} |")
    L += ["", "### 20 grouped re-partitions", "",
          "| detector | C < B | C sig. worse | B < base B | B < base C | C < base C | mean FP B / C |", "|---|---|---|---|---|---|---|"]
    for t, r in res["A"]["repartition"].items():
        L.append(f"| {t} | {r['C_fewer_than_B']:.0%} | {r['C_sig_worse']:.0%} | {r['B_below_baseB']:.0%} | {r['B_below_baseC']:.0%} | "
                 f"{r['C_below_baseC']:.0%} | {r['mean_B_fp']:.3f} / {r['mean_C_fp']:.3f} |")
    L += ["", "## B. Leave-one-source-out (single-stage), held-out source", "",
          "| held out | training sources | P / R / FP @0.05 | P / R / FP @ val-0.97 conf |", "|---|---|---|---|"]
    for fold in ("amlid", "ds1", "ds0"):
        for lab, m in res["B"].get(fold, {}).items():
            L.append(f"| {fold} | {lab} | {f(m['conf005'])} | {f(m['val97'])} (conf {m['conf_val97']}) |")
    for lab, m in res["B"].get("suland", {}).items():
        for s in ("test_iid", "test_ood"):
            L.append(f"| SULAND {s} | {lab} | {f(m[s]['conf005'])} | {f(m[s]['val97'])} (conf {m[s]['conf_val97']}) |")
    (PR / "analysis" / "round2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    res = {"A": part_a(), "B": part_b()}
    (PR / "analysis" / "round2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_md(res)


if __name__ == "__main__":
    main()
