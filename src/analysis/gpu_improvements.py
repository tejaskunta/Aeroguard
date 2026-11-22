#!/usr/bin/env python3
"""Evaluate the two GPU improvements (scripts/run_queue3.sh), using whatever has finished.

I4 detector-side hard negatives: detector re-trained on a train list that repeats the images
   where the epoch-20 detector made false positives and adds mined false-positive crops as
   background (scripts/build_gpu_datasets.py hardneg). Paired with the same seed's
   selection-free verifier. Compared with the selection-free pipeline of that seed
   (paper_results/stage2_indep/s{k}), both under the rule-A procedure re-selected on val
   (twostage_repartition.run_one, floor 0.005): single-stage B and two-stage C.
I5 strict cross-source split: detector + verifier trained only on the training sources,
   thresholds selected on their validation images, scored once on the held-out source(s).
   Fold A: train ds0+ds1, test every Jan and May image. Fold B: train ds0+Jan+May, test ds1.

Outputs: paper_results/analysis/gpu_improvements.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))
import twostage_repartition as rp  # noqa: E402
import indep_pipelines as ip  # noqa: E402

PR = ROOT / "paper_results"
OUT = PR / "analysis"


def jl(p):
    return json.loads(p.read_text(encoding="utf-8"))


def run(val, test):
    r = rp.run_one(val, test, ip.FLOOR)
    r.pop("_cfg_b"); r.pop("_cfg_c")
    return r


def slim(r):
    return {k: r[k] for k in ("c0", "pi", "tau", "guard", "b_conf", "B", "C", "dFP", "dFP_rel", "dR", "dFP_ci95")}


def main():
    res = {"script": "src/analysis/gpu_improvements.py", "hardneg": [], "cross_source": []}
    for k in range(5):
        d = PR / "det_hardneg" / f"s{k}"
        if not (d / "raw_preds_test.json").exists():
            continue
        new = run(jl(d / "raw_preds_val.json"), jl(d / "raw_preds_test.json"))
        base = run(*ip.recs(k))
        res["hardneg"].append({"seed": k, "base": slim(base), "hardneg": slim(new)})
        print("hardneg", k, "B fp", round(base["B"]["fp_per_image"], 3), "->", round(new["B"]["fp_per_image"], 3),
              "| C fp", round(base["C"]["fp_per_image"], 3), "->", round(new["C"]["fp_per_image"], 3),
              "| C rec", round(base["C"]["recall"], 3), "->", round(new["C"]["recall"], 3), flush=True)
    for fold in ("A", "B"):
        d = PR / "xsrc" / fold
        if not (d / "raw_preds_test.json").exists():
            continue
        val, test = jl(d / "raw_preds_val.json"), jl(d / "raw_preds_test.json")
        r = run(val, test)
        by_src = {}
        for src in sorted({x["name"].split("_")[0] for x in test}):
            sub = [x for x in test if x["name"].split("_")[0] == src]
            import two_stage_eval as ts
            cb = {"yolo_conf": r["b_conf"]}
            cc = {"yolo_conf": r["c0"]} if r["guard"] else {
                "yolo_conf": r["c0"], "cls_thr": r["tau"],
                "protect_conf": 1.01 if r["pi"] in (None, "none") else float(r["pi"])}
            mb = ts.evaluate(sub, cb["yolo_conf"])
            mc = ts.evaluate(sub, cc["yolo_conf"], cc.get("cls_thr"), cc.get("protect_conf", 1.01))
            by_src[src] = {"n_images": len(sub), "B": {x: mb[x] for x in ("recall", "precision", "fp_per_image")},
                           "C": {x: mc[x] for x in ("recall", "precision", "fp_per_image")}}
        res["cross_source"].append({"fold": fold, "n_val": len(val), "n_test": len(test), **slim(r), "by_source": by_src})
        print("xsrc", fold, json.dumps({"B": r["B"], "C": r["C"], "dFP": r["dFP"], "ci": r["dFP_ci95"]}), flush=True)
    (OUT / "gpu_improvements.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    f = lambda m: f"{m['precision']:.3f} / {m['recall']:.3f} / {m['fp_per_image']:.3f}"
    L = ["# GPU improvements", "", "## Detector-side hard negatives (vs selection-free pipeline, same seed)", "",
         "| seed | B P/R/FP base | B P/R/FP hardneg | C P/R/FP base | C P/R/FP hardneg | C-B base | C-B hardneg |",
         "|---|---|---|---|---|---|---|"]
    for r in res["hardneg"]:
        b, h = r["base"], r["hardneg"]
        L.append(f"| {r['seed']} | {f(b['B'])} | {f(h['B'])} | {f(b['C'])} | {f(h['C'])} | {b['dFP']:+.3f} | {h['dFP']:+.3f} |")
    L += ["", "## Strict cross-source split", "",
          "| fold | test images | B P/R/FP | C P/R/FP | C-B FP/img [95% CI] | dR |", "|---|---|---|---|---|---|"]
    for r in res["cross_source"]:
        L.append(f"| {r['fold']} | {r['n_test']} | {f(r['B'])} | {f(r['C'])} | {r['dFP']:+.3f} "
                 f"[{r['dFP_ci95'][0]:+.3f}, {r['dFP_ci95'][1]:+.3f}] | {r['dR']:+.3f} |")
        for s, v in r["by_source"].items():
            L.append(f"|  {s} | {v['n_images']} | {f(v['B'])} | {f(v['C'])} | | |")
    (OUT / "gpu_improvements.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
