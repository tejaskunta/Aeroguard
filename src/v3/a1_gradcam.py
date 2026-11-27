#!/usr/bin/env python3
"""A1 Grad-CAM (HiResCAM, src/v3/gradcam.py), run whatever the outcome (FINAL_PLAN_2DAY §4 as amended).
Image selection is fixed here, before the sealed pass; the number reported is the in-box energy share
(CAM mass inside the boxes) next to the share expected from box area alone.

Seed 0, frozen thresholds, sealed halves (or --dry-dev: dev halves, code test only):
  false alarms   images of grass, SULAND-IID and SULAND-OOD with a background false alarm at the operating
                 point (best IoU with any mine < 0.1, as in A3); boxes = those false alarms
  missed mines   SULAND-OOD images with a ground-truth mine not matched at the operating point; boxes = the
                 missed mines (what the model looks at where it should have fired)
  detected mines SULAND-OOD images whose mines are all matched; boxes = the mines (the reference)
Target, for every category: sum of class scores over anchors centred inside the boxes ("box" mode), so the
map explains the score at those boxes (an "image" target missed borderline detections, because this
padding differs slightly from Ultralytics' letterbox; found on dev 2026-11-25, before the freeze).
Up to 30 images per category, random.Random(0) order; false alarms drawn from the pooled sets because a
good detector makes few on grass alone.
Models: BASE s0, S s0 and SP s0 always (ladder, RUN_LOG amendment 2). If an arm R, N or C won its primary test (sealed_scores.json), the winner's seed 0 on the
SAME images (selection taken from BASE), so the two heatmaps are compared image by image.
Outputs paper_results/v3/a1_gradcam.{json,md} and paper_results/v3/a1_img/*.jpg (montage per category).

    python src/v3/a1_gradcam.py [--dry-dev]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import gradcam as G  # noqa: E402
import score_sealed as S  # noqa: E402
import two_stage_eval as ts  # noqa: E402

N_MAX = 30


def unmatched(gt, dets, t):
    """Indices of GT boxes not matched (greedy by confidence, IoU >= 0.5) and the unmatched detections."""
    kept = sorted([d for d in dets if d["conf"] >= t], key=lambda d: -d["conf"])
    taken, fps = set(), []
    for d in kept:
        best, bi = -1, 0.5
        for j, g in enumerate(gt):
            if j not in taken:
                v = ts.iou_xyxy(d["box"], g)
                if v >= bi:
                    best, bi = j, v
        if best >= 0:
            taken.add(best)
        else:
            fps.append(d["box"])
    return [j for j in range(len(gt)) if j not in taken], fps


def select(recs, t):
    rng = random.Random(0)
    cats = {"false_alarms": [], "missed_mines": [], "detected_mines": []}
    from a3_fp_taxonomy import classify
    for fam in ("grass", "suland_iid", "suland_ood"):
        for r in recs[fam]:
            bg = [f["box"] for f in classify(r["gt"], r["dets"], t) if f["kind"] == "background"]
            if bg:
                cats["false_alarms"].append((fam, r["name"], bg))
    for r in recs["suland_ood"]:
        if not r["gt"]:
            continue
        miss, _ = unmatched(r["gt"], r["dets"], t)
        if miss:
            cats["missed_mines"].append(("suland_ood", r["name"], [r["gt"][j] for j in miss]))
        else:
            cats["detected_mines"].append(("suland_ood", r["name"], r["gt"]))
    for k in cats:
        rng.shuffle(cats[k])
        cats[k] = cats[k][:N_MAX]
    return cats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-dev", action="store_true")
    a = ap.parse_args()
    half, tag = ("dev", "drydev_") if a.dry_dev else ("sealed", "")
    fzp = C.V3 / "frozen.json"
    fz = json.loads(fzp.read_text()) if fzp.exists() else S.frozen_dev_stand_in()
    FAMS = ("grass", "suland_iid", "suland_ood")
    paths = {fam: {p.name: p for p in S.half_items(fam, half)[0]} for fam in FAMS}

    def load(m):
        if a.dry_dev:
            import dump as D
            return {fam: D.get(m, fz["models"][m]["ckpt"], f"{fam}_dev") for fam in FAMS}
        return {fam: json.loads((C.V3 / "sealed_preds" / m / f"{fam}.json").read_text()) for fam in FAMS}

    models = ["base_s0"] + [m for m in ("S_s0", "SP_s0") if m in fz["models"]]   # ladder rows 1-2, always (amendment 2)
    ss = C.V3 / f"{tag}sealed_scores.json"
    if ss.exists():
        res = json.loads(ss.read_text())
        models += [f"{arm}_s0" for arm, c in res["compare"].items()
                   if arm in ("R", "N", "C") and c["verdict"]["win"] and f"{arm}_s0" not in models]
    if any(m.startswith("C_") for m in models):          # C is compared within the T4 track
        models.insert(1, "base_s0_t4")
    sel = select(load("base_s0"), fz["models"]["base_s0"]["thr95"])
    out = {"half": half, "models": models, "n": {k: len(v) for k, v in sel.items()}, "results": {}}
    img_dir = C.V3 / f"{tag}a1_img"
    img_dir.mkdir(parents=True, exist_ok=True)
    for m in models:
        yc = G.YoloCAM(fz["models"][m]["weights"])
        t = fz["models"][m]["thr95"]
        out["results"][m] = {}
        for cat, items in sel.items():
            rows = []
            for k, (fam, name, boxes) in enumerate(items):
                p = paths[fam][name]
                cam, s, _ = yc.cam(p, "box", t, boxes)
                share = G.inbox_share(cam, boxes, s)
                area = G.inbox_share(np.ones_like(cam), boxes, s) if cam is not None else None   # image area only
                rows.append({"set": fam, "name": name, "inbox_share": share, "area_share": area})
                if k < 6:
                    G.overlay(p, cam, s, boxes, color=(255, 0, 0) if cat == "false_alarms" else (255, 255, 0),
                              out=img_dir / f"{m}_{cat}_{k}.jpg")
            v = [r for r in rows if r["inbox_share"] is not None]
            out["results"][m][cat] = {
                "n": len(rows), "n_with_cam": len(v), "rows": rows,
                "mean_inbox_share": float(np.mean([r["inbox_share"] for r in v])) if v else None,
                "mean_area_share": float(np.mean([r["area_share"] for r in v])) if v else None,
                "mean_ratio": float(np.mean([r["inbox_share"] / r["area_share"] for r in v if r["area_share"] > 0])) if v else None}
            print(m, cat, {k: out["results"][m][cat][k] for k in ("n", "n_with_cam", "mean_inbox_share", "mean_area_share")}, flush=True)
    (C.V3 / f"{tag}a1_gradcam.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = [f"# A1 HiResCAM ({half} halves{', CODE TEST' if a.dry_dev else ''})", "",
         "In-box energy share = heatmap mass inside the boxes; area share = what a uniform map would give.", "",
         "| model | category | images (with a map) | in-box share | area share | ratio |", "|---|---|---|---|---|---|"]
    for m, by in out["results"].items():
        for cat, r in by.items():
            fm = lambda x: "-" if x is None else f"{x:.3f}"
            ratio = "-" if r["mean_ratio"] is None else f"{r['mean_ratio']:.1f}x"
            L.append(f"| {m} | {cat} | {r['n']} ({r['n_with_cam']}) | {fm(r['mean_inbox_share'])} | {fm(r['mean_area_share'])} | "
                     f"{ratio} |")
    (C.V3 / f"{tag}a1_gradcam.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
