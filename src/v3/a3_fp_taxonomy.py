#!/usr/bin/env python3
"""A3 false-alarm taxonomy (FINAL_PLAN_2DAY §4): seed 0, sealed halves only, frozen thresholds.
Every unmatched detection at the operating point is first sorted by rule:
  duplicate     IoU >= 0.5 with a ground-truth box already taken by a higher-confidence detection
  localisation  0.1 <= best IoU with any ground-truth box < 0.5 (fired on the mine, box off)
  background    best IoU < 0.1 (fired on something that is not a mine)
Background false alarms are cropped (box + 50% context) into numbered montages for visual labelling
(stone, vegetation, litter/man-made, shadow/edge, other); the labels go in a3_labels.csv by crop id.
Models: BASE s0, S s0 and SP s0 (ladder), plus each winning R/N/C arm's s0 (sealed_scores.json), on grass, SULAND-IID and SULAND-OOD.

    python src/v3/a3_fp_taxonomy.py [--dry-dev]  -> paper_results/v3/a3_fp.{json,md}, a3_img/
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import compare as K  # noqa: E402
import score_sealed as S  # noqa: E402
import two_stage_eval as ts  # noqa: E402
from data_audit import montage  # noqa: E402


def classify(gt, dets, t):
    kept = sorted([d for d in dets if d["conf"] >= t], key=lambda d: -d["conf"])
    taken, out = set(), []
    for d in kept:
        ious = [ts.iou_xyxy(d["box"], g) for g in gt]
        free = [(v, j) for j, v in enumerate(ious) if j not in taken and v >= 0.5]
        if free:
            taken.add(max(free)[1])
            continue
        best = max(ious, default=0.0)
        kind = "duplicate" if best >= 0.5 else "localisation" if best >= 0.1 else "background"
        out.append({"box": d["box"], "conf": d["conf"], "kind": kind, "best_iou": best})
    return out


def crop(path, box, ctx=0.5, size=128):
    with Image.open(path) as im:
        im = im.convert("RGB")
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        c = im.crop((max(0, x1 - ctx * w), max(0, y1 - ctx * h), min(im.width, x2 + ctx * w), min(im.height, y2 + ctx * h)))
        c.thumbnail((size, size))
        return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-dev", action="store_true")
    a = ap.parse_args()
    half, tag = ("dev", "drydev_") if a.dry_dev else ("sealed", "")
    fzp = C.V3 / "frozen.json"
    fz = json.loads(fzp.read_text()) if fzp.exists() else S.frozen_dev_stand_in()
    models = ["base_s0"] + [m for m in ("S_s0", "SP_s0") if m in fz["models"]]   # ladder rows 1-2, always (amendment 2)
    ss = C.V3 / f"{tag}sealed_scores.json"
    if ss.exists():
        models += [f"{arm}_s0" for arm, c in json.loads(ss.read_text())["compare"].items()
                   if arm in ("R", "N", "C") and c["verdict"]["win"] and f"{arm}_s0" not in models]
    paths = {fam: {p.name: p for p in S.half_items(fam, half)[0]} for fam in K.FAMILIES}
    out_dir = C.V3 / f"{tag}a3_img"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"half": half, "models": {}}
    for m in models:
        t = fz["models"][m]["thr95"]
        res["models"][m] = {}
        for fam in K.FAMILIES:
            if a.dry_dev:
                import dump as D
                recs = D.get(m, fz["models"][m]["ckpt"], f"{fam}_dev")
            else:
                recs = json.loads((C.V3 / "sealed_preds" / m / f"{fam}.json").read_text())
            fps = [{**f, "image": r["name"]} for r in recs for f in classify(r["gt"], r["dets"], t)]
            counts = {k: sum(f["kind"] == k for f in fps) for k in ("background", "localisation", "duplicate")}
            bg = [f for f in fps if f["kind"] == "background"]
            for i, f in enumerate(bg):
                f["crop_id"] = f"{m}_{fam}_{i:03d}"
            for start in range(0, len(bg), 48):
                tiles = []
                for f in bg[start:start + 48]:
                    p = out_dir / f"{f['crop_id']}.jpg"
                    crop(paths[fam][f["image"]], f["box"]).save(p, quality=90)
                    tiles.append((p, None))
                montage(tiles, out_dir / f"montage_{m}_{fam}_{start // 48}.jpg", cols=8, cell=128)  # row-major = crop order
            res["models"][m][fam] = {"n_img": len(recs), "counts": counts, "fps": fps}
            print(m, fam, len(recs), counts, flush=True)
    (C.V3 / f"{tag}a3_fp.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = [f"# A3 false-alarm taxonomy ({half} halves, seed 0, frozen thresholds)", "",
         "| model | set | images | background | localisation | duplicate |", "|---|---|---|---|---|---|"]
    for m, by in res["models"].items():
        for fam, r in by.items():
            c = r["counts"]
            L.append(f"| {m} | {fam} | {r['n_img']} | {c['background']} | {c['localisation']} | {c['duplicate']} |")
    (C.V3 / f"{tag}a3_fp.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
