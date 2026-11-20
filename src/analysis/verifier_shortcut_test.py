#!/usr/bin/env python3
"""Does the verifier rely on context (e.g. marker pins) rather than the object?

Jan/May images contain marker pins near the mines. For every stage-1 proposal of
the evaluated seed-0 pipeline (c0 = 0.02, validation + test images) the seed-0
verifier is re-run on three versions of its training-geometry crop:
  * full      : the normal crop (box + 20% context);
  * no_context: everything outside the detector box replaced by the crop mean;
  * no_object : the detector box itself replaced by the crop mean (context only).
If the verifier used context cues, true-positive scores would survive object
removal; if it looks at the object, they should collapse. Results are split by
source (Jan, which has pins, vs ds0/ds1) and by TP/FP. CPU only.

Output: paper_results/analysis/verifier_shortcut.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
import two_stage_eval as ts  # noqa: E402

DATA = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2")
REC = ROOT / "paper_results" / "stage2" / "s2_ratio1_s0"
CLS = REC / "best.pt"
OUT = ROOT / "paper_results" / "analysis"
C0, PAD, SIZE = 0.02, 0.2, 224


def crops_for(img, box):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * (1 + 2 * PAD)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = img[b:d, a:c].copy()
    bx1, by1 = int(max(0, x1 - a)), int(max(0, y1 - b))
    bx2, by2 = int(min(c - a, x2 - a)), int(min(d - b, y2 - b))
    mean = crop.reshape(-1, 3).mean(0).astype(crop.dtype)
    no_ctx = np.empty_like(crop); no_ctx[:] = mean
    no_ctx[by1:by2, bx1:bx2] = crop[by1:by2, bx1:bx2]
    no_obj = crop.copy(); no_obj[by1:by2, bx1:bx2] = mean
    return crop, no_ctx, no_obj


def main():
    import cv2
    import torch
    import mnv3_shared
    torch.set_num_threads(4)
    clf = mnv3_shared.build_mnv3_large(pretrained=False)
    clf.load_state_dict(torch.load(CLS, map_location="cpu"))
    clf.eval()

    rows = []
    for split, fn in (("valid", "raw_preds_val.json"), ("test", "raw_preds_test.json")):
        for r in json.loads((REC / fn).read_text(encoding="utf-8")):
            dets = sorted([d for d in r["dets"] if d["conf"] >= C0], key=lambda d: -d["conf"])
            if not dets:
                continue
            # greedy IoU-0.5 matching in confidence order, as in two_stage_eval.match_image
            taken, tp_flag = set(), []
            for d in dets:
                best, bi = -1, 0.5
                for j, g in enumerate(r["gt"]):
                    if j in taken:
                        continue
                    v = ts.iou_xyxy(d["box"], g)
                    if v >= bi:
                        best, bi = j, v
                if best >= 0:
                    taken.add(best)
                tp_flag.append(best >= 0)
            img = cv2.cvtColor(cv2.imread(str(DATA / split / "images" / r["name"])), cv2.COLOR_BGR2RGB)
            batch, meta = [], []
            for d, tp in zip(dets, tp_flag):
                for v, cr in zip(("full", "no_context", "no_object"), crops_for(img, d["box"])):
                    batch.append(cv2.resize(cr, (SIZE, SIZE)))
                    meta.append((v, tp, d["cls_p"]))
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                p = torch.sigmoid(clf(mnv3_shared.preprocess_uint8(x))).view(-1).numpy()
            src = "Jan" if r["name"].startswith("Jan") else "ds0/ds1"
            for k in range(0, len(meta), 3):
                rows.append({"image": r["name"], "split": split, "source": src, "tp": bool(meta[k][1]),
                             "recorded_cls_p": meta[k][2], "full": float(p[k]),
                             "no_context": float(p[k + 1]), "no_object": float(p[k + 2])})
    parity = float(np.max([abs(x["full"] - x["recorded_cls_p"]) for x in rows]))
    summ = {}
    for src in ("Jan", "ds0/ds1"):
        for tp in (True, False):
            sub = [x for x in rows if x["source"] == src and x["tp"] == tp]
            if not sub:
                continue
            key = f"{src} {'TP' if tp else 'FP'}"
            summ[key] = {"n": len(sub), **{v: float(np.median([x[v] for x in sub])) for v in ("full", "no_context", "no_object")},
                         "share_ge_0.5": {v: float(np.mean([x[v] >= 0.5 for x in sub])) for v in ("full", "no_context", "no_object")}}
    out = {"script": "src/analysis/verifier_shortcut_test.py", "verifier": str(CLS.relative_to(ROOT)),
           "c0": C0, "max_abs_diff_full_vs_recorded": parity, "summary": summ, "rows": rows}
    (OUT / "verifier_shortcut.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = ["# Verifier context / shortcut test (seed-0 verifier, proposals at c0=0.02, val+test)", "",
         "| group | n | median p full | median p no-context | median p no-object | share p>=0.5 (full / no-ctx / no-obj) |",
         "|---|---|---|---|---|---|"]
    for k, v in summ.items():
        s = v["share_ge_0.5"]
        L.append(f"| {k} | {v['n']} | {v['full']:.3f} | {v['no_context']:.3f} | {v['no_object']:.3f} | "
                 f"{s['full']:.2f} / {s['no_context']:.2f} / {s['no_object']:.2f} |")
    L += ["", f"Parity of re-computed full-crop scores with the recorded cls_p: max |diff| = {parity:.2e}."]
    (OUT / "verifier_shortcut.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
