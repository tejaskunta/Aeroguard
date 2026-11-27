#!/usr/bin/env python3
"""RUN_LOG v3 amendment 5 (b): does the fusion rule matter? NMS ensemble of the three S seeds vs weighted box fusion
(W), DEV halves only, same cached raw predictions. NMS: concatenate the seeds' boxes, class-agnostic NMS at IoU 0.55
(W's clustering IoU), keep the top 300. Reported: pooled dev SULAND mAP50 and mAP50-95 per seed pair (ensemble - S_sk),
and recall / FP at each ensemble's own thr95.

    python src/v3/nms_ensemble.py   -> paper_results/v3/nms_ensemble.{json,md}
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import infer_dev as I  # noqa: E402
import map_eval as M  # noqa: E402
import protocol as P  # noqa: E402

SETS = ("v2_valid", "grass_dev", "suland_iid_dev", "suland_ood_dev")


def nms_records(recs_list, iou=0.55):
    import torch
    from torchvision.ops import nms
    out = []
    for rows in zip(*recs_list):
        assert len({r["name"] for r in rows}) == 1
        dets = [d for r in rows for d in r["dets"]]
        if dets:
            b = torch.tensor([d["box"] for d in dets], dtype=torch.float32)
            c = torch.tensor([d["conf"] for d in dets], dtype=torch.float32)
            keep = nms(b, c, iou).numpy()[:300]
            dets = [dets[i] for i in keep]
        out.append({"name": rows[0]["name"], "gt": rows[0]["gt"], "dets": dets})
    return out


def main():
    fz = json.loads((C.V3 / "frozen.json").read_text(encoding="utf-8"))
    plain = {k: {s: I.plain(fz, k, s) for s in SETS} for k in I.SEEDS}
    ens = {"NMS": {s: nms_records([plain[k][s] for k in I.SEEDS]) for s in SETS},
           "WBF": {s: I.cand_recs("W", fz, 0, s, None) for s in SETS}}
    res = {"note": "amendment 5(b), dev halves only", "rows": {}}
    pooled = lambda d: d["suland_iid_dev"] + d["suland_ood_dev"]
    for name, d in ens.items():
        m = M.map_of(pooled(d))
        t = P.thr95(d["v2_valid"])
        gains = [m["map50"] - M.map_of(pooled(plain[k]))["map50"] for k in I.SEEDS]
        gains95 = [m["map50_95"] - M.map_of(pooled(plain[k]))["map50_95"] for k in I.SEEDS]
        res["rows"][name] = {"pooled_map50": m["map50"], "pooled_map50_95": m["map50_95"], "thr95": t,
                             "gain_map50_per_seed": gains, "gain_map50": P.across(gains),
                             "gain_map50_95": P.across(gains95),
                             "points": {s: P.point(d[s], t) for s in SETS[1:]} if t is not None else None}
    s_mean = float(np.mean([M.map_of(pooled(plain[k]))["map50"] for k in I.SEEDS]))
    res["S_mean_pooled_map50"] = s_mean
    (C.V3 / "nms_ensemble.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    L = ["# NMS ensemble vs weighted box fusion of the three S seeds (dev halves; amendment 5b)", "",
         f"S alone, pooled dev SULAND mAP50 (mean of seeds): {s_mean:.3f}", "",
         "| fusion | pooled mAP50 | gain per seed | mean gain [t-CI] | mAP50-95 gain | thr95 | OOD FP / R | grass FP |",
         "|---|---|---|---|---|---|---|---|"]
    for n, r in res["rows"].items():
        g = r["gain_map50"]
        pt = r["points"]
        L.append(f"| {n} | {r['pooled_map50']:.3f} | {', '.join(f'{x:+.3f}' for x in r['gain_map50_per_seed'])} | "
                 f"{g['mean']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}] | {r['gain_map50_95']['mean']:+.3f} | {r['thr95']} | "
                 f"{pt['suland_ood_dev']['fp_per_image']:.3f} / {pt['suland_ood_dev']['recall']:.3f} | {pt['grass_dev']['fp_per_image']:.3f} |")
    (C.V3 / "nms_ensemble.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
