#!/usr/bin/env python3
"""RUN_LOG v3 amendment 4: inference-only candidates on S, DEV halves only (no sealed image is read).
    T  Ultralytics augment=True defaults                 (predictions shared with tta_dev.py)
    H  test size 1280 px, same weights
    A  SAHI-style tiling: 2x upscale, 640 tiles, 20% overlap, + one full-image pass, NMS IoU 0.5
    W  Weighted Box Fusion of S_s0/s1/s2 (IoU 0.55, avg conf, skip 0.001), compared against each S_sk
Selection rule and guards exactly as amendment 4.

    python src/v3/infer_dev.py [T H A W]  -> paper_results/v3/infer_dev.{json,md}
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import dump as D  # noqa: E402
import map_eval as M  # noqa: E402
import protocol as P  # noqa: E402
import tta_dev as TT  # noqa: E402

sys.path.insert(0, str(C.ROOT / "src" / "evaluation"))
import phase3_eval as E  # noqa: E402

OUT = C.V3 / "infer_preds"
SETS = ("v2_valid", "grass_dev", "suland_iid_dev", "suland_ood_dev")
SEEDS = (0, 1, 2)
COST = {"H": 1, "T": 3, "W": 3, "A": 7}


def _rec(name, lp, w, h, boxes, confs):
    gt = E.ts._read_gt(str(lp), w, h)
    return {"name": name, "gt": gt, "dets": [{"box": [float(v) for v in b], "conf": float(c)} for b, c in zip(boxes, confs)]}


def _np(res):
    b = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
    c = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.zeros(0)
    return b, c


def predict_H(yolo, ims, labs):
    out = []
    for p, lp in zip(ims, labs):
        r = yolo.predict(str(p), conf=0.001, imgsz=1280, iou=0.7, max_det=300, verbose=False)[0]
        h, w = r.orig_shape
        out.append(_rec(p.name, lp, w, h, *_np(r)))
    return out


def _starts(n, t=640, stride=512):
    if n <= t:
        return [0]
    s = list(range(0, n - t, stride))
    return s + [n - t]


def predict_A(yolo, ims, labs):
    import cv2
    import torch
    from torchvision.ops import nms
    out = []
    for p, lp in zip(ims, labs):
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        up = cv2.resize(im, (2 * w, 2 * h), interpolation=cv2.INTER_LINEAR)
        H2, W2 = up.shape[:2]
        tiles, offs = [], []
        for y in _starts(H2):
            for x in _starts(W2):
                tiles.append(up[y:y + 640, x:x + 640])
                offs.append((x, y))
        B, S = [], []
        for t, (x, y) in zip(tiles, offs):
            r = yolo.predict(t, conf=0.001, imgsz=640, iou=0.7, max_det=300, verbose=False)[0]
            b, c = _np(r)
            if len(b):
                B.append((b + np.array([x, y, x, y])) / 2.0)
                S.append(c)
        r = yolo.predict(im, conf=0.001, imgsz=640, iou=0.7, max_det=300, verbose=False)[0]
        b, c = _np(r)
        if len(b):
            B.append(b)
            S.append(c)
        if B:
            b, c = np.concatenate(B), np.concatenate(S)
            keep = nms(torch.tensor(b, dtype=torch.float32), torch.tensor(c, dtype=torch.float32), 0.5).numpy()[:300]
            b, c = b[keep], c[keep]
        else:
            b, c = np.zeros((0, 4)), np.zeros(0)
        out.append(_rec(p.name, lp, w, h, b, c))
    return out


def _iou1(box, arr):
    if not len(arr):
        return np.zeros(0)
    return M.iou_mat([box], arr)[0]


def wbf_image(dets_per_model, iou_thr=0.55, skip=0.001):
    n = len(dets_per_model)
    allb = [(d["conf"], np.asarray(d["box"], float)) for dets in dets_per_model for d in dets if d["conf"] >= skip]
    allb.sort(key=lambda t: -t[0])
    clusters, fused = [], []
    for c, b in allb:
        if fused:
            ious = _iou1(b, np.asarray([f[1] for f in fused]))
            j = int(np.argmax(ious))
            if ious[j] > iou_thr:
                clusters[j].append((c, b))
                cs = np.array([x[0] for x in clusters[j]])
                bs = np.array([x[1] for x in clusters[j]])
                fused[j] = (cs.mean(), (cs[:, None] * bs).sum(0) / cs.sum())
                continue
        clusters.append([(c, b)])
        fused.append((c, b))
    res = [{"box": [float(v) for v in f[1]], "conf": float(f[0] * min(n, len(cl)) / n)} for f, cl in zip(fused, clusters)]
    res.sort(key=lambda d: -d["conf"])
    return res[:300]


def wbf_records(recs_list):
    out = []
    for rows in zip(*recs_list):
        assert len({r["name"] for r in rows}) == 1
        out.append({"name": rows[0]["name"], "gt": rows[0]["gt"], "dets": wbf_image([r["dets"] for r in rows])})
    return out


def cached(path, fn):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    recs = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(recs), encoding="utf-8")
    return recs


def plain(fz, k, s):
    m = f"S_s{k}"
    return D.get(m, fz["models"][m]["ckpt"], s)


def cand_recs(c, fz, k, s, items):
    """Records of candidate c for seed k on set s; items() -> (ims, labs). W ignores k (one fused model)."""
    from ultralytics import YOLO
    if c == "W":
        return cached(OUT / "W" / f"{s}.json", lambda: wbf_records([plain(fz, j, s) for j in SEEDS]))
    m = f"S_s{k}"
    if c == "T":
        return TT.get_tta(m, fz, s)
    fn = {"H": predict_H, "A": predict_A}[c]
    return cached(OUT / c / m / f"{s}.json", lambda: fn(YOLO(fz["models"][m]["weights"]), *items()))


def pooled_map(recs_iid, recs_ood):
    return M.map_of(recs_iid + recs_ood)


def evaluate(c, fz, getp, getc, sets_eval):
    """getp(k, s) / getc(k, s): plain / candidate records. sets_eval = (grass, iid, ood) set names."""
    g, i, o = sets_eval
    rows = {}
    for k in SEEDS:
        tp, tc = P.thr95(getp(k, "v2_valid")), P.thr95(getc(k, "v2_valid"))
        r = {"thr95": {"plain": tp, "cand": tc}}
        for key, (a, b) in {"pooled": ((i, o), (i, o))}.items():
            mp, mc = pooled_map(getp(k, i), getp(k, o)), pooled_map(getc(k, i), getc(k, o))
            r["pooled_map"] = {"plain": mp, "cand": mc}
        for s in (i, o):
            r[s] = {"map_plain": M.map_of(getp(k, s)), "map_cand": M.map_of(getc(k, s)),
                    "pt_plain": P.point(getp(k, s), tp), "pt_cand": P.point(getc(k, s), tc) if tc is not None else None}
        r[g] = {"pt_plain": P.point(getp(k, g), tp), "pt_cand": P.point(getc(k, g), tc) if tc is not None else None}
        rows[k] = r
    d = lambda f: [f(rows[k]) for k in SEEDS]
    gain50 = d(lambda r: r["pooled_map"]["cand"]["map50"] - r["pooled_map"]["plain"]["map50"])
    gain5095 = d(lambda r: r["pooled_map"]["cand"]["map50_95"] - r["pooled_map"]["plain"]["map50_95"])
    ok_thr = all(rows[k]["thr95"]["cand"] is not None for k in SEEDS)
    guards = {}
    if ok_thr:
        for s in (i, o):
            guards[f"{s}_recall"] = float(np.mean(d(lambda r: r[s]["pt_cand"]["recall"] - r[s]["pt_plain"]["recall"])))
        guards[f"{o}_fp"] = float(np.mean(d(lambda r: r[o]["pt_cand"]["fp_per_image"] - r[o]["pt_plain"]["fp_per_image"])))
        guards[f"{g}_fp"] = float(np.mean(d(lambda r: r[g]["pt_cand"]["fp_per_image"] - r[g]["pt_plain"]["fp_per_image"])))
    passed = ok_thr and guards[f"{i}_recall"] >= -0.02 and guards[f"{o}_recall"] >= -0.02 \
        and guards[f"{o}_fp"] <= 0.02 and guards[f"{g}_fp"] <= 0.02
    return {"rows": rows, "gain_map50": gain50, "gain_map50_95": gain5095,
            "gain_map50_across": P.across(gain50), "gain_map50_95_across": P.across(gain5095),
            "per_set_gain_map50": {s: P.across(d(lambda r: r[s]["map_cand"]["map50"] - r[s]["map_plain"]["map50"]))
                                   for s in (i, o)},
            "guards": guards, "guards_pass": bool(passed),
            "qualifies": bool(passed and all(x > 0 for x in gain50))}


def main():
    cands = sys.argv[1:] or ["H", "T", "W", "A"]
    fz = json.loads((C.V3 / "frozen.json").read_text(encoding="utf-8"))
    res = {"note": "RUN_LOG v3 amendment 4; dev halves only", "cands": {}}
    for c in cands:
        getp = lambda k, s: plain(fz, k, s)
        getc = lambda k, s, c=c: cand_recs(c, fz, k, s, lambda: D.set_items(s))
        for k in SEEDS:
            for s in SETS:
                getc(k, s)
            print(c, "seed", k, "done", flush=True)
        res["cands"][c] = evaluate(c, fz, getp, getc, ("grass_dev", "suland_iid_dev", "suland_ood_dev"))
    q = {c: r for c, r in res["cands"].items() if r["qualifies"]}
    if q:
        best = max(q, key=lambda c: (np.mean(q[c]["gain_map50"]), -COST[c]))
        top = np.mean(q[best]["gain_map50"])
        tied = [c for c in q if top - np.mean(q[c]["gain_map50"]) <= 0.005]
        best = min(tied, key=lambda c: COST[c])
    else:
        best = None
    res["selected"] = best
    res["stop"] = best is None
    (C.V3 / "infer_dev.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    fd = lambda x: f"{x['mean']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
    names = {"H": "test size 1280", "T": "TTA (flip + scales)", "A": "tiling (2x, SAHI-style)", "W": "WBF of 3 seeds"}
    L = ["# Inference-only candidates on S (dev halves; RUN_LOG v3 amendment 4)", "",
         "| cand | pooled SULAND mAP50 gain per seed | mean [t-CI] | mAP50-95 gain [t-CI] | IID mAP50 gain | OOD mAP50 gain | guards (IID R, OOD R, OOD FP, grass FP) | qualifies |",
         "|---|---|---|---|---|---|---|---|"]
    for c, r in res["cands"].items():
        gs = r["guards"]
        gtxt = ", ".join(f"{v:+.3f}" for v in gs.values()) if gs else "thr95 not reached"
        L.append(f"| {c}: {names[c]} | {', '.join(f'{x:+.3f}' for x in r['gain_map50'])} | {fd(r['gain_map50_across'])} | "
                 f"{fd(r['gain_map50_95_across'])} | {fd(r['per_set_gain_map50']['suland_iid_dev'])} | "
                 f"{fd(r['per_set_gain_map50']['suland_ood_dev'])} | {gtxt} | {r['qualifies']} |")
    L += ["", "Pooled dev SULAND mAP50 per seed (plain -> candidate):", ""]
    for c, r in res["cands"].items():
        L.append(f"- {c}: " + "; ".join(f"s{k} {r['rows'][k]['pooled_map']['plain']['map50']:.3f} -> "
                                        f"{r['rows'][k]['pooled_map']['cand']['map50']:.3f}" for k in SEEDS))
    L += ["", f"**Selected: {best}**" if best else "**No candidate qualifies: STOP (no further sealed look).**"]
    (C.V3 / "infer_dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    import torch
    torch.set_num_threads(8)
    main()
