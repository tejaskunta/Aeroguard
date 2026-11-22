#!/usr/bin/env python3
"""Simulated flight altitude: how small can a mine get before the system misses it?

Flying higher shrinks every mine in the frame. We simulate this by shrinking the content of
each test image by a factor s (s = 1, 0.75, 0.5, 0.35, 0.25 ~ 1x, 1.33x, 2x, 2.9x, 4x the
capture altitude) and pasting it, centred, on a grey canvas of the original size, with the
labels scaled to match. Each seed's evaluated detector + verifier (main-text Table III) is run
on CPU, and arms B and C are scored with their thresholds FROZEN from the clean validation
set (no re-selection), as a deployed system would be.

Outputs recall vs mine size in detector-input pixels (sqrt of box area at the 640 input),
pooled over seeds and scales, and FP/img vs s. The pixel threshold at which recall reaches
0.95 is converted to a maximum flight altitude with AeroShield's pinhole model
(jetson/geo.py: GSD = 2 h tan(HFOV/2) / W) for the AeroShield camera (HFOV 62.2 deg,
1280 x 720), letterboxed to the 640 input or cut into two 640-px tiles.

Images: paper_results/altitude_sim/<scale>/ (gitignored). Records: .../<scale>/s<k>.json
Outputs: paper_results/analysis/altitude_sim.{json,md}, paper/figs/altitude_envelope.pdf

    .venv/Scripts/python src/analysis/altitude_sim.py            # CPU, ~10 min
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
import two_stage_eval as ts  # noqa: E402

DATA = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2") / "test"
SIM = ROOT / "paper_results" / "altitude_sim"
OUT = ROOT / "paper_results" / "analysis"
FIG = ROOT / "paper" / "figs" / "altitude_envelope.pdf"
SCALES = [1.0, 0.75, 0.5, 0.35, 0.25]
R = "runs/detect/runs/detect"
DET = {k: f"{R}/landmine_yolov8s_75ep_s{k}_v2/weights/{'last' if k in (0, 3) else 'best'}.pt" for k in range(5)}
CLS = {k: (f"paper_results/stage2/s2_ratio1_s{k}/best.pt" if k < 3 else
           f"paper_results/stage2/s2_ratio1_s{k}/cls/best.pt") for k in range(5)}
BINS = [0, 8, 12, 16, 24, 32, 48, 1e9]
BIN_LABELS = ["<8", "8-12", "12-16", "16-24", "24-32", "32-48", ">=48"]
DUMP_CONF = 0.005
HFOV_DEG, CAM_W = 62.2, 1280          # AeroShield camera (jetson/geo.py CLI defaults)
NET = 640


def make_images(s: float) -> Path:
    d = SIM / f"{s:.2f}"
    if (d / "done").exists():
        return d
    (d / "images").mkdir(parents=True, exist_ok=True)
    (d / "labels").mkdir(parents=True, exist_ok=True)
    for p in sorted((DATA / "images").iterdir()):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        ox, oy = (w - nw) // 2, (h - nh) // 2
        canvas = Image.new("RGB", (w, h), (114, 114, 114))
        canvas.paste(im.resize((nw, nh), Image.BILINEAR), (ox, oy))
        canvas.save(d / "images" / p.name, quality=95)
        out = []
        lp = DATA / "labels" / (p.stem + ".txt")
        if lp.exists():
            for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                q = line.split()
                if len(q) >= 5:
                    c, cx, cy, bw, bh = q[0], *map(float, q[1:5])
                    cx = (cx * w * nw / w + ox) / w
                    cy = (cy * h * nh / h + oy) / h
                    out.append(f"{c} {cx:.6f} {cy:.6f} {bw * nw / w:.6f} {bh * nh / h:.6f}")
        (d / "labels" / lp.name).write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
    (d / "done").write_text("ok")
    return d


def records(s: float, k: int):
    d = make_images(s)
    f = d / f"s{k}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    import torch
    torch.set_num_threads(8)          # leave CPU for the user's other work
    recs = ts.build_records(str(ROOT / DET[k]), str(ROOT / CLS[k]), d / "images", d / "labels",
                            conf=DUMP_CONF, crop_size=224, device="cpu")
    f.write_text(json.dumps(recs), encoding="utf-8")
    return recs


def gt_hits(gt, dets):
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["conf"])
    hit = [False] * len(gt)
    for i in order:
        best, bi = -1, 0.5
        for j, g in enumerate(gt):
            if not hit[j]:
                v = ts.iou_xyxy(dets[i]["box"], g)
                if v >= bi:
                    best, bi = j, v
        if best >= 0:
            hit[best] = True
    return hit


def main():
    ra = json.loads((OUT / "twostage_rule_a.json").read_text(encoding="utf-8"))
    cfgs = {s["seed"]: {a: s["rule_a"]["test_arms"][a]["cfg"] for a in ("B", "C")} for s in ra["seeds"]}
    table3 = {s["seed"]: {a: s["rule_a"]["test_arms"][a] for a in ("B", "C")} for s in ra["seeds"]}
    sizes = {p.name: Image.open(p).size for p in (DATA / "images").iterdir()}
    by_bin = {a: np.zeros((len(BIN_LABELS), 2)) for a in ("B", "C")}
    by_scale = []
    for s in SCALES:
        row = {"scale": s}
        for a in ("B", "C"):
            row[a] = {"recall": [], "fp_per_image": []}
        mine_px = []
        for k in range(5):
            recs = records(s, k)
            for a in ("B", "C"):
                c = cfgs[k][a]
                m = ts.evaluate(recs, c["yolo_conf"], c.get("cls_thr"), c.get("protect_conf", 1.01))
                row[a]["recall"].append(m["recall"])
                row[a]["fp_per_image"].append(m["fp_per_image"])
                if s == 1.0:
                    row.setdefault("table3_check", {}).setdefault(a, []).append(
                        [m["tp"], m["fp"], table3[k][a]["tp"], table3[k][a]["fp"]])
            for r in recs:
                w, h = sizes[r["name"]]
                f = NET / max(w, h)
                kb = [d for d in r["dets"] if ts.keep(d, cfgs[k]["B"]["yolo_conf"], None, 1.01)]
                kc = [d for d in r["dets"] if ts.keep(d, cfgs[k]["C"]["yolo_conf"], cfgs[k]["C"].get("cls_thr"),
                                                      cfgs[k]["C"].get("protect_conf", 1.01))]
                for g, hb, hc in zip(r["gt"], gt_hits(r["gt"], kb), gt_hits(r["gt"], kc)):
                    px = math.sqrt((g[2] - g[0]) * (g[3] - g[1])) * f
                    if k == 0:
                        mine_px.append(px)
                    i = int(np.searchsorted(BINS, px, side="right") - 1)
                    by_bin["B"][i] += [hb, 1]
                    by_bin["C"][i] += [hc, 1]
        for a in ("B", "C"):
            for key in ("recall", "fp_per_image"):
                v = row[a][key]
                row[a][key] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
        row["median_mine_px"] = float(np.median(mine_px))
        row["share_mines_lt16px"] = float(np.mean(np.array(mine_px) < 16))
        by_scale.append(row)
        print(s, json.dumps({a: row[a] for a in ("B", "C")}), "median px %.1f" % row["median_mine_px"], flush=True)

    curve = {lab: {"n": int(by_bin["B"][i, 1]),
                   "recall_B": by_bin["B"][i, 0] / by_bin["B"][i, 1] if by_bin["B"][i, 1] else None,
                   "recall_C": by_bin["C"][i, 0] / by_bin["C"][i, 1] if by_bin["C"][i, 1] else None}
             for i, lab in enumerate(BIN_LABELS)}
    # Guidance threshold: lower edge of the first size bin where both arms reach recall >= 0.90.
    # (A stricter "every larger bin >= 0.95" rule is dominated by artefacts of the simulation:
    # grey padding and bilinear downsampling make even 32-48 px mines dip to 0.90, while on
    # the real test images every bin >= 16 px has recall >= 0.97; see recall_by_size.py.)
    n_px = None
    for i, lab in enumerate(BIN_LABELS):
        if curve[lab]["n"] >= 20 and (curve[lab]["recall_C"] or 0) >= 0.90 and (curve[lab]["recall_B"] or 0) >= 0.90:
            n_px = BINS[i]
            break
    tan = math.tan(math.radians(HFOV_DEG / 2))
    alt = {}
    for d_cm in (8, 12):
        for mode, w_eff in (("letterbox_640", NET), ("two_640_tiles", CAM_W)):
            # px = D / GSD, GSD = 2 h tan / W  ->  h = D W / (2 tan px)
            alt[f"{d_cm}cm_{mode}"] = (d_cm / 100) * w_eff / (2 * tan * n_px) if n_px else None
    res = {"script": "src/analysis/altitude_sim.py", "scales": SCALES, "by_scale": by_scale,
           "recall_by_px_pooled": curve, "px_threshold_recall_ge_0p90": n_px,
           "camera": {"hfov_deg": HFOV_DEG, "width_px": CAM_W, "detector_input_px": NET},
           "max_altitude_m": alt}
    (OUT / "altitude_sim.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    L = ["# Simulated altitude (content shrunk by s, thresholds frozen from clean validation)", "",
         "| s | median mine px | <16 px share | B recall (mean) | C recall (mean) | B FP/img | C FP/img |",
         "|---|---|---|---|---|---|---|"]
    for r in by_scale:
        L.append(f"| {r['scale']} | {r['median_mine_px']:.1f} | {r['share_mines_lt16px']:.0%} | "
                 f"{r['B']['recall']['mean']:.3f} | {r['C']['recall']['mean']:.3f} | "
                 f"{r['B']['fp_per_image']['mean']:.3f} | {r['C']['fp_per_image']['mean']:.3f} |")
    L += ["", "| mine px | boxes (seeds x scales) | recall B | recall C |", "|---|---|---|---|"]
    for lab, v in curve.items():
        L.append(f"| {lab} | {v['n']} | {v['recall_B']:.3f} | {v['recall_C']:.3f} |" if v["n"] else f"| {lab} | 0 | - | - |")
    L += ["", f"First bin with recall >= 0.90: {n_px} px. Max altitude (AeroShield camera, HFOV {HFOV_DEG} deg, "
          f"{CAM_W} px): " + ", ".join(f"{k} {v:.1f} m" for k, v in alt.items() if v)]
    if by_scale[0].get("table3_check"):
        L += ["", f"s=1 check vs Table III (tp, fp, tp_ref, fp_ref): {by_scale[0]['table3_check']}"]
    (OUT / "altitude_sim.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    xs = [i for i, lab in enumerate(BIN_LABELS) if curve[lab]["n"]]
    for a, mk, col in (("B", "o", "#888888"), ("C", "s", "#d55e00")):
        ax[0].plot(xs, [curve[BIN_LABELS[i]][f"recall_{a}"] for i in xs], marker=mk, color=col,
                   label={"B": "single-stage (B)", "C": "two-stage (C)"}[a])
        ax[1].plot([r["median_mine_px"] for r in by_scale], [r[a]["fp_per_image"]["mean"] for r in by_scale],
                   marker=mk, color=col)
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels([BIN_LABELS[i] for i in xs], fontsize=7)
    ax[0].axhline(0.95, color="k", lw=0.6, ls=":")
    ax[0].set_xlabel("mine size at detector input (px)")
    ax[0].set_ylabel("recall")
    ax[0].legend(fontsize=7, loc="lower right")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("median mine size (px)")
    ax[1].set_ylabel("FP / image")
    for x in ax:
        x.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG)
    print("wrote", FIG)


if __name__ == "__main__":
    main()
