"""Qualitative figure: base vs S vs W on sealed SULAND-OOD images (cached sealed predictions only).

Reads only files already produced by the sealed passes (no model is run, nothing is re-scored).
  python src/v3/fig_examples.py --list      # print candidate images per outcome
  python src/v3/fig_examples.py             # write paper/figs/examples_ood.pdf
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "paper_results" / "v3"
IMG = ROOT.parent / "ext_data" / "suland" / "sub" / "test_ood" / "images"
OUT = ROOT / "paper" / "figs" / "examples_ood.pdf"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def at_thr(rec, thr):
    """Greedy match (IoU >= 0.5) of kept boxes to GT; returns (tp_boxes, fp_boxes, hit_gt_flags)."""
    dets = sorted([d for d in rec["dets"] if d["conf"] >= thr], key=lambda d: -d["conf"])
    hit = [False] * len(rec["gt"]); tp, fp = [], []
    for d in dets:
        best, bj = 0.0, -1
        for j, g in enumerate(rec["gt"]):
            if not hit[j]:
                v = iou(d["box"], g)
                if v > best: best, bj = v, j
        if best >= 0.5: hit[bj] = True; tp.append(d)
        else: fp.append(d)
    return tp, fp, hit


def load():
    fz = json.load(open(V3 / "frozen.json"))
    thr = {"base": fz["models"]["base_s0"]["thr95"], "S": fz["models"]["S_s0"]["thr95"],
           "W": json.load(open(V3 / "sealed_infer.json"))["rows"]["0"]["thr95"]["cand"]}
    recs = {"base": json.load(open(V3 / "sealed_preds" / "base_s0" / "suland_ood.json")),
            "S": json.load(open(V3 / "sealed_preds" / "S_s0" / "suland_ood.json")),
            "W": json.load(open(V3 / "infer_sealed_preds" / "W" / "suland_ood.json"))}
    by = {m: {r["name"]: r for r in v} for m, v in recs.items()}
    return thr, by


def outcomes(thr, by):
    rows = []
    for n in by["W"]:
        if not by["W"][n]["gt"]: continue
        o = {m: at_thr(by[m][n], thr[m]) for m in ("base", "S", "W")}
        rows.append((n, {m: (sum(o[m][2]), len(o[m][1])) for m in o}, len(by["W"][n]["gt"])))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", action="store_true")
    ap.add_argument("--pick", nargs="*", default=None); a = ap.parse_args()
    thr, by = load()
    if a.list:
        print("thresholds", thr)
        for n, o, g in outcomes(thr, by):
            print(n, "gt", g, " ".join(f"{m}:tp{o[m][0]}/fp{o[m][1]}" for m in o))
        return
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.patches as pa
    from PIL import Image
    picks = a.pick or PICKS
    cols = [("base", "Base"), ("S", "S"), ("W", "S + W")]
    fig, ax = plt.subplots(len(picks), 3, figsize=(3.45, 1.18 * len(picks)))
    for i, n in enumerate(picks):
        im = Image.open(IMG / n).convert("RGB"); W_, H_ = im.size
        g = by["W"][n]["gt"]
        cx = sum((b[0] + b[2]) / 2 for b in g) / len(g); cy = sum((b[1] + b[3]) / 2 for b in g) / len(g)
        half = 0.22 * min(W_, H_)
        x0 = min(max(cx - half, 0), W_ - 2 * half); y0 = min(max(cy - half, 0), H_ - 2 * half)
        crop = im.crop((x0, y0, x0 + 2 * half, y0 + 2 * half))
        for j, (m, title) in enumerate(cols):
            t = ax[i, j]; t.imshow(crop); t.set_xticks([]); t.set_yticks([])
            for s in t.spines.values(): s.set_linewidth(0.4)
            tp, fp, _ = at_thr(by[m][n], thr[m])
            for b in g:
                t.add_patch(pa.Rectangle((b[0] - x0, b[1] - y0), b[2] - b[0], b[3] - b[1], fill=False,
                                         ec="white", lw=0.9, ls=(0, (2, 1.5))))
            for d, c in [(d, "#00d26a") for d in tp] + [(d, "#ff3b30") for d in fp]:
                b = d["box"]
                t.add_patch(pa.Rectangle((b[0] - x0, b[1] - y0), b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=1.1))
            if i == 0: t.set_title(title, fontsize=7, pad=2)
            if j == 0: t.set_ylabel(n.split("_")[1], fontsize=6, labelpad=1)
            t.set_xlim(0, 2 * half); t.set_ylim(2 * half, 0)
    plt.subplots_adjust(left=0.05, right=0.995, top=0.95, bottom=0.005, wspace=0.03, hspace=0.03)
    fig.savefig(OUT, dpi=300); print("wrote", OUT)


PICKS = ["suland_US4_00368.jpg", "suland_US7_00083.jpg", "suland_US5_00016.jpg", "suland_US8_00125.jpg"]

if __name__ == "__main__":
    sys.exit(main())
