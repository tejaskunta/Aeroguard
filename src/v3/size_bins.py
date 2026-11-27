#!/usr/bin/env python3
"""Ladder explanation (RUN_LOG amendment 2): recall by mine size for base, S and SP (seeds 0-2, each track).

Size = sqrt(GT box area) in pixels of the evaluation image (640 px on the long side, i.e. detector-input pixels);
bins as src/analysis/recall_by_size.py: <16, 16-32, 32-64, >=64. Matching = greedy by confidence at IoU 0.5
(recall_by_size.gt_hits) on the detections kept at each model's frozen threshold.
Sets: sealed SULAND-IID and SULAND-OOD (predictions cached by score_sealed.py), and the v2 test split
(development-only, reused many times). Per bin: mean recall over seeds, and the seed-paired differences
S - base (row 1) and SP - S (row 2) with the across-seed t-interval (descriptive; the tests are in compare.py).

    python src/v3/size_bins.py [--dry-dev]   -> paper_results/v3/[drydev_]size_bins.{json,md}
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import dump as D  # noqa: E402
import protocol as P  # noqa: E402
import score_sealed as S  # noqa: E402
from recall_by_size import BINS, LABELS, gt_hits  # noqa: E402

import numpy as np  # noqa: E402

SETS = ("suland_iid", "suland_ood", "v2_test")


def bin_recall(recs, t):
    hit, tot = np.zeros(len(LABELS)), np.zeros(len(LABELS))
    for r in recs:
        if not r["gt"]:
            continue
        h = gt_hits(r["gt"], [d for d in r["dets"] if d["conf"] >= t])
        for g, ok in zip(r["gt"], h):
            k = int(np.searchsorted(BINS, np.sqrt((g[2] - g[0]) * (g[3] - g[1])), side="right") - 1)
            tot[k] += 1
            hit[k] += ok
    return {"n": tot.tolist(), "recall": [None if n == 0 else float(h / n) for h, n in zip(hit, tot)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-dev", action="store_true")
    a = ap.parse_args()
    tag = "drydev_" if a.dry_dev else ""
    fzp = C.V3 / "frozen.json"
    fz = json.loads(fzp.read_text()) if fzp.exists() else S.frozen_dev_stand_in()

    def load(m, s):
        ck = fz["models"][m]["ckpt"]
        if s == "v2_test":
            return D.get(m, ck, "v2_test")
        if a.dry_dev:
            return D.get(m, ck, f"{s}_dev")
        return json.loads((C.V3 / "sealed_preds" / m / f"{s}.json").read_text(encoding="utf-8"))

    res = {"half": "dev" if a.dry_dev else "sealed", "bins": LABELS, "tracks": {}}
    for tr, suf in (("PC", ""), ("T4", "_t4")):
        rows = {}
        for arm in ("base", "S", "SP"):
            ms = [f"{arm}_s{k}{suf}" for k in range(3)]
            if not all(m in fz["models"] and fz["models"][m]["thr95"] is not None for m in ms):
                continue
            rows[arm] = {m: {s: bin_recall(load(m, s), fz["models"][m]["thr95"]) for s in SETS} for m in ms}
        if not rows:
            continue
        out = {"mean": {}, "diff": {}}
        for arm, by in rows.items():
            out["mean"][arm] = {s: [None if any(by[m][s]["recall"][b] is None for m in by)
                                    else float(np.mean([by[m][s]["recall"][b] for m in by])) for b in range(len(LABELS))]
                                for s in SETS}
            out["mean"][arm]["n"] = {s: next(iter(by.values()))[s]["n"] for s in SETS}
        for name, hi, lo in (("S-base", "S", "base"), ("SP-S", "SP", "S"), ("SP-base", "SP", "base")):
            if hi in rows and lo in rows:
                out["diff"][name] = {}
                for s in SETS:
                    cells = []
                    for b in range(len(LABELS)):
                        ds = [rows[hi][f"{hi}_s{k}{suf}"][s]["recall"][b] - rows[lo][f"{lo}_s{k}{suf}"][s]["recall"][b]
                              for k in range(3) if rows[hi][f"{hi}_s{k}{suf}"][s]["recall"][b] is not None
                              and rows[lo][f"{lo}_s{k}{suf}"][s]["recall"][b] is not None]
                        cells.append(P.across(ds) if ds else None)
                    out["diff"][name][s] = cells
        res["tracks"][tr] = out
    (C.V3 / f"{tag}size_bins.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    fm = lambda x: "-" if x is None else f"{x:.2f}"
    fc = lambda c: "-" if c is None else (f"{c['mean']:+.2f}" if c["ci"][0] is None
                                          else f"{c['mean']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]")
    L = [f"# Recall by mine size ({res['half']} SULAND halves; v2 test development-only)", "",
         "Mean recall over seeds 0-2 at each model's frozen threshold; differences seed-paired with the 95% t-interval.", ""]
    for tr, out in res["tracks"].items():
        for s in SETS:
            L += [f"## {tr} track, {s}", "", "| row | " + " | ".join(f"{b} px" for b in LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
            arms = list(out["mean"])
            if arms:
                L.append("| mines (n) | " + " | ".join(str(int(n)) for n in out["mean"][arms[0]]["n"][s]) + " |")
            for arm in arms:
                L.append(f"| {arm} | " + " | ".join(fm(x) for x in out["mean"][arm][s]) + " |")
            for name, by in out["diff"].items():
                L.append(f"| {name} | " + " | ".join(fc(c) for c in by[s]) + " |")
            L.append("")
    (C.V3 / f"{tag}size_bins.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
