#!/usr/bin/env python3
"""Figure: single-stage vs two-stage operating points, five detector seeds.

Per seed: the full test FP/image-vs-recall curve of the single-stage detector
(every confidence threshold) and of the two-stage family at the val-chosen
(c0, pi) (every tau), with the two DEPLOYED, validation-selected points marked:
B (single-stage, val-matched recall) and C (two-stage, rule A). The curves use
test labels and are shown only to locate the deployed points; no threshold is
read off them.

Input: paper_results/analysis/twostage_rule_a.json
Output: paper/figs/twostage_operating_points.pdf (+ .png)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
N_GT, N_IMG = 253, 189
C_SINGLE, C_TWO = "#3b6ea8", "#c8553d"


def main():
    ra = json.loads((ROOT / "paper_results/analysis/twostage_rule_a.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, axes = plt.subplots(1, 5, figsize=(7.1, 1.75), sharey=True)
    for ax, s in zip(axes, ra["seeds"]):
        o = s["oracle_test"]
        for pts, col, lab in ((o["curve_yolo"], C_SINGLE, "single-stage curve"),
                              (o["curve_two_stage"], C_TWO, "two-stage curve")):
            pts = sorted(pts)
            ax.plot([tp / N_GT for tp, fp in pts], [fp / N_IMG for tp, fp in pts], color=col,
                    lw=0.8, alpha=0.55, label=lab, drawstyle="steps-post")
        t = s["rule_a"]["test_arms"]
        ax.plot(t["B"]["recall"], t["B"]["fp_per_image"], "o", ms=4.2, mfc="white", mec=C_SINGLE, mew=1.1,
                label="B: single-stage (val-chosen)")
        ax.plot(t["C"]["recall"], t["C"]["fp_per_image"], "s", ms=4.2, color=C_TWO,
                label="C: two-stage (val-chosen)")
        ax.annotate("", xy=(t["C"]["recall"], t["C"]["fp_per_image"]),
                    xytext=(t["B"]["recall"], t["B"]["fp_per_image"]),
                    arrowprops=dict(arrowstyle="->", lw=0.7, color="0.25"))
        ax.set_xlim(0.925, 0.992)
        ax.set_ylim(0, 1.6)
        ax.set_title(f"seed {s['seed']}", pad=2)
        ax.set_xlabel("box recall")
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].set_ylabel("false positives / image")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout(pad=0.3, w_pad=0.4)
    out = ROOT / "paper/figs/twostage_operating_points"
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print("wrote", out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
