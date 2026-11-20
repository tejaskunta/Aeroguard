#!/usr/bin/env python3
"""Rebuild the full list of the 30 evaluation images removed as leaks.

phase2_second_filter.py ran twice (--mse 100, then --mse 900 after a manual
montage review) and each run overwrote split_v2/removed_leaks.csv, so the
committed file lists only the 17 second-pass removals. The complete set of 30 is
preserved in audit_v2/embedding_removed_recheck.csv; the v2 split of each
first-pass image is its group's split in split_v2/groups.csv (removed images are
the recorded group example). Totals must reproduce 19 validation / 11 test.

Output: paper_results/split_v2/removed_leaks_full.csv
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S2 = ROOT / "paper_results" / "split_v2"
A2 = ROOT / "paper_results" / "audit_v2"


def main() -> int:
    rec = list(csv.DictReader(open(A2 / "embedding_removed_recheck.csv", encoding="utf-8")))
    p2 = {r["name"]: r["split"] for r in csv.DictReader(open(S2 / "removed_leaks.csv", encoding="utf-8"))}
    groups = {r["example"]: r for r in csv.DictReader(open(S2 / "groups.csv", encoding="utf-8"))}
    rows = []
    for r in rec:
        n = r["name"]
        if n in p2:
            split, pas = p2[n], 2
            rule = "pHash<=2 (dihedral) and 32x32 RGB MSE<=900 to a train image, confirmed by montage review"
        else:
            split, pas = groups[n]["split"], 1
            rule = "pHash<=2 (dihedral) and 32x32 RGB MSE<=100 to a train image"
        if n.startswith("ds0_0043_JPG"):
            rule += "; cross-source re-export of ds1_0043_JPG"
        rows.append({"split": split, "name": n, "pass": pas, "rule": rule,
                     "phash_train_partner": r["phash_train_name"],
                     "embedding_nn_train": r["nn_v2_train"], "cosine_to_nn": r["cosine_nn"],
                     "mse32_to_embedding_nn": r["mse_nn"],
                     "group_id": groups[n]["group_id"] if n in groups else ""})
    c = Counter(r["split"] for r in rows)
    if len(rows) != 30 or c["valid"] != 19 or c["test"] != 11:
        print(f"unexpected totals: {len(rows)} rows, {dict(c)}")
        return 1
    with open(S2 / "removed_leaks_full.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda x: (x["pass"], x["split"], x["name"])))
    print(f"wrote {S2 / 'removed_leaks_full.csv'}: {len(rows)} rows, {dict(c)}, "
          f"pass counts {dict(Counter(r['pass'] for r in rows))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
