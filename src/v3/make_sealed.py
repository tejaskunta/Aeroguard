#!/usr/bin/env python3
"""Dev/sealed split of the never-trained-on sets (FINAL_PLAN_2DAY §2; plan Step 0 items 4-5, Step 1).

Units (a unit never crosses dev/sealed):
  SULAND test_iid / test_ood  official video (sequence); random order (seed 0), then greedy balance of
                              image counts with an equal number of videos per half
  grass rumex B (no GPS)      per site, the flight in time order is cut into two contiguous halves at the
                              burst boundary (> 10 s gap) nearest the median; tiles of one DJI photo stay
                              together; sites with < 12 images are whole units. Contiguous halves leave one
                              boundary where neighbouring photos could overlap, unlike interleaved bursts.
  grass cofly B (GPS)         the flight is cut into two contiguous halves where consecutive frames are
                              >= 8 m apart (footprint ~7.5 m at 5 m altitude)
Which half becomes sealed is drawn with random.Random(0). Checks: dev ∩ sealed = ∅, sizes >= 30% per half,
nearest-neighbour duplicates (pHash Hamming, 32px RGB MSE) dev-vs-sealed and train-vs-sealed
(train = v2 train + SULAND train + grass A, the N-arm pool), montage of the closest cross pairs.
Outputs paper_results/v3/sealed_manifest.csv (+ .sha256), split_audit.{json,md}, audit_img/closest_*.jpg.
Refuses to overwrite an existing manifest (the split is frozen once written).
"""
import csv
import datetime as dt
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from data_audit import montage  # noqa: E402

MAN = C.V3 / "sealed_manifest.csv"


def suland_units(split, rng):
    rows = [r for r in csv.DictReader(open(C.SULAND / "manifest.csv", encoding="utf-8")) if r["split"] == split]
    vids = defaultdict(list)
    for r in rows:
        vids[r["video"]].append(r["image"])
    from itertools import combinations
    order = sorted(vids)
    tot = sum(len(v) for v in vids.values())
    ok = [set(c) for c in combinations(order, len(order) // 2)
          if 0.45 <= sum(len(vids[v]) for v in c) / tot <= 0.55]
    assert ok, f"no balanced equal-count video split for {split}"
    sealed = rng.choice(ok)  # random among all balanced splits (seed 0)
    return [(f"suland_{split}", n, f"video:{v}", "sealed" if v in sealed else "dev") for v in order for n in vids[v]]


def rumex_units(names, rng):
    by_site = defaultdict(list)
    for n in names:
        site = n.split("_")[1]
        t = dt.datetime.strptime(re.search(r"_DJI_(\d{14})_", n)[1], "%Y%m%d%H%M%S")
        by_site[site].append((t, n))
    units = []
    for site, items in sorted(by_site.items()):
        items.sort()
        if len(items) < 12:
            units.append((f"rumex:{site}", [n for _, n in items]))
            continue
        cuts = [i for i in range(1, len(items)) if (items[i][0] - items[i - 1][0]).total_seconds() > 10]
        c = min(cuts, key=lambda i: abs(i - len(items) / 2))
        units += [(f"rumex:{site}:first", [n for _, n in items[:c]]), (f"rumex:{site}:second", [n for _, n in items[c:]])]
    return units


def cofly_units(names):
    def ll(n):
        m = re.search(r"Lat=([\d.]+),Lon=([\d.]+)", n)
        return float(m[1]), float(m[2])

    def t(n):
        return dt.datetime.strptime(re.search(r"DATE_(\d\d_\d\d_\d{4}_\d\d_\d\d_\d\d)", n)[1], "%d_%m_%Y_%H_%M_%S")

    items = sorted(names, key=t)
    d = lambda p, q: math.hypot((p[0] - q[0]) * 111320, (p[1] - q[1]) * 111320 * math.cos(math.radians(p[0])))
    ok = [i for i in range(1, len(items)) if d(ll(items[i]), ll(items[i - 1])) >= 8]
    c = min(ok, key=lambda i: abs(i - len(items) / 2))
    return [("cofly:first", items[:c]), ("cofly:second", items[c:])]


def assign_grass(rng):
    H = C.grass_halves()
    big, small = [], []
    for ds, units in (("rumex", rumex_units(H["rumex"][1], rng)), ("cofly", cofly_units(H["cofly"][1]))):
        for u, ns in units:
            (big if u.endswith(("first", "second")) else small).append((ds, u, ns))
    out = []
    flips = {}
    for ds, u, ns in big:
        base = u.rsplit(":", 1)[0]
        if base not in flips:
            flips[base] = rng.random() < 0.5
        first_sealed = flips[base]
        k = "sealed" if (u.endswith("first") == first_sealed) else "dev"
        out += [(f"grass_{ds}", n, u, k) for n in ns]
    for ds, u, ns in sorted(small, key=lambda x: -len(x[2])):  # small sites balance the halves
        cnt = Counter(k for *_, k in out)
        k = "dev" if cnt["dev"] <= cnt["sealed"] else "sealed"
        out += [(f"grass_{ds}", n, u, k) for n in ns]
    return out


def path_of(s, n):
    if s.startswith("suland_"):
        return C.SULAND / s[len("suland_"):] / "images" / n
    return C.EG / s[len("grass_"):] / "images" / n


def dup_check(rows):
    """Nearest neighbours dev->sealed and train->sealed, per family (suland, grass)."""
    res, pairs = {}, []
    train_paths = {"suland": C.images(C.SULAND / "train" / "images") + C.images(C.V2 / "train" / "images"),
                   "grass": [C.EG / ds / "images" / n for ds, (a, b) in C.grass_halves().items() for n in a]
                   + C.images(C.V2 / "train" / "images")}
    cache = {}

    def feat(p):
        if p not in cache:
            cache[p] = (C.phash(p), C.small(p))
        return cache[p]

    for fam in ("suland", "grass"):
        R = [r for r in rows if r[0].startswith(fam)]
        dev = [path_of(s, n) for s, n, u, k in R if k == "dev"]
        sea = [path_of(s, n) for s, n, u, k in R if k == "sealed"]
        tr = train_paths[fam]
        fs, fd, ft = [feat(p) for p in sea], [feat(p) for p in dev], [feat(p) for p in tr]
        out = {}
        for name, ref, refp in (("dev", fd, dev), ("train", ft, tr)):
            ham = C.hamming_matrix([f[0] for f in fs], [f[0] for f in ref]).min(1)
            mse = C.nearest_mse([f[1] for f in fs], [f[1] for f in ref])
            m = np.array([x[0] for x in mse])
            out[name] = {"n_sealed": len(sea), "ham_le6": int((ham <= 6).sum()), "ham_le10": int((ham <= 10).sum()),
                         "mse_le80": int((m <= 80).sum()), "mse_le200": int((m <= 200).sum()),
                         "mse_median": float(np.median(m)), "mse_min": float(m.min())}
            for i in np.argsort(m)[:5]:
                pairs.append((fam, name, float(m[i]), sea[i], refp[mse[i][1]]))
        # within-sealed baseline: nearest other sealed image (what "same burst" similarity looks like)
        ws = C.nearest_mse([f[1] for f in fs], [f[1] for f in fs])
        stack = np.stack([f[1] for f in fs])
        wm = []
        for i, q in enumerate(stack):
            dd = ((stack - q) ** 2).mean(axis=(1, 2, 3))
            dd[i] = np.inf
            wm.append(dd.min())
        out["within_sealed_mse_median"] = float(np.median(wm))
        res[fam] = out
    return res, pairs


def main():
    if MAN.exists():
        raise SystemExit(f"{MAN} exists: the split is frozen. Delete it deliberately (and log why) to rebuild.")
    rng = random.Random(0)
    rows = suland_units("test_iid", rng) + suland_units("test_ood", rng) + assign_grass(rng)
    keys = [(s, n) for s, n, u, k in rows]
    assert len(keys) == len(set(keys)), "an image appears twice"
    units = defaultdict(set)
    for s, n, u, k in rows:
        units[u].add(k)
    assert all(len(v) == 1 for v in units.values()), "a unit crosses dev/sealed"
    summ = {}
    for s in sorted({r[0] for r in rows}):
        c = Counter(k for ss, n, u, k in rows if ss == s)
        nb = Counter()
        for ss, n, u, k in rows:
            if ss == s:
                lp = (C.SULAND / s[7:] / "labels" if s.startswith("suland") else C.EG / s[6:] / "labels") / (Path(n).stem + ".txt")
                nb[k] += len(C.read_labels(lp) or [])
        summ[s] = {"dev": c["dev"], "sealed": c["sealed"], "boxes_dev": nb["dev"], "boxes_sealed": nb["sealed"],
                   "units": {k: sorted({u for ss, n, u, kk in rows if ss == s and kk == k}) for k in ("dev", "sealed")},
                   "min_share": min(c["dev"], c["sealed"]) / (c["dev"] + c["sealed"])}
    gd = sum(v["dev"] for k, v in summ.items() if k.startswith("grass"))
    gs = sum(v["sealed"] for k, v in summ.items() if k.startswith("grass"))
    summ["grass_all"] = {"dev": gd, "sealed": gs, "min_share": min(gd, gs) / (gd + gs)}
    bad = [k for k, v in summ.items() if v["min_share"] < 0.30]
    dups, pairs = dup_check(rows)
    pairs.sort(key=lambda x: x[2])
    for fam in ("suland", "grass"):
        pp = [p for p in pairs if p[0] == fam][:8]
        if pp:
            montage([(x, None) for p in pp for x in (p[3], p[4])], C.V3 / "audit_img" / f"closest_{fam}.jpg", cols=4)
    res = {"summary": summ, "balance_fail": bad, "duplicates": dups,
           "closest_pairs": [(f, w, m, str(a.name), str(b.name)) for f, w, m, a, b in pairs[:20]]}
    (C.V3 / "split_audit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if bad:
        raise SystemExit(f"balance check failed (< 30% in a half): {bad}; manifest NOT written")
    with open(MAN, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set", "image", "unit", "half"])
        w.writerows(sorted(rows))
    sha = hashlib.sha256(MAN.read_bytes()).hexdigest()
    (C.V3 / "sealed_manifest.csv.sha256").write_text(sha + "  sealed_manifest.csv\n")
    L = ["# Dev/sealed split audit", "", f"manifest sha256 `{sha}`", "",
         "| set | dev imgs | sealed imgs | dev boxes | sealed boxes | min share | sealed units |", "|---|---|---|---|---|---|---|"]
    for k, v in summ.items():
        L.append(f"| {k} | {v['dev']} | {v['sealed']} | {v.get('boxes_dev', '')} | {v.get('boxes_sealed', '')} | "
                 f"{v['min_share']:.2f} | {', '.join(v.get('units', {}).get('sealed', []))} |")
    L += ["", "## Near-duplicates of sealed images (nearest neighbour)", "",
          "| family | reference | n sealed | ham<=6 | ham<=10 | MSE<=80 | MSE<=200 | MSE median | MSE min |", "|---|---|---|---|---|---|---|---|---|"]
    for fam, o in dups.items():
        for ref in ("dev", "train"):
            x = o[ref]
            L.append(f"| {fam} | {ref} | {x['n_sealed']} | {x['ham_le6']} | {x['ham_le10']} | {x['mse_le80']} | "
                     f"{x['mse_le200']} | {x['mse_median']:.0f} | {x['mse_min']:.0f} |")
        L.append(f"| {fam} | (within sealed, baseline) | | | | | | {o['within_sealed_mse_median']:.0f} | |")
    (C.V3 / "split_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
