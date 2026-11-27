#!/usr/bin/env python3
"""RUN_LOG v3 amendment 5 (c): video-level robustness of the two sealed primaries that the paper's claims rest on.
Cached sealed predictions only (no model is run, no new image is read). Frames of one SULAND video are strongly
correlated, so the frame bootstrap of the original tests is too narrow; here whole videos are resampled.

  S  (look 1): mean over seeds 0-2 of the OOD recall difference S_sk - base_sk at each model's frozen thr95.
               Units: the 5 sealed OOD videos.
  W  (look 3): mean over seeds 0-2 of the pooled SULAND mAP50 difference W - S_sk. Units: 3 IID + 5 OOD videos,
               resampled within set (IID and OOD separately), the same draw for every seed.
For each: point, cluster-bootstrap 95% percentile interval (B 2000, seed 42) and leave-one-video-out range.

    python src/v3/cluster_boot.py   -> paper_results/v3/cluster_boot.{json,md}
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import infer_sealed as IS  # noqa: E402
import protocol as P  # noqa: E402

B, SEED = 2000, 42
V3 = C.V3


def load(m, fam):
    return json.loads((V3 / "sealed_preds" / m / f"{fam}.json").read_text(encoding="utf-8"))


def units(recs):
    man = {r["image"]: r["unit"] for r in csv.DictReader(open(V3 / "sealed_manifest.csv", encoding="utf-8"))
           if r["half"] == "sealed"}
    u = [man[r["name"]] for r in recs]
    names = sorted(set(u))
    return [np.where(np.array(u) == n)[0] for n in names], names


def per_img(recs, t):
    c = P.counts(recs, t)
    return c[:, 0].astype(float), c[:, 2].astype(float)   # tp, gt


def s_primary():
    fz = json.loads((V3 / "frozen.json").read_text(encoding="utf-8"))
    pairs = []
    for k in range(3):
        a, b = load(f"S_s{k}", "suland_ood"), load(f"base_s{k}", "suland_ood")
        assert [r["name"] for r in a] == [r["name"] for r in b]
        ta, tb = fz["models"][f"S_s{k}"]["thr95"], fz["models"][f"base_s{k}"]["thr95"]
        tpa, gt = per_img(a, ta)
        tpb, _ = per_img(b, tb)
        pairs.append((tpa, tpb, gt))
    U, names = units(load("S_s0", "suland_ood"))

    def stat(idx_units):
        ix = np.concatenate([U[i] for i in idx_units])
        return float(np.mean([(tpa[ix].sum() - tpb[ix].sum()) / gt[ix].sum() for tpa, tpb, gt in pairs]))

    allu = list(range(len(U)))
    point = stat(allu)
    rng = np.random.default_rng(SEED)
    bs = [stat(rng.integers(0, len(U), len(U))) for _ in range(B)]
    lovo = {names[j]: stat([i for i in allu if i != j]) for j in allu}
    return {"metric": "OOD recall, S - base, mean over seeds", "units": names, "point": point,
            "cluster_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "lovo": lovo, "lovo_min": min(lovo.values()), "lovo_max": max(lovo.values())}


def w_primary():
    W = {fam: json.loads((IS.CACHE / "W" / f"{fam}.json").read_text(encoding="utf-8")) for fam in ("suland_iid", "suland_ood")}
    S = {k: {fam: load(f"S_s{k}", fam) for fam in ("suland_iid", "suland_ood")} for k in range(3)}
    recs_w = W["suland_iid"] + W["suland_ood"]
    per_w = IS.per_image_ap50(recs_w)
    per_s = {k: IS.per_image_ap50(S[k]["suland_iid"] + S[k]["suland_ood"]) for k in range(3)}
    Ui, ni = units(W["suland_iid"])
    Uo, no = units(W["suland_ood"])
    off = len(W["suland_iid"])
    Uo = [u + off for u in Uo]
    names = ni + no

    def stat(iu, ou):
        ix = np.concatenate([Ui[i] for i in iu] + [Uo[j] for j in ou])
        return float(np.mean([IS.ap50_from(per_w, ix) - IS.ap50_from(per_s[k], ix) for k in range(3)]))

    point = stat(range(len(Ui)), range(len(Uo)))
    rng = np.random.default_rng(SEED)
    bs = [stat(rng.integers(0, len(Ui), len(Ui)), rng.integers(0, len(Uo), len(Uo))) for _ in range(B)]
    lovo = {}
    for j, n in enumerate(ni):
        lovo[n] = stat([i for i in range(len(Ui)) if i != j], range(len(Uo)))
    for j, n in enumerate(no):
        lovo[n] = stat(range(len(Ui)), [i for i in range(len(Uo)) if i != j])
    return {"metric": "pooled SULAND mAP50, W - S, mean over seeds", "units": names, "point": point,
            "cluster_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "lovo": lovo, "lovo_min": min(lovo.values()), "lovo_max": max(lovo.values())}


def main():
    res = {"note": "RUN_LOG v3 amendment 5 (c): robustness of existing sealed results; cached predictions only",
           "S": s_primary(), "W": w_primary()}
    (V3 / "cluster_boot.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Video-level robustness of the sealed primaries (amendment 5c)", ""]
    for k in ("S", "W"):
        r = res[k]
        L += [f"## {k}: {r['metric']}", "",
              f"- point {r['point']:+.4f}; video-cluster bootstrap 95% CI [{r['cluster_ci'][0]:+.4f}, {r['cluster_ci'][1]:+.4f}] "
              f"over {len(r['units'])} videos", f"- leave-one-video-out range [{r['lovo_min']:+.4f}, {r['lovo_max']:+.4f}]",
              "- " + "; ".join(f"without {u}: {v:+.4f}" for u, v in r["lovo"].items()), ""]
    (V3 / "cluster_boot.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
