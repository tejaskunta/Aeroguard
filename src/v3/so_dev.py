#!/usr/bin/env python3
"""RUN_LOG v3 amendment 5 (a): SULAND-only control SO vs S and base, DEV halves (and the drone corpus's development
test split) only -- no sealed image is read. Same prediction settings, checkpoint rule (best vs last by val FP at
thr95) and thr95 rule as every model. dump.py is not modified (its hash is frozen); the few lines needed are here.

    python src/v3/so_dev.py   -> paper_results/v3/so_dev.{json,md}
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

SETS = ("v2_valid", "v2_test", "grass_dev", "suland_iid_dev", "suland_ood_dev")
PRED = C.V3 / "so_preds"


def run_dir(k):
    return D.R / f"det_v3_SO_s{k}"


def get(k, ck, s):
    f = PRED / f"SO_s{k}" / f"{ck}_{s}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    ims, labs = D.set_items(s)
    recs = D.predict(run_dir(k) / "weights" / f"{ck}.pt", ims, labs)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(recs), encoding="utf-8")
    return recs


def choose(k):
    res = {}
    for ck in ("best", "last"):
        t = P.thr95(get(k, ck, "v2_valid"))
        res[ck] = (P.point(get(k, ck, "v2_valid"), t)["fp_per_image"] if t is not None else float("inf"), t)
    ck = "best" if res["best"][0] < res["last"][0] else "last"
    return ck, res[ck][1]


def summarise(recs, t):
    pooled = recs["suland_iid_dev"] + recs["suland_ood_dev"]
    out = {"pooled": M.map_of(pooled), "iid": M.map_of(recs["suland_iid_dev"]), "ood": M.map_of(recs["suland_ood_dev"]),
           "v2test": M.map_of(recs["v2_test"]), "thr95": t}
    if t is not None:
        out["points"] = {s: P.point(recs[s], t) for s in SETS[1:]}
    return out


def main():
    fz = json.loads((C.V3 / "frozen.json").read_text(encoding="utf-8"))
    res = {"note": "amendment 5(a); dev halves + v2 test (development only)", "models": {}}
    for k in range(3):
        ck, t = choose(k)
        res["models"][f"SO_s{k}"] = {"ckpt": ck, **summarise({s: get(k, ck, s) for s in SETS}, t)}
        for arm in ("S", "base"):
            m = f"{arm}_s{k}"
            ckm = fz["models"][m]["ckpt"]
            recs = {s: D.get(m, ckm, s) for s in SETS}
            res["models"][m] = {"ckpt": ckm, **summarise(recs, P.thr95(recs["v2_valid"]))}
        print("seed", k, "done", flush=True)
    mean = lambda arm, key, sub: float(np.mean([res["models"][f"{arm}_s{k}"][key][sub] for k in range(3)]))
    diff = lambda a, b, key: P.across([res["models"][f"{a}_s{k}"][key]["map50"] - res["models"][f"{b}_s{k}"][key]["map50"]
                                       for k in range(3)])
    res["diff"] = {f"{a}-{b}:{key}": diff(a, b, key) for a, b in (("SO", "S"), ("SO", "base"), ("S", "base"))
                   for key in ("pooled", "iid", "ood")}
    f3 = lambda x: f"{x:.3f}"
    fs = lambda x: (f"$-${abs(x):.3f}" if x < 0 else f"$+${x:.3f}")
    ci = lambda c: f"[{fs(c['ci'][0])}, {fs(c['ci'][1])}]"
    reached = sum(res["models"][f"SO_s{k}"]["thr95"] is not None for k in range(3))
    mac = {}
    for arm, tag in (("SO", "so"), ("S", "s"), ("base", "b")):
        for key in ("iid", "ood", "pooled", "v2test"):
            mac[f"dev{tag}map{key}"] = f3(mean(arm, key, "map50"))
    for key in ("pooled", "iid", "ood"):
        c = res["diff"][f"SO-S:{key}"]
        mac[f"devsominuss{key}"] = fs(c["mean"])
        mac[f"devsominuss{key}ci"] = ci(c)
    mac["sothrreached"] = str(reached)
    if reached == 3:
        v2r = [res["models"][f"SO_s{k}"]["points"]["v2_test"]["recall"] for k in range(3)]
        mac["sovtwor"] = f3(float(np.mean(v2r)))
        mac["sooodr"] = f3(float(np.mean([res["models"][f"SO_s{k}"]["points"]["suland_ood_dev"]["recall"] for k in range(3)])))
    res["macros"] = mac
    (C.V3 / "so_dev.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    L = ["# SULAND-only control (dev halves; amendment 5a)", "",
         "| model | ckpt | thr95 | dev IID mAP50 | dev OOD mAP50 | pooled dev mAP50 | dev OOD R (FP) at thr95 | v2 test R (FP) |",
         "|---|---|---|---|---|---|---|---|"]
    for m, r in res["models"].items():
        p = r.get("points")
        pr = lambda s: f"{p[s]['recall']:.3f} ({p[s]['fp_per_image']:.3f})" if p else "n.r."
        L.append(f"| {m} | {r['ckpt']} | {r['thr95']} | {r['iid']['map50']:.3f} | {r['ood']['map50']:.3f} | "
                 f"{r['pooled']['map50']:.3f} | {pr('suland_ood_dev')} | {pr('v2_test')} |")
    L += ["", "Seed-paired mAP50 differences (t-CI):", ""] + [f"- {k}: {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"
                                                            for k, v in res["diff"].items()]
    (C.V3 / "so_dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    import torch
    torch.set_num_threads(16)
    main()
