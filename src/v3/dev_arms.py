#!/usr/bin/env python3
"""Day 2, D2-0 (FINAL_PLAN_2DAY §4): every trained model on v2 val + the DEV halves only, through the same
comparison code the sealed pass will use (compare.py). Nothing is selected here: checkpoints follow the
v2 rule (dump.choose_ckpt), thresholds the val rule. Missing runs are skipped and listed.
Also checks each run finished: epochs in results.csv and no NaN loss.

    python src/v3/dev_arms.py            -> paper_results/v3/dev_arms.{json,md}
"""
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import compare as K  # noqa: E402
import dump as D  # noqa: E402
import protocol as P  # noqa: E402

ALL = ([f"base_s{k}" for k in range(5)] + [f"R_s{k}" for k in range(5)] + [f"N_s{k}" for k in range(5)]
       + [f"base_s{k}_t4" for k in range(3)] + [f"C_s{k}" for k in range(3)] + ["R_s1_t4", "R_s2_t4"]
       + [f"{a}_s{k}{t}" for a in ("S", "SP") for t in ("", "_t4") for k in range(3)])   # ladder (RUN_LOG amendment 2)


def run_health(model):
    d = D.run_dir(model)
    rows = list(csv.DictReader(open(d / "results.csv", encoding="utf-8")))
    nan = any(any(isinstance(v, str) and v.strip().lower() in ("nan", "inf") for v in r.values()) for r in rows)
    args = (d / "args.yaml").read_text(encoding="utf-8")
    ep = int(next(l.split(":")[1] for l in args.splitlines() if l.startswith("epochs:")))
    pat = int(next(l.split(":")[1] for l in args.splitlines() if l.startswith("patience:")))
    n = len(rows)
    # Ultralytics fitness = 0.1 mAP50 + 0.9 mAP50-95; early stopping fires after `patience` epochs without gain
    key = lambda r, s: float(next(v for k, v in r.items() if k.strip() == s))
    fit = [0.1 * key(r, "metrics/mAP50(B)") + 0.9 * key(r, "metrics/mAP50-95(B)") for r in rows]
    best = max(range(n), key=lambda i: fit[i])
    early = n < ep and n - 1 - best >= pat
    return {"epochs_run": n, "epochs_cfg": ep, "patience": pat, "best_epoch": best + 1, "nan": nan,
            "early_stopped": early,
            "finished": (n == ep or early) and not nan and (d / "weights" / "last.pt").exists()}


def available(model):
    d = D.run_dir(model)
    ok = (d / "weights" / "best.pt").exists() and (d / "weights" / "last.pt").exists() and (d / "results.csv").exists()
    if ok and d.name.startswith("det_v3_"):  # PC v3 runs count only once the queue wrote its done marker (not a HOLD):
        mk = C.ROOT / "paper_results" / "gpu_done" / d.name  # a run still training must never enter the prediction cache
        ok = mk.exists() and not mk.read_text(encoding="utf-8", errors="ignore").startswith("HOLD")
    return ok


def main():
    models = [m for m in ALL if available(m)]
    missing = [m for m in ALL if m not in models]
    res = {"missing": missing, "models": {}}
    thr, recs = {}, {}
    for m in models:
        h = run_health(m)
        ck = D.dump_all(m)
        val = D.get(m, ck, "v2_valid")
        t = P.thr95(val)
        thr[m] = t
        recs[m] = {f: D.get(m, ck, f"{f}_dev") for f in K.FAMILIES}
        row = {"health": h, "ckpt": ck, "thr95": t, "val": P.point(val, t) if t is not None else None}
        if t is not None:
            assert row["val"]["recall"] >= 0.95
            row["v2_test"] = P.point(D.get(m, ck, "v2_test"), t)
            for f in K.FAMILIES:
                row[f] = P.point(recs[m][f], t)
        res["models"][m] = row
        print(m, ck, t, h, flush=True)
    res["compare"] = {}
    for arm, tr in K.TRACKS.items():
        if all(m in models for m in tr["arm"] + tr["base"]):
            c = K.compare(tr["arm"], tr["base"], recs, thr, K.FAMILIES)
            g = K.pooled_recall_diff(tr["arm"], tr["base"], recs, thr) if arm in ("N", "R") else None
            c["recall_guard"] = g
            c["verdict_dev_only"] = K.verdict(arm, c, g)
            res["compare"][arm] = c
    res["nine_dev_only"] = K.nine(res["compare"])
    res["hardware"] = {f"{a} vs {b}": {f: {"pc": P.point(recs[a][f], thr[a]), "t4": P.point(recs[b][f], thr[b])}
                                       for f in K.FAMILIES}
                       for a, b in K.HW_PAIRS if a in models and b in models and thr[a] is not None and thr[b] is not None}
    (C.V3 / "dev_arms.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")

    f = lambda p: "-" if p is None else (f"{p['fp_per_image']:.3f} / {p['recall']:.3f}" if p["recall"] is not None
                                         else f"{p['fp_per_image']:.3f}")
    L = ["# Dev halves: all arms (no selection; sealed untouched)", "", f"Missing runs: {', '.join(missing) or 'none'}", "",
         "| model | epochs (cfg) | finished | ckpt | thr95 | val R | v2 test | grass dev FP | SULAND-IID dev | SULAND-OOD dev |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in res["models"].items():
        h = r["health"]
        L.append(f"| {m} | {h['epochs_run']} ({h['epochs_cfg']}) | {h['finished']} | {r['ckpt']} | {r['thr95']} | "
                 f"{r['val']['recall']:.3f} | {f(r.get('v2_test'))} | {f(r.get('grass'))} | {f(r.get('suland_iid'))} | "
                 f"{f(r.get('suland_ood'))} |" if r["thr95"] is not None else
                 f"| {m} | {h['epochs_run']} ({h['epochs_cfg']}) | {h['finished']} | {r['ckpt']} | not reached | | | | | |")
    ci = lambda t: "-" if t is None or t["ci"][0] is None else f"{t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]"
    L += ["", "## Across-seed differences, arm - base (dev only; NOT a test result)", "",
          "| arm | set | seeds | d FP/img [t-CI] | d recall [t-CI] |", "|---|---|---|---|---|"]
    for arm, c in res["compare"].items():
        for fam in K.FAMILIES:
            L.append(f"| {arm} | {fam} | {len(c['pairs'])} | {ci(c[fam]['d_fp'])} | {ci(c[fam]['d_recall'])} |")
        if c["recall_guard"]:
            L.append(f"| {arm} | pooled SULAND recall guard | | | {ci(c['recall_guard'])} |")
    L += ["", "## Hardware: same seed, PC vs T4 (dev)", "", "| pair | grass FP PC → T4 | SULAND-IID PC → T4 | SULAND-OOD PC → T4 |",
          "|---|---|---|---|"]
    for k, v in res["hardware"].items():
        L.append(f"| {k} | {f(v['grass']['pc'])} → {f(v['grass']['t4'])} | {f(v['suland_iid']['pc'])} → {f(v['suland_iid']['t4'])} | "
                 f"{f(v['suland_ood']['pc'])} → {f(v['suland_ood']['t4'])} |")
    (C.V3 / "dev_arms.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    import torch
    torch.set_num_threads(6)
    main()
