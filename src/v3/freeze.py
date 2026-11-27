#!/usr/bin/env python3
"""Gate 2 / FREEZE (FINAL_PLAN_2DAY §4). Writes paper_results/v3/frozen.json once:
  - every model of the comparison (compare.TRACKS + HW_PAIRS), its track, the checkpoint chosen by the
    v2 rule, the weights path + sha256, the val-chosen threshold (or "not reached") and val point
  - sha256 of the sealed manifest and of the scoring code (protocol.py, compare.py, score_sealed.py,
    dump.py); score_sealed.py refuses to run if any of them changed
Refuses to overwrite. Every model must exist and pass the run-health check (all epochs or early stop,
no NaN). Appends a RUN_LOG.md row.

    python src/v3/freeze.py
"""
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import compare as K  # noqa: E402
import dev_arms as A  # noqa: E402
import dump as D  # noqa: E402
import protocol as P  # noqa: E402

OUT = C.V3 / "frozen.json"
VERIFIER = C.ROOT / "paper_results" / "stage2_indep" / "s0" / "cls" / "best.pt"
CODE = ["src/v3/protocol.py", "src/v3/compare.py", "src/v3/score_sealed.py", "src/v3/dump.py",
        "src/common/two_stage_eval.py", "src/evaluation/phase3_eval.py", "src/analysis/twostage_repartition.py",
        "src/v3/gradcam.py", "src/v3/a1_gradcam.py", "src/v3/a3_fp_taxonomy.py", "src/v3/size_bins.py"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def track(m):
    return "T4" if m.endswith("_t4") or m.startswith("C_") else "PC"


def models():
    out = []
    for tr in K.TRACKS.values():
        out += [m for m in tr["base"] + tr["arm"] if m not in out]
    out += [m for p in K.HW_PAIRS for m in p if m not in out]
    return out


def main():
    assert not OUT.exists(), f"{OUT} exists: the freeze happens once"
    ms = models()
    missing = [m for m in ms if not A.available(m)]
    assert not missing, f"runs missing, cannot freeze: {missing}"
    rec = {"frozen_at": dt.datetime.now().isoformat(timespec="seconds"),
           "sealed_manifest_sha256": sha(C.V3 / "sealed_manifest.csv"),
           "code_sha256": {c: sha(C.ROOT / c) for c in CODE}, "models": {},
           "verifier_weights_sha256": sha(VERIFIER)}   # ladder row 3 crop verifier (stage2_indep s0)
    for m in ms:
        h = A.run_health(m)
        assert h["finished"], f"{m}: run not finished cleanly {h}"
        ck = D.choose_ckpt(m)
        w = D.run_dir(m) / "weights" / f"{ck}.pt"
        val = D.get(m, ck, "v2_valid")
        t = P.thr95(val)
        pv = P.point(val, t) if t is not None else None
        if t is not None:
            assert pv["recall"] >= 0.95
        rec["models"][m] = {"track": track(m), "ckpt": ck, "weights": str(w), "weights_sha256": sha(w),
                            "thr95": t, "val": pv, "health": h}
        print(m, ck, t, flush=True)
    OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    fh = sha(OUT)
    nr = [m for m, r in rec["models"].items() if r["thr95"] is None]
    row = (f"| {rec['frozen_at'][:10]} | **v3 Gate 2 / FREEZE** | `paper_results/v3/frozen.json` sha256 `{fh[:16]}`; "
           f"{len(ms)} models (PC: base s0-4, R s0-4, N s0-4, S s0-2, SP s0-2; T4: base s0-2, C s0-2, S s0-2, SP s0-2; HW: R s1-2 T4); "
           f"crop-verifier weights sha256 {rec['verifier_weights_sha256'][:16]}; thresholds "
           f"by the val rule{'; not reached: ' + ', '.join(nr) if nr else ''}; sealed manifest "
           f"{rec['sealed_manifest_sha256'][:16]}; scoring code hashed. No model/threshold changes after this. |\n")
    with open(C.ROOT / "RUN_LOG.md", "a", encoding="utf-8") as f:
        f.write(row)
    print("frozen", OUT, fh)


if __name__ == "__main__":
    main()
