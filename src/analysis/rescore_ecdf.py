#!/usr/bin/env python3
"""Rescale verifier scores to their percentile among the verifier's TRAINING-crop scores.

Rule A searches tau on a 0.01 grid. A verifier whose probabilities saturate near 0/1 (the DINOv2 MLP
head) has its useful thresholds below the first grid step, so tau collapses to 0. Mapping each score to
its empirical CDF over the training crops (both classes; fitted on training data only, monotone, so
ranking and every operating point are unchanged) spreads scores over [0, 1]. Applied identically to
both verifiers.

    python src/analysis/rescore_ecdf.py --cls <best.pt> --crops <crop dir> --src <raw_preds dir> --dst <dir>
Writes <dst>/raw_preds_{val,test}.json and <dst>/ecdf.json (the 1001 training-score quantiles, as logits).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "common"), str(ROOT / "src" / "training")]
import dino_shared  # noqa: E402
import mnv3_shared  # noqa: E402


def train_logits(cls_path: Path, crops: Path, cache: Path):
    if cache.exists():
        return np.array(json.load(open(cache))["train_logits"])
    ck = torch.load(cls_path, map_location="cpu")
    if dino_shared.is_dino_ckpt(ck):
        f = torch.load(cls_path.parent / "feats_train.pt")["f"]
        z = dino_shared.make_head(ck)((f - ck["mu"]) / ck["sd"]).detach().numpy()
    else:
        m = mnv3_shared.build_mnv3_large(pretrained=False)
        m.load_state_dict(ck)
        m.eval()
        paths = sorted((crops / "train" / "pos").glob("*.jpg")) + sorted((crops / "train" / "neg").glob("*.jpg"))
        out = []
        with torch.no_grad():
            for i in range(0, len(paths), 128):
                arr = np.stack([np.asarray(Image.open(p).convert("RGB").resize((224, 224))) for p in paths[i:i + 128]])
                x = mnv3_shared.preprocess_uint8(torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous())
                out.append(m(x).squeeze(1).numpy())
        z = np.concatenate(out)
    json.dump({"train_logits": z.tolist()}, open(cache, "w"))
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    cls = Path(a.cls)
    z = np.sort(train_logits(cls, Path(a.crops), cls.parent / "train_logits.json"))
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    q = np.quantile(z, np.linspace(0, 1, 1001))
    json.dump({"quantile_logits": q.tolist(), "n_train": int(len(z))}, open(dst / "ecdf.json", "w"))
    for f in ("raw_preds_val.json", "raw_preds_test.json"):
        R = json.load(open(Path(a.src) / f))
        for r in R:
            for d in r["dets"]:
                p = min(max(d["cls_p"], 1e-12), 1 - 1e-12)
                lg = np.log(p / (1 - p))
                d["cls_p_raw"] = d["cls_p"]
                d["cls_p"] = float(np.searchsorted(z, lg, side="right") / len(z))
        json.dump(R, open(dst / f, "w"))
    print("ok", dst)


if __name__ == "__main__":
    main()
