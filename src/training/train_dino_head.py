#!/usr/bin/env python3
"""Train a DINOv2 crop verifier: frozen ViT-S/14 features + an L2-regularised logistic head.

Same crop folders as phase5_train_stage2.py ({train,valid}/{pos,neg}/*.jpg). Fixed recipe, no
selection on validation (selection-free, like --select last): features standardised on train,
class-balanced logistic loss, L2 weight --l2, full-batch L-BFGS. Validation AUC is reported only.

    python src/training/train_dino_head.py --crops paper_results/stage2/crops --out paper_results/stage2_dino/s0/cls
Outputs: best.pt (dict, see src/common/dino_shared.py), summary.json, feats_{train,valid}.pt (cache).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
import dino_shared  # noqa: E402
import mnv3_shared  # noqa: E402  (same ImageNet preprocessing)


def load_split(crops: Path, split: str, exclude=()):
    paths, ys = [], []
    for lab, y in (("pos", 1), ("neg", 0)):
        for p in sorted((crops / split / lab).glob("*.jpg")):
            if any(f"__{e}" in p.stem for e in exclude):
                continue
            paths.append(p); ys.append(y)
    return paths, np.array(ys, dtype=np.float32)


def extract(backbone, paths, device, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        arr = np.stack([np.asarray(Image.open(p).convert("RGB").resize((224, 224))) for p in paths[i:i + bs]])
        x = mnv3_shared.preprocess_uint8(torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()).to(device)
        out.append(dino_shared.features(backbone, x).float().cpu())
        if (i // bs) % 50 == 0:
            print(f"  feats {i + len(arr)}/{len(paths)}", flush=True)
    return torch.cat(out)


def auc(score, y):
    order = np.argsort(score)
    r = np.empty(len(score)); r[order] = np.arange(1, len(score) + 1)
    pos = y == 1
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--head", choices=("linear", "mlp"), default="linear")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--extra-neg", default="", help="extra negative crop folder(s), comma-separated")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    crops, out = Path(a.crops), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bb = None
    feats = {}
    for split in ("train", "valid"):
        cache = out / f"feats_{split}.pt"
        paths, y = load_split(crops, split)
        if split == "train" and a.extra_neg:
            for d in a.extra_neg.split(","):
                ex = sorted(Path(d).glob("*.jpg"))
                paths += ex; y = np.concatenate([y, np.zeros(len(ex), np.float32)])
        if cache.exists() and torch.load(cache)["n"] == len(paths):
            f = torch.load(cache)["f"]
        else:
            if bb is None:
                bb = dino_shared.build_backbone().to(a.device)
            t = time.time()
            f = extract(bb, paths, a.device)
            print(f"{split}: {len(paths)} crops in {(time.time() - t) / 60:.1f} min", flush=True)
            torch.save({"n": len(paths), "f": f}, cache)
        feats[split] = (f, torch.from_numpy(y))
    ftr, ytr = feats["train"]
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    xtr = (ftr - mu) / sd
    pw = (ytr == 0).sum() / (ytr == 1).sum()  # class balance
    w = torch.zeros(xtr.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn="strong_wolfe")
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)

    def closure():
        opt.zero_grad()
        loss = lossf(xtr @ w + b, ytr) + a.l2 * (w ** 2).sum()
        loss.backward()
        return loss
    ckpt = {"type": "dino_lr", "backbone": dino_shared.BACKBONE, "mu": mu, "sd": sd, "head": a.head}
    if a.head == "linear":
        opt.step(closure)
        ckpt.update({"w": w.detach(), "b": float(b.item())})
    else:  # fixed recipe: 768 -> 256 -> 1, dropout 0.2, AdamW 1e-3, wd 1e-2, 40 epochs, batch 256
        mlp = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(xtr.shape[1], 256), torch.nn.GELU(),
                                  torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))
        o = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
        g = torch.Generator().manual_seed(0)
        for _ in range(40):
            for idx in torch.randperm(len(ytr), generator=g).split(256):
                o.zero_grad()
                lossf(mlp(xtr[idx]).squeeze(1), ytr[idx]).backward()
                o.step()
        mlp.eval()
        ckpt["mlp"] = {k: v.detach() for k, v in mlp.state_dict().items()}
    head = dino_shared.make_head(ckpt)
    fva, yva = feats["valid"]
    with torch.no_grad():
        sva = torch.sigmoid(head((fva - mu) / sd)).numpy()
        str_ = torch.sigmoid(head(xtr)).numpy()
    yv = yva.numpy()
    pred = sva >= 0.5
    tp, fp, fn = (pred & (yv == 1)).sum(), (pred & (yv == 0)).sum(), (~pred & (yv == 1)).sum()
    torch.save(ckpt, out / "best.pt")
    summ = {"crops": str(crops), "head": a.head, "l2": a.l2, "n_train": int(len(ytr)), "n_pos_train": int(ytr.sum()),
            "n_valid": int(len(yv)), "val_auc": auc(sva, yv), "train_auc": auc(str_, ytr.numpy()),
            "val_precision_at_0.5": float(tp / max(tp + fp, 1)), "val_recall_at_0.5": float(tp / max(tp + fn, 1)),
            "extra_neg": a.extra_neg}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
