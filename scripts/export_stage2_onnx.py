#!/usr/bin/env python3
"""Export the stage-2 MobileNetV3-Large crop verifier to ONNX and check parity.

    .venv/Scripts/python scripts/export_stage2_onnx.py \
        --weights models/stage2_s0/best.pt --out models/stage2_s0/verifier.onnx

The graph takes ImageNet-normalised float32 crops (N, 3, 224, 224) with a dynamic
batch axis and returns the raw logit (N, 1); the caller applies the sigmoid. That
mirrors mnv3_shared exactly: preprocess_uint8 runs outside the graph (on the
Jetson in numpy), MineClassifier inside it.

opset 12 is the ceiling for TensorRT 8.2 / JetPack 4.6 (the AeroShield Nano).
TensorRT engines are NOT built here: an engine is compiled for one GPU
architecture and must be built on the device itself (Aeroshield/jetson/build_engine.sh).

Parity: the same random crops go through PyTorch and onnxruntime (CPU); the max
absolute difference of the sigmoid outputs is written next to the ONNX file
together with its SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "common"))
import mnv3_shared  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(ROOT / "models/stage2_s0/best.pt"))
    ap.add_argument("--out", default=str(ROOT / "models/stage2_s0/verifier.onnx"))
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--n-check", type=int, default=64, help="random crops for the parity check")
    args = ap.parse_args()

    w, out = Path(args.weights), Path(args.out)
    model = mnv3_shared.build_mnv3_large(pretrained=False)
    model.load_state_dict(torch.load(w, map_location="cpu"))
    model.eval()

    dummy = torch.zeros(1, 3, args.size, args.size)
    torch.onnx.export(model, dummy, str(out), opset_version=args.opset,
                      input_names=["crops"], output_names=["logit"],
                      dynamic_axes={"crops": {0: "batch"}, "logit": {0: "batch"}},
                      do_constant_folding=True)

    import onnxruntime as ort
    rng = np.random.default_rng(0)
    u8 = torch.from_numpy(rng.integers(0, 256, (args.n_check, 3, args.size, args.size), dtype=np.uint8))
    x = mnv3_shared.preprocess_uint8(u8)
    with torch.no_grad():
        p_torch = torch.sigmoid(model(x)).numpy().reshape(-1)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    p_onnx = 1 / (1 + np.exp(-sess.run(None, {"crops": x.numpy()})[0].reshape(-1)))
    max_abs = float(np.max(np.abs(p_torch - p_onnx)))

    report = {
        "weights": str(w.relative_to(ROOT)).replace("\\", "/") if w.is_relative_to(ROOT) else str(w),
        "weights_sha256": sha256(w),
        "onnx": str(out.relative_to(ROOT)).replace("\\", "/") if out.is_relative_to(ROOT) else str(out),
        "onnx_sha256": sha256(out),
        "opset": args.opset, "input": [None, 3, args.size, args.size],
        "output": "logit (apply sigmoid)",
        "preprocess": "RGB uint8 -> /255 -> ImageNet mean/std (mnv3_shared.preprocess_uint8)",
        "parity_n_crops": args.n_check,
        "parity_max_abs_sigmoid_diff": max_abs,
        "onnxruntime": ort.__version__, "torch": torch.__version__,
    }
    rp = out.with_suffix(".export.json")
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if max_abs < 1e-3 else 2


if __name__ == "__main__":
    sys.exit(main())
