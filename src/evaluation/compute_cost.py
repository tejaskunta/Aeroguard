#!/usr/bin/env python3
"""Hardware-independent compute cost of the two-stage pipeline.

FLOPs (2 x multiply-accumulate, torch.utils.flop_counter) of one forward pass of
the YOLOv8s detector (640x640 and the Jetson's 512x288) and of the MobileNetV3-Large
verifier on one 224x224 crop. The verifier only scores BORDERLINE proposals, so its
per-image cost is FLOPs(crop) x mean borderline crops per image, measured by the
AeroShield host replay at each resolution.

Output: paper_results/edge/compute_cost.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
import mnv3_shared  # noqa: E402

REPLAY = ROOT.parent / "Aeroshield/results/host_replay_twostage"


def flops(model, shape):
    with torch.no_grad(), FlopCounterMode(display=False) as f:
        model(torch.zeros(*shape))
    return f.get_total_flops()


def main():
    from ultralytics import YOLO

    clf = mnv3_shared.build_mnv3_large(pretrained=False).eval()
    det = YOLO(str(ROOT / "models/yolo_s_seed0/last.pt")).model.float().eval()
    v = flops(clf, (1, 3, 224, 224))
    res = {"script": "src/evaluation/compute_cost.py", "convention": "FLOPs = 2 x MACs",
           "verifier_gflops_per_crop": v / 1e9,
           "verifier_params": sum(p.numel() for p in clf.parameters()),
           "detector_params": sum(p.numel() for p in det.parameters()), "configs": {}}
    for tag, shape, rp in (("640", (1, 3, 640, 640), "seed0_640.json"),
                           ("512x288", (1, 3, 288, 512), "seed0_512x288.json")):
        d = flops(det, shape)
        k = json.loads((REPLAY / rp).read_text(encoding="utf-8"))["verifier_activity"]["crops_per_image_mean"]
        res["configs"][tag] = {"detector_gflops": d / 1e9, "borderline_crops_per_image": k,
                               "verifier_gflops_per_image": k * v / 1e9,
                               "verifier_share_of_detector": k * v / d}
    out = ROOT / "paper_results/edge/compute_cost.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
