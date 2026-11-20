#!/usr/bin/env python3
"""Warm, per-stage latency of the two-stage pipeline on the host.

Replaces the earlier end-to-end 'cost' number in twostage/*/test_report.json,
which timed model construction, weight loading and JPEG decoding together with
inference (phase5_pipeline.py build()), and so was not comparable with the warm
single-stage figure from phase3_eval.size_latency.

Protocol (same pattern as phase3_eval.size_latency):
  * images are decoded ONCE into memory before timing (no disk I/O inside timing);
  * 10 warm-up iterations, then REPS timed iterations; torch.cuda.synchronize()
    around every GPU call; medians and p95 reported;
  * stages timed separately:
      detect   - ultralytics YOLOv8s predict on an in-memory array
                 (letterbox + forward + NMS), imgsz 640, FP32;
      crops    - square-crop extraction + resize + normalisation (CPU);
      verify   - MobileNetV3-Large forward at batch 1/2/4/8, FP32;
  * the same verifier is also timed with onnxruntime on the CPU (the portable
    path AeroShield uses off-device).
Expected per-image two-stage cost = detect + crops(k) + verify(k), with k the mean
number of BORDERLINE proposals per image (only those are scored), taken from the
host replay (Aeroshield/results/host_replay_twostage/seed0_640.json).

This is a laptop measurement (RTX 4070 Laptop GPU / CPU). It is not, and must not
be reported as, a Jetson Nano measurement.

Output: paper_results/edge/twostage_latency_host.json
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "common"))
import mnv3_shared  # noqa: E402

DATA = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2\test\images")
YOLO_W = ROOT / "models/yolo_s_seed0/last.pt"
CLS_W = ROOT / "models/stage2_s0/best.pt"
CLS_ONNX = ROOT / "models/stage2_s0/verifier.onnx"
REPLAY = ROOT.parent / "Aeroshield/results/host_replay_twostage/seed0_640.json"
WARMUP, REPS, N_IMG = 10, 50, 20
BATCHES = (1, 2, 4, 8)


def stats(ms):
    return {"median_ms": float(statistics.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(np.mean(ms)), "n": len(ms)}


def timed(fn, sync):
    for _ in range(WARMUP):
        fn()
    out = []
    for _ in range(REPS):
        if sync:
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if sync:
            torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1000.0)
    return out


def gpu_load():
    """Utilisation, SM clock and other compute processes, from nvidia-smi (None if unavailable)."""
    import subprocess
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        util, clk, pwr = [x.strip() for x in q.stdout.strip().split(",")]
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        apps = [ln.strip() for ln in a.stdout.splitlines() if ln.strip() and str(os.getpid()) not in ln]
        return {"utilization_pct": float(util), "sm_clock_mhz": float(clk), "power_w": float(pwr),
                "other_compute_processes": apps}
    except Exception:
        return None


def main():
    import cv2
    from ultralytics import YOLO

    pre = gpu_load()
    if pre and (pre["utilization_pct"] > 10 or pre["other_compute_processes"]) and "--force" not in sys.argv:
        print("REFUSING: the GPU is busy before timing starts:", json.dumps(pre), file=sys.stderr)
        print("Close other GPU work (or pass --force to record a contended run) and re-run.", file=sys.stderr)
        sys.exit(3)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sync = dev == "cuda"
    names = sorted(os.listdir(DATA))[:N_IMG]
    imgs = [cv2.imread(str(DATA / n)) for n in names]

    yolo = YOLO(str(YOLO_W))
    det_ms = []
    for img in imgs:
        det_ms += timed(lambda: yolo.predict(img, imgsz=640, conf=0.02, device=dev, verbose=False), sync)[:5]
    # one representative image for a full-length series as well
    det_series = timed(lambda: yolo.predict(imgs[0], imgsz=640, conf=0.02, device=dev, verbose=False), sync)

    clf = mnv3_shared.build_mnv3_large(pretrained=False)
    clf.load_state_dict(torch.load(CLS_W, map_location=dev))
    clf.eval().to(dev)

    def crops_fn(k):
        img = imgs[0]
        h, w = img.shape[:2]
        boxes = [(w * 0.3, h * 0.3, w * 0.4, h * 0.4)] * k

        def run():
            cs = []
            for (x1, y1, x2, y2) in boxes:
                side = max(x2 - x1, y2 - y1) * 1.4
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
                c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
                cs.append(cv2.cvtColor(cv2.resize(img[b:d, a:c], (224, 224)), cv2.COLOR_BGR2RGB))
            x = torch.from_numpy(np.stack(cs)).permute(0, 3, 1, 2).contiguous()
            return mnv3_shared.preprocess_uint8(x)
        return run

    crops = {k: stats(timed(crops_fn(k), False)) for k in BATCHES}
    verify_gpu = {}
    for k in BATCHES:
        x = torch.randn(k, 3, 224, 224, device=dev)

        def run(x=x):
            with torch.no_grad():
                return torch.sigmoid(clf(x))
        verify_gpu[k] = stats(timed(run, sync))

    import onnxruntime as ort
    sess = ort.InferenceSession(str(CLS_ONNX), providers=["CPUExecutionProvider"])
    verify_cpu = {}
    for k in BATCHES:
        x = np.random.default_rng(0).standard_normal((k, 3, 224, 224)).astype(np.float32)
        verify_cpu[k] = stats(timed(lambda x=x: sess.run(None, {"crops": x}), False))

    k_mean = None
    if REPLAY.exists():
        k_mean = json.loads(REPLAY.read_text(encoding="utf-8"))["verifier_activity"]["crops_per_image_mean"]

    def interp(table, k):
        ks = sorted(table)
        return float(np.interp(k, ks, [table[x]["median_ms"] for x in ks]))

    det_med = stats(det_ms)["median_ms"]
    expected = None
    if k_mean is not None:
        expected = {"borderline_crops_per_image_mean": k_mean,
                    "detect_ms": det_med,
                    "crops_ms": interp(crops, max(1.0, k_mean)) if k_mean > 0 else 0.0,
                    "verify_gpu_ms": interp(verify_gpu, max(1.0, k_mean)) if k_mean > 0 else 0.0}
        expected["two_stage_total_ms"] = expected["detect_ms"] + expected["crops_ms"] + expected["verify_gpu_ms"]
        expected["overhead_vs_detect"] = expected["two_stage_total_ms"] / det_med
        expected["note"] = ("upper bound per image: crop and verifier cost interpolated at k = mean borderline "
                            "crops, applied as if every image had k crops (images with none pay nothing)")

    res = {
        "script": "src/evaluation/twostage_latency.py",
        "kind": "host measurement (laptop), NOT a Jetson Nano measurement",
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else platform.processor(),
        "torch": torch.__version__, "onnxruntime": ort.__version__,
        "protocol": {"warmup": WARMUP, "reps": REPS, "images": N_IMG, "precision": "FP32",
                     "detector_imgsz": 640, "in_memory_images": True},
        "detect_gpu": stats(det_ms), "detect_gpu_single_image_series": stats(det_series),
        "crops_cpu_by_k": {str(k): v for k, v in crops.items()},
        "verify_gpu_by_batch": {str(k): v for k, v in verify_gpu.items()},
        "verify_onnxruntime_cpu_by_batch": {str(k): v for k, v in verify_cpu.items()},
        "expected_per_image": expected,
        "gpu_load_before": pre, "gpu_load_after": gpu_load(),
        "contended": bool(pre and (pre["utilization_pct"] > 10 or pre["other_compute_processes"])),
        "params": {"detector_yolov8s": int(sum(p.numel() for p in yolo.model.parameters())),
                   "verifier_mnv3l": int(sum(p.numel() for p in clf.parameters()))},
    }
    out = ROOT / "paper_results/edge/twostage_latency_host.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
