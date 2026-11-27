"""Shared paths, set loaders and image-similarity helpers for the v3 run (FINAL_PLAN_2DAY)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "common"), str(ROOT / "src" / "analysis"), str(ROOT / "scripts")]

V2 = Path(r"C:\Users\Delta\Downloads\Landmine_project\Datasets\landmine_combined_v2")
SULAND = Path(r"C:\Users\Delta\Downloads\ext_data\suland\sub")
SULAND_ANN = Path(r"C:\Users\Delta\Downloads\ext_data\suland\ann\SULAND_v2")
EG = ROOT / "paper_results" / "empty_ground"
V3 = ROOT / "paper_results" / "v3"
EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def images(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in EXTS)


def v2_set(split):
    return V2 / split / "images", V2 / split / "labels"


def suland_set(split):
    return SULAND / split / "images", SULAND / split / "labels"


def grass_set(ds):
    return EG / ds / "images", EG / ds / "labels"


def grass_halves():
    """{ds: (A names, B names)} exactly as used before (src/analysis/domain_negatives.py::halves)."""
    from domain_negatives import halves
    return {ds: halves(ds) for ds in ("rumex", "cofly")}


def read_labels(p):
    """List of token lists; [] for a missing or empty file."""
    p = Path(p)
    if not p.exists():
        return None
    return [l.split() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def phash(path):
    from phase1_audit import phash64
    with Image.open(path) as im:
        return phash64(im.convert("RGB"))


def small(path, n=32):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((n, n), Image.BILINEAR), dtype=np.float32)


def hamming_matrix(a, b):
    """Pairwise Hamming distance between two lists of 64-bit ints."""
    A = np.array(a, dtype=np.uint64)[:, None]
    B = np.array(b, dtype=np.uint64)[None, :]
    x = A ^ B
    cnt = np.zeros(x.shape, dtype=np.int64)
    for s in range(64):
        cnt += ((x >> np.uint64(s)) & np.uint64(1)).astype(np.int64)
    return cnt


def nearest_mse(qa, ref, chunk=256):
    """For each query 32x32 thumbnail, (min MSE, argmin) against the reference stack."""
    R = np.stack(ref).reshape(len(ref), -1).astype(np.float64)
    rn = (R ** 2).sum(1)
    out = []
    for i in range(0, len(qa), chunk):
        Q = np.stack(qa[i:i + chunk]).reshape(len(qa[i:i + chunk]), -1).astype(np.float64)
        m = np.maximum((Q ** 2).sum(1)[:, None] + rn[None] - 2 * Q @ R.T, 0) / R.shape[1]
        out += list(zip(m.min(1).tolist(), m.argmin(1).tolist()))
    return out
