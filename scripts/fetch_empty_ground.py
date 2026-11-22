#!/usr/bin/env python3
"""Fetch a mine-free test set of low-altitude drone RGB images from two CC BY 4.0 datasets.

  * RumexDrone Image Dataset (Agroscope 2026), grassland, ~12 m, nadir.
    Nasser, Schrag, Anken, Sax & Stoop (2026). Zenodo. doi:10.5281/zenodo.18662099. CC BY 4.0.
    Archive AGS_Multiple_Fields_Embeddings.tar.gz is streamed; every STRIDE-th tile is kept
    until N_RUMEX images are saved, then the stream is closed.
  * CoFly-WeedDB (Krestenitis et al., Data in Brief 2022), early-season cotton on bare soil,
    5 m, near-nadir. doi:10.5281/zenodo.6697343. CC BY 4.0.
    Only the needed members of the zip are read, with HTTP byte ranges.

Images are only decoded with Pillow and re-saved as 640-px (long side) JPEGs with empty label
files, into paper_results/empty_ground/<dataset>/{images,labels} (gitignored). A
provenance.json records licence, citation, URL and the source file of every image.

    python -I scripts/fetch_empty_ground.py rumex|cofly
"""
import io
import json
import os
import sys
import tarfile
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper_results", "empty_ground")
UA = {"User-Agent": "research-client"}
RUMEX = "https://zenodo.org/records/18662099/files/AGS_Multiple_Fields_Embeddings.tar.gz?download=1"
COFLY = "https://zenodo.org/records/6697343/files/CoFly-WeedDB.zip?download=1"
N_RUMEX, STRIDE_RUMEX, STRIDE_COFLY = 300, 2, 2


def save(img_bytes, dst_dir, name):
    from PIL import Image
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w, h = im.size
    s = 640.0 / max(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
    stem = os.path.splitext(name)[0]
    im.save(os.path.join(dst_dir, "images", stem + ".jpg"), quality=95)
    open(os.path.join(dst_dir, "labels", stem + ".txt"), "w").close()
    return [w, h]


def prep(name):
    d = os.path.join(OUT, name)
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    return d


def rumex():
    d = prep("rumex")
    prov = {"dataset": "RumexDrone Image Dataset", "licence": "CC BY 4.0", "doi": "10.5281/zenodo.18662099",
            "citation": "Nasser, H.-R., Schrag, F. D., Anken, T., Sax, M. & Stoop, R. L. (2026). RumexDrone Image "
                        "Dataset. Zenodo.", "url": RUMEX, "stride": STRIDE_RUMEX, "files": []}
    req = urllib.request.Request(RUMEX, headers=UA)
    k = 0
    with urllib.request.urlopen(req, timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".png") and "/images/" in m.name):
                continue
            k += 1
            if (k - 1) % STRIDE_RUMEX:
                continue
            base = os.path.basename(m.name)
            size = save(tf.extractfile(m).read(), d, base)
            prov["files"].append({"member": m.name, "orig_size": size})
            if len(prov["files"]) % 25 == 0:
                print("rumex", len(prov["files"]), flush=True)
            if len(prov["files"]) >= N_RUMEX:
                break
    json.dump(prov, open(os.path.join(d, "provenance.json"), "w"), indent=1)


class HttpRange(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        req = urllib.request.Request(self.url, headers={**UA, "Range": "bytes=%d-%d" % (self.pos, end)})
        for attempt in range(6):            # Zenodo drops long reads now and then
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except Exception:               # noqa: BLE001
                if attempt == 5:
                    raise
                import time
                time.sleep(5 * (attempt + 1))
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def cofly():
    d = prep("cofly")
    prov = {"dataset": "CoFly-WeedDB", "licence": "CC BY 4.0", "doi": "10.5281/zenodo.6697343",
            "citation": "Krestenitis, M. et al. (2022). CoFly-WeedDB: A UAV image dataset for weed detection and "
                        "species identification. Data in Brief, 108575.", "url": COFLY, "stride": STRIDE_COFLY,
            "files": []}
    z = zipfile.ZipFile(io.BufferedReader(HttpRange(COFLY), buffer_size=1 << 20))
    names = sorted(n for n in z.namelist() if "/images/" in n and n.lower().endswith(".png"))
    for i, n in enumerate(names):
        if i % STRIDE_COFLY:
            continue
        done = os.path.join(d, "images", os.path.splitext(os.path.basename(n))[0] + ".jpg")
        if os.path.exists(done):            # resume after an interrupted run
            from PIL import Image
            prov["files"].append({"member": n, "orig_size": None, "resumed": True})
            continue
        size = save(z.read(n), d, os.path.basename(n))
        prov["files"].append({"member": n, "orig_size": size})
        if len(prov["files"]) % 25 == 0:
            print("cofly", len(prov["files"]), flush=True)
    json.dump(prov, open(os.path.join(d, "provenance.json"), "w"), indent=1)


if __name__ == "__main__":
    {"rumex": rumex, "cofly": cofly}[sys.argv[1]]()
