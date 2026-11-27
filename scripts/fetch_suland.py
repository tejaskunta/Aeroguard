#!/usr/bin/env python3
"""Fetch a frame subset of SULAND_v2 (CC BY 4.0; Lekhak et al. 2026, images from Vivoli et al. 2024).

Only the needed frames are read from the remote 16.7 GB zip (HTTP range requests). The official
sequence-level splits are kept. Frames are subsampled within each video (they are video frames):
frames with mines every STRIDE_POS-th, empty frames every STRIDE_NEG-th. Images are resized to 640 on
the long side (our corpus scale; SULAND mines are then median ~42 px vs ~26 px in our training set);
both classes (PFM-1, PMA-2) become class 0 "Landmine".

    python scripts/fetch_suland.py
Output: C:/Users/Delta/Downloads/ext_data/suland/sub/{train,valid,test_iid,test_ood}/{images,labels}
(outside the repo; untrusted download kept in its own folder) + manifest.csv there.
"""
import csv
import io
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_url
from PIL import Image
from remotezip import RemoteZip

EXT = Path(r"C:\Users\Delta\Downloads\ext_data\suland")
ANN = EXT / "ann" / "SULAND_v2"
OUT = EXT / "sub"
REPO = "SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset"
SPLITS = {  # out split: (annotation dir, zip image prefix, stride with mines, stride empty)
    "train": ("data-iid/train", "SULAND_images/data-iid/train/images", 8, 30),
    "valid": ("data-iid/val", "SULAND_images/data-iid/val/images", 8, 30),
    "test_iid": ("data-iid/test", "SULAND_images/data-iid/test/images", 4, 20),
    "test_ood": ("data-ood/val", "SULAND_images/data-ood/val/images", 6, 10),
}


def frame_no(stem):
    return int(re.findall(r"(\d+)$", stem)[0])


def plan():
    jobs = []
    for out, (ann, pref, sp, sn) in SPLITS.items():
        for vid in sorted((ANN / ann / "labels").iterdir()):
            labs = sorted(vid.glob("*.txt"), key=lambda p: frame_no(p.stem))
            pos = [p for p in labs if p.read_text().strip()]
            neg = [p for p in labs if not p.read_text().strip()]
            for p in pos[::sp] + neg[::sn]:
                jobs.append((out, vid.name, p))
    return jobs


def main():
    jobs = plan()
    print("frames to fetch:", len(jobs), {s: sum(j[0] == s for j in jobs) for s in SPLITS})
    url = hf_hub_url(REPO, "SULAND_images.zip", repo_type="dataset")
    with RemoteZip(url) as z:
        names = set(z.namelist())
    rows = []

    def fetch(job):
        out, vid, lab = job
        pref = SPLITS[out][1]
        cand = [f"{pref}/{vid}/{lab.stem}{e}" for e in (".jpg", ".png", ".JPG")]
        src = next((c for c in cand if c in names), None)
        if src is None:
            return None
        d = OUT / out
        name = f"suland_{vid}_{lab.stem}.jpg".replace(" ", "_")
        if not (d / "images" / name).exists():
            with RemoteZip(url) as z:  # one handle per thread
                img = Image.open(io.BytesIO(z.read(src))).convert("RGB")
            s = 640 / max(img.size)
            img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR).save(d / "images" / name, quality=92)
        lines = []
        for l in lab.read_text().split("\n"):
            v = l.split()
            if len(v) >= 5:
                lines.append("0 " + " ".join(v[1:5]))
        (d / "labels" / (name[:-4] + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        return {"split": out, "image": name, "video": vid, "source_file": src, "n_boxes": len(lines)}

    for s in SPLITS:
        (OUT / s / "images").mkdir(parents=True, exist_ok=True)
        (OUT / s / "labels").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(fetch, jobs)):
            if r:
                rows.append(r)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done", len(rows), {s: sum(r["split"] == s for r in rows) for s in SPLITS})


if __name__ == "__main__":
    main()
