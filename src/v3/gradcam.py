#!/usr/bin/env python3
"""A1 Grad-CAM for single-class YOLOv8 (FINAL_PLAN_2DAY §4; runs whatever the outcome).

Feature maps: the three Detect inputs (layers 15/18/21, strides 8/16/32). Method fixed on v2 VAL only
(2026-11-24, base s0, 30 images with all mines detected): HiResCAM, CAM = ReLU(sum_c g_c * A_c) element-wise,
puts 31.7x the area-uniform density inside the mine boxes (30/30 images > 1), against 2.1x (21/30) for
plain Grad-CAM (channel weights = spatial mean of the gradient), whose maps were diffuse speckle. Each layer
map is upsampled to 640x640 and normalised to sum 1; the three maps are averaged (layer 21 is all zero for
these small mines, which only rescales the average).
Targets (raw head output (1, 5, 8400) = cx, cy, w, h, sigmoid class score in input pixels):
  image  sum of class scores over anchors with score >= t (the operating threshold): what makes it fire
  box    sum of class scores over anchors whose centre lies inside the given box (works for misses too)
Number reported with every figure: in-box energy share = CAM mass inside the union of the given boxes.
Input: long side resized to 640, padded to 640x640 at the bottom/right (boxes scaled by the same factor).
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401

LAYERS = (15, 18, 21)


class YoloCAM:
    def __init__(self, weights, device="cpu"):
        from ultralytics import YOLO
        self.m = YOLO(str(weights)).model.to(device).float().eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.device = device
        self.acts = {}
        # the Detect head's inputs: (15, 18, 21) for YOLOv8s, (18, 21, 24, 27) for the P2 model (ladder row 2)
        self.layers = tuple(self.m.model[-1].f)
        for i in self.layers:
            self.m.model[i].register_forward_hook(lambda mod, inp, out, i=i: self.acts.__setitem__(i, out))

    def prep(self, path):
        im = Image.open(path).convert("RGB")
        s = 640 / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
        canvas = Image.new("RGB", (640, 640), (114, 114, 114))
        canvas.paste(im, (0, 0))
        x = torch.from_numpy(np.asarray(canvas, np.float32) / 255).permute(2, 0, 1)[None].to(self.device)
        return x, s, im.size

    def cam(self, path, mode="image", t=0.25, boxes=None, method="hires", layers=None):
        """Returns (cam 640x640 normalised to sum 1 over the image area, scale, (w, h) after resize)."""
        x, s, (w, h) = self.prep(path)
        x.requires_grad_(True)
        self.acts.clear()
        y = self.m(x)
        y = y[0] if isinstance(y, (list, tuple)) else y      # (1, 5, 8400)
        score, cxy = y[0, 4], y[0, :2]
        if mode == "image":
            sel = score >= t
        else:
            sel = torch.zeros_like(score, dtype=torch.bool)
            for b in boxes:                                   # boxes in ORIGINAL image pixels
                bx = [v * s for v in b]
                sel |= (cxy[0] >= bx[0]) & (cxy[0] <= bx[2]) & (cxy[1] >= bx[1]) & (cxy[1] <= bx[3])
        if not sel.any():
            return None, s, (w, h)
        target = score[sel].sum()
        acts = [self.acts[i] for i in (layers or self.layers)]
        grads = torch.autograd.grad(target, acts)
        maps = []
        for a, g in zip(acts, grads):
            wt = g.mean(dim=(2, 3), keepdim=True) if method == "gradcam" else g   # hires: element-wise grad x act
            c = F.relu((wt * a).sum(1, keepdim=True))
            c = F.interpolate(c, size=(640, 640), mode="bilinear", align_corners=False)[0, 0]
            c = c[:h, :w]                                     # drop the padding
            maps.append(c / c.sum() if c.sum() > 0 else c)
        cam = torch.stack(maps).mean(0).detach().cpu().numpy()
        return cam, s, (w, h)


def inbox_share(cam, boxes, s):
    """CAM mass inside the union of boxes (original pixels, scaled by s)."""
    if cam is None or cam.sum() <= 0:
        return None
    m = np.zeros_like(cam, bool)
    for b in boxes:
        x1, y1, x2, y2 = (int(round(v * s)) for v in b)
        m[max(0, y1):y2, max(0, x1):x2] = True
    return float(cam[m].sum() / cam.sum())


def overlay(path, cam, s, boxes=(), color=(255, 255, 0), out=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import cm as mcm
    from PIL import ImageDraw
    im = Image.open(path).convert("RGB")
    im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
    if cam is not None:
        c = cam / cam.max() if cam.max() > 0 else cam
        heat = Image.fromarray((mcm.jet(c)[..., :3] * 255).astype(np.uint8)).resize(im.size)
        im = Image.blend(im, heat, 0.45)
    d = ImageDraw.Draw(im)
    for b in boxes:
        d.rectangle([v * s for v in b], outline=color, width=2)
    if out:
        im.save(out, quality=90)
    return im


if __name__ == "__main__":  # smoke test on dev / val images only
    import json
    import dump as D
    m = "base_s0"
    ck = D.choose_ckpt(m)
    recs = D.get(m, ck, "v2_valid")
    t = json.loads((D.PRED / m / "ckpt.json").read_text())["candidates"][ck]["thr95"]
    yc = YoloCAM(D.run_dir(m) / "weights" / f"{ck}.pt")
    out = common.V3 / "audit_img"
    for r in recs[:3]:
        p = common.V2 / "valid" / "images" / r["name"]
        cam, s, _ = yc.cam(p, "image", t)
        print(r["name"], "gt", len(r["gt"]), "in-box share", inbox_share(cam, r["gt"], s),
              "box-area share", inbox_share(np.ones((640, 640)) / 640 ** 2, r["gt"], s) if cam is not None else None)
        overlay(p, cam, s, r["gt"], out=out / f"gradcam_smoke_{Path(r['name']).stem}.jpg")
