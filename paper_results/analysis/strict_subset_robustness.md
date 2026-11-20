# Two-stage result on a strict near-duplicate-free test subset

Excluded 72 of 189 test images (exclude test images with top-1 train MSE<=900.0 or cosine>=0.95 or actionable). Rule-A configs frozen; nothing re-chosen.

| seed | images | B P/R/FP | C P/R/FP | dFP/img C-B [95% CI] | dP C-B [95% CI] |
|---|---|---|---|---|---|
| 0 | 117 | 0.602/0.977/0.718 | 0.726/0.977/0.410 | -0.304 [-0.701, +0.000] | +0.112 [+0.000, +0.183] |
| 1 | 117 | 0.621/0.985/0.667 | 0.794/0.977/0.282 | -0.386 [-0.821, -0.120] | +0.162 [+0.086, +0.209] |
| 2 | 117 | 0.901/0.977/0.120 | 0.948/0.977/0.060 | -0.060 [-0.154, +0.000] | +0.044 [+0.000, +0.089] |
| 3 | 117 | 0.734/0.977/0.393 | 0.864/0.977/0.171 | -0.221 [-0.376, -0.103] | +0.128 [+0.070, +0.205] |
| 4 | 117 | 0.809/0.977/0.256 | 0.941/0.977/0.068 | -0.189 [-0.325, -0.085] | +0.130 [+0.072, +0.183] |

FP/img reduction CI excludes zero at 3/5 seeds.
