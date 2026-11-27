# v3 dev scores (fixed rule: val box recall >= 0.95, no fallback)

FP/img / recall at each model's own v2-val threshold. v2 test is development-only (reused many times).

| model | ckpt | thr95 | val R | v2 test | v2 test nAUC | grass dev | SULAND-IID dev | SULAND-OOD dev | pooled dev (grass+SULAND) |
|---|---|---|---|---|---|---|---|---|---|
| base_s0 | last | 0.347 | 0.952 | 0.079 / 0.960 | 0.215 | 0.010 / - | 1.813 / 0.113 | 0.060 / 0.182 | 0.568 |
| base_s1 | last | 0.111 | 0.952 | 0.503 / 0.976 | 0.127 | 0.160 / - | 4.571 / 0.152 | 0.083 / 0.167 | 1.417 |
| base_s2 | last | 0.378 | 0.952 | 0.169 / 0.972 | 0.071 | 0.000 / - | 0.912 / 0.079 | 0.021 / 0.173 | 0.280 |
| base_s3 | last | 0.385 | 0.952 | 0.127 / 0.964 | 0.059 | 0.010 / - | 1.044 / 0.126 | 0.083 / 0.164 | 0.354 |
| base_s4 | last | 0.447 | 0.952 | 0.090 / 0.964 | 0.152 | 0.020 / - | 1.396 / 0.132 | 0.027 / 0.179 | 0.429 |
| R_s0 | best | 0.239 | 0.952 | 0.175 / 0.964 | None | 0.120 / - | 1.049 / 0.119 | 0.125 / 0.224 | 0.396 |
| hnbg_s0 (T4, ref.) | best | 0.256 | 0.952 | 0.164 / 0.964 | 0.103 | 0.250 / - | 3.027 / 0.252 | 0.253 / 0.218 | 1.070 |

## Operating-point trap: the same models at the OLD rule (target 0.97, silent fallback to 0.95)

| model | old conf (target reached) | v2 test FP/img / recall (old) | v2 test FP/img / recall (fixed rule) |
|---|---|---|---|
| base_s0 | 0.02 (0.97) | 1.751 / 0.976 | 0.079 / 0.960 |
| base_s1 | 0.005 (0.97) | 4.063 / 0.988 | 0.503 / 0.976 |
| base_s2 | 0.02 (0.97) | 2.333 / 0.988 | 0.169 / 0.972 |
| base_s3 | 0.045 (0.97) | 0.815 / 0.988 | 0.127 / 0.964 |
| base_s4 | 0.05 (0.97) | 0.794 / 0.976 | 0.090 / 0.964 |
| R_s0 | 0.235 (0.95) | 0.185 / 0.964 | 0.175 / 0.964 |
| hnbg_s0 | 0.045 (0.97) | 0.947 / 0.980 | 0.164 / 0.964 |

## Paired vs BASE s0 (per-image bootstrap, B = 2000)

| model | set | dFP/img [95% CI] | d recall [95% CI] |
|---|---|---|---|
| R_s0 | v2_test | +0.095 [+0.021, +0.175] | +0.004 [-0.009, +0.017] |
| R_s0 | grass_dev | +0.110 [+0.040, +0.190] | - |
| R_s0 | suland_iid_dev | -0.764 [-1.093, -0.456] | +0.007 [-0.038, +0.049] |
| R_s0 | suland_ood_dev | +0.065 [+0.024, +0.107] | +0.042 [+0.015, +0.070] |
| hnbg_s0 | v2_test | +0.085 [+0.011, +0.159] | +0.004 [-0.020, +0.035] |
| hnbg_s0 | grass_dev | +0.240 [+0.130, +0.360] | - |
| hnbg_s0 | suland_iid_dev | +1.214 [+0.857, +1.610] | +0.139 [+0.082, +0.196] |
| hnbg_s0 | suland_ood_dev | +0.193 [+0.131, +0.265] | +0.036 [+0.009, +0.061] |

## Two-stage (paper pipeline, seed 0; secondary)

rule-A verifier tau 0.1, protect pi 0.4, guard False; YOLO conf by the fixed rule 0.347 (val recall 0.952).

v2 test 0.074 / 0.960; grass dev 0.010 / -; SULAND-IID dev 1.698 / 0.113; SULAND-OOD dev 0.054 / 0.182. Old rule-A C on v2 test: FP/img 0.587, recall 0.968.

## Gate 1

pooled dev FP/img: R s0 0.396, BASE s0 0.568, BASE s0-4 range [0.280, 1.417] -> lower than BASE s0: True; inside range: True -> **PASS**
