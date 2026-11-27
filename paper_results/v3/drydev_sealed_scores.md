# DRY RUN ON DEV HALVES (code test, not results)

Images: grass 100, SULAND-IID 182 (151 mines), SULAND-OOD 336 (335 mines). FP/img / recall at each model's frozen val threshold. * = this (model, set) was seen in round 2 (previously viewed).

| model | track | thr95 | grass FP PC → T4 | SULAND-IID | SULAND-OOD | nAUC IID | nAUC OOD |
|---|---|---|---|---|---|---|---|
| base_s0 | PC | 0.347 | 0.010* | 1.813 / 0.113* | 0.060 / 0.182* | n.r. | n.r. |
| base_s1 | PC | 0.111 | 0.160 | 4.571 / 0.152* | 0.083 / 0.167* | n.r. | n.r. |
| base_s2 | PC | 0.378 | 0.000 | 0.912 / 0.079* | 0.021 / 0.173* | n.r. | n.r. |
| base_s3 | PC | 0.385 | 0.010 | 1.044 / 0.126 | 0.083 / 0.164 | n.r. | n.r. |
| base_s4 | PC | 0.447 | 0.020 | 1.396 / 0.132 | 0.027 / 0.179 | n.r. | n.r. |
| R_s0 | PC | 0.239 | 0.120* | 1.049 / 0.119 | 0.125 / 0.224 | n.r. | n.r. |
| R_s1 | PC | 0.184 | 0.050 | 1.516 / 0.192 | 0.077 / 0.188 | n.r. | n.r. |
| R_s2 | PC | 0.286 | 0.160 | 2.154 / 0.126 | 0.098 / 0.185 | n.r. | n.r. |
| R_s3 | PC | 0.043 | 0.220 | 7.027 / 0.245 | 0.289 / 0.239 | n.r. | n.r. |
| R_s4 | PC | 0.062 | 0.250 | 7.786 / 0.219 | 0.217 / 0.203 | n.r. | n.r. |
| base_s0_t4 | T4 | 0.086 | 0.300 | 4.396 / 0.212 | 0.435 / 0.236 | n.r. | n.r. |
| base_s1_t4 | T4 | 0.264 | 0.140 | 2.220 / 0.132 | 0.226 / 0.209 | n.r. | n.r. |
| base_s2_t4 | T4 | 0.15 | 0.180 | 3.011 / 0.245 | 0.196 / 0.200 | n.r. | n.r. |
| C_s0 | T4 | 0.036 | 0.600 | 1.247 / 0.066 | 0.866 / 0.125 | n.r. | n.r. |
| C_s1 | T4 | 0.067 | 0.320 | 0.478 / 0.166 | 0.381 / 0.125 | n.r. | n.r. |
| C_s2 | T4 | 0.191 | 0.120 | 0.280 / 0.139 | 0.214 / 0.090 | n.r. | n.r. |
| R_s1_t4 | T4 | 0.273 | 0.050 | 2.484 / 0.113 | 0.110 / 0.209 | n.r. | n.r. |
| R_s2_t4 | T4 | 0.136 | 0.230 | 3.951 / 0.199 | 0.312 / 0.221 | n.r. | n.r. |

## Primary tests

| arm | set | seeds | across-seed difference [95% t-CI] | guard | verdict |
|---|---|---|---|---|---|
| R | grass | 5 | d FP/img +0.120 [-0.050, +0.290] | pooled SULAND d recall +0.042 [+0.009, +0.076] | **no win** |
| C | suland_ood | 3 | d recall -0.101 [-0.140, -0.063] | arm FP 0.487 vs 1.10 x 0.286 | **no win** |
| R (s1-4 only, never viewed) | grass | 4 | d FP/img +0.122 [-0.129, +0.374] | pooled SULAND d recall +0.045 [-0.003, +0.093] | **no win** |

## Improvement ladder (mean over seeds 0-2; FP/img / recall at each model's frozen threshold)

| track | row | models | grass FP | SULAND-IID | SULAND-OOD |
|---|---|---|---|---|---|
| PC | row 0: base YOLOv8s | 3 | 0.057 | 2.432 / 0.115 | 0.055 / 0.174 |
| T4 | row 0: base YOLOv8s | 3 | 0.207 | 3.209 / 0.196 | 0.286 / 0.215 |

## Row 3 (secondary): crop verifier, seed 0

| model | tau / pi | thr95 with / without | set | with verifier | without | d FP/img [95% CI] | d recall [95% CI] |
|---|---|---|---|---|---|---|---|
| base_s0 | 0.1 / 0.4 | 0.347 / 0.347 | grass | 0.010 | 0.010 | +0.000 [+0.000, +0.000] | - |
| base_s0 | 0.1 / 0.4 | 0.347 / 0.347 | suland_iid | 1.698 / 0.113 | 1.813 / 0.113 | -0.115 [-0.176, -0.066] | +0.000 [+0.000, +0.000] |
| base_s0 | 0.1 / 0.4 | 0.347 / 0.347 | suland_ood | 0.054 / 0.182 | 0.060 / 0.182 | -0.006 [-0.015, +0.000] | +0.000 [+0.000, +0.000] |

## All 6 arm x set comparisons of the primary track (Holm across 6)

| comparison | metric | d [95% t-CI] | p | p (Holm) | primary |
|---|---|---|---|---|---|
| R vs base, grass | fp_per_image | +0.120 [-0.050, +0.290] | 0.1212 | 0.4850 | yes |
| R vs base, suland_iid | fp_per_image | +1.959 [-3.194, +7.113] | 0.3507 | 0.9335 |  |
| R vs base, suland_ood | fp_per_image | +0.107 [-0.005, +0.218] | 0.0562 | 0.2809 |  |
| C vs base, grass | fp_per_image | +0.140 [-0.315, +0.595] | 0.3169 | 0.9335 |  |
| C vs base, suland_iid | recall | -0.073 [-0.306, +0.160] | 0.3112 | 0.9335 |  |
| C vs base, suland_ood | recall | -0.101 [-0.140, -0.063] | 0.0077 | 0.0462 | yes |

## Per-seed paired bootstraps (image-level, B = 2000)

| arm | base | set | d FP/img [95% CI] | d recall [95% CI] |
|---|---|---|---|---|
| R_s0 | base_s0 | grass | +0.110 [+0.040, +0.190] | - |
| R_s1 | base_s1 | grass | -0.110 [-0.230, +0.000] | - |
| R_s2 | base_s2 | grass | +0.160 [+0.060, +0.270] | - |
| R_s3 | base_s3 | grass | +0.210 [+0.110, +0.320] | - |
| R_s4 | base_s4 | grass | +0.230 [+0.110, +0.360] | - |
| R_s0 | base_s0 | suland_iid | -0.764 [-1.093, -0.456] | +0.007 [-0.038, +0.049] |
| R_s1 | base_s1 | suland_iid | -3.055 [-3.758, -2.390] | +0.040 [+0.007, +0.077] |
| R_s2 | base_s2 | suland_iid | +1.242 [+0.923, +1.599] | +0.046 [+0.007, +0.092] |
| R_s3 | base_s3 | suland_iid | +5.984 [+4.764, +7.253] | +0.119 [+0.071, +0.174] |
| R_s4 | base_s4 | suland_iid | +6.390 [+5.198, +7.621] | +0.086 [+0.028, +0.142] |
| R_s0 | base_s0 | suland_ood | +0.065 [+0.024, +0.107] | +0.042 [+0.015, +0.070] |
| R_s1 | base_s1 | suland_ood | -0.006 [-0.045, +0.030] | +0.021 [+0.000, +0.040] |
| R_s2 | base_s2 | suland_ood | +0.077 [+0.042, +0.116] | +0.012 [-0.009, +0.033] |
| R_s3 | base_s3 | suland_ood | +0.205 [+0.140, +0.274] | +0.075 [+0.045, +0.104] |
| R_s4 | base_s4 | suland_ood | +0.190 [+0.134, +0.247] | +0.024 [+0.000, +0.048] |
| C_s0 | base_s0_t4 | grass | +0.300 [+0.100, +0.490] | - |
| C_s1 | base_s1_t4 | grass | +0.180 [+0.080, +0.290] | - |
| C_s2 | base_s2_t4 | grass | -0.060 [-0.180, +0.060] | - |
| C_s0 | base_s0_t4 | suland_iid | -3.148 [-3.989, -2.352] | -0.146 [-0.201, -0.086] |
| C_s1 | base_s1_t4 | suland_iid | -1.742 [-2.220, -1.297] | +0.033 [-0.014, +0.084] |
| C_s2 | base_s2_t4 | suland_iid | -2.731 [-3.335, -2.143] | -0.106 [-0.159, -0.057] |
| C_s0 | base_s0_t4 | suland_ood | +0.432 [+0.307, +0.565] | -0.110 [-0.148, -0.077] |
| C_s1 | base_s1_t4 | suland_ood | +0.155 [+0.077, +0.232] | -0.084 [-0.117, -0.053] |
| C_s2 | base_s2_t4 | suland_ood | +0.018 [-0.042, +0.083] | -0.110 [-0.149, -0.077] |

## Hardware appendix: same seed, PC vs T4

| pair | grass FP PC → T4 | SULAND-IID PC → T4 | SULAND-OOD PC → T4 |
|---|---|---|---|
| base_s0 vs base_s0_t4 | 0.010 → 0.300 | 1.813 / 0.113 → 4.396 / 0.212 | 0.060 / 0.182 → 0.435 / 0.236 |
| base_s1 vs base_s1_t4 | 0.160 → 0.140 | 4.571 / 0.152 → 2.220 / 0.132 | 0.083 / 0.167 → 0.226 / 0.209 |
| base_s2 vs base_s2_t4 | 0.000 → 0.180 | 0.912 / 0.079 → 3.011 / 0.245 | 0.021 / 0.173 → 0.196 / 0.200 |
| R_s1 vs R_s1_t4 | 0.050 → 0.050 | 1.516 / 0.192 → 2.484 / 0.113 | 0.077 / 0.188 → 0.110 / 0.209 |
| R_s2 vs R_s2_t4 | 0.160 → 0.230 | 2.154 / 0.126 → 3.951 / 0.199 | 0.098 / 0.185 → 0.312 / 0.221 |
