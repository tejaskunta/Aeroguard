# S-matched crop verifier V_S on S (SEALED halves: the one disclosed second pass (RUN_LOG amendment 3))

d = (S + V_S) - S, same detector, same images; mean over seeds 0-2, seed-stratified paired bootstrap (B = 2000). Rules: RUN_LOG v3 amendment 3.

## V2 (ratio 3)

| set | d FP/img [95% CI] | d recall [95% CI] | per-seed d FP | per-seed d recall | across-seed d FP [t-CI] |
|---|---|---|---|---|---|
| suland_pooled | -0.001 [-0.010, +0.009] | +0.005 [-0.000, +0.010] | -0.004, +0.011, -0.009 | +0.000, +0.005, +0.009 | -0.001 [-0.026, +0.024] |
| suland_iid | +0.005 [-0.014, +0.024] | -0.003 [-0.009, +0.000] | -0.005, +0.019, +0.000 | +0.000, +0.000, -0.009 | +0.005 [-0.027, +0.036] |
| suland_ood | -0.004 [-0.014, +0.007] | +0.008 [+0.001, +0.015] | -0.003, +0.006, -0.014 | +0.000, +0.006, +0.016 | -0.004 [-0.028, +0.021] |
| grass | -0.050 [-0.082, -0.022] | - | -0.028, -0.066, -0.057 | - | -0.050 [-0.099, -0.002] |

Guards: suland_iid_recall_point ok, suland_iid_recall_ci ok, suland_iid_seed_floor ok, suland_ood_recall_point ok, suland_ood_recall_ci ok, suland_ood_seed_floor ok, grass_fp ok
Primary (pooled SULAND d FP CI upper < 0 and all guards): **no win**

## Per-seed points (FP/img / recall)

| model | set | S | S + V_S |
|---|---|---|---|
| S_s0 | grass | 0.057 | 0.028 |
| S_s0 | suland_iid | 0.024 / 0.687 | 0.019 / 0.687 |
| S_s0 | suland_ood | 0.065 / 0.503 | 0.062 / 0.503 |
| S_s1 | grass | 0.217 | 0.151 |
| S_s1 | suland_iid | 0.176 / 0.696 | 0.195 / 0.696 |
| S_s1 | suland_ood | 0.121 / 0.526 | 0.127 / 0.532 |
| S_s2 | grass | 0.255 | 0.198 |
| S_s2 | suland_iid | 0.124 / 0.765 | 0.124 / 0.757 |
| S_s2 | suland_ood | 0.090 / 0.516 | 0.076 / 0.532 |

Ladder OOD false-alarm guard: S+V_S mean OOD FP 0.088 vs 1.10 x base 0.061 -> FAIL

