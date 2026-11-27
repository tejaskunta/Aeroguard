# S-matched crop verifier V_S on S (DEV halves (selection only; not a test result))

d = (S + V_S) - S, same detector, same images; mean over seeds 0-2, seed-stratified paired bootstrap (B = 2000). Rules: RUN_LOG v3 amendment 3.

## V1 (ratio 1)

| set | d FP/img [95% CI] | d recall [95% CI] | per-seed d FP | per-seed d recall | across-seed d FP [t-CI] |
|---|---|---|---|---|---|
| suland_pooled | -0.006 [-0.017, +0.004] | +0.001 [-0.003, +0.006] | +0.000, -0.021, +0.002 | -0.002, +0.008, -0.002 | -0.006 [-0.038, +0.025] |
| suland_iid | -0.004 [-0.027, +0.020] | -0.002 [-0.013, +0.007] | +0.005, -0.011, -0.005 | +0.000, +0.013, -0.020 | -0.004 [-0.025, +0.017] |
| suland_ood | -0.008 [-0.018, +0.002] | +0.003 [-0.001, +0.008] | -0.003, -0.027, +0.006 | -0.003, +0.006, +0.006 | -0.008 [-0.050, +0.034] |
| grass | +0.007 [-0.010, +0.023] | - | +0.000, +0.000, +0.020 | - | +0.007 [-0.022, +0.035] |

Guards: suland_iid_recall_point ok, suland_iid_recall_ci ok, suland_iid_seed_floor ok, suland_ood_recall_point ok, suland_ood_recall_ci ok, suland_ood_seed_floor ok, grass_fp ok
Primary (pooled SULAND d FP CI upper < 0 and all guards): **no win**

| seed | c0 | pi | tau | guard (verifier off) | thr95 S+V_S | VALC FP stage1 -> two-stage | VALC recall stage1 -> two-stage |
|---|---|---|---|---|---|---|---|
| 0 | 0.01 | 0.4 | 0.13 | False | 0.201 | 4.313 -> 1.921 | 0.929 -> 0.925 |
| 1 | 0.02 | 0.6 | 0.08 | False | 0.085 | 2.360 -> 1.433 | 0.929 -> 0.925 |
| 2 | 0.01 | 0.4 | 0.03 | False | 0.055 | 4.225 -> 2.582 | 0.931 -> 0.927 |

## V2 (ratio 3)

| set | d FP/img [95% CI] | d recall [95% CI] | per-seed d FP | per-seed d recall | across-seed d FP [t-CI] |
|---|---|---|---|---|---|
| suland_pooled | -0.025 [-0.037, -0.014] | +0.000 [-0.003, +0.003] | -0.015, -0.037, -0.023 | -0.002, +0.002, +0.000 | -0.025 [-0.052, +0.002] |
| suland_iid | -0.029 [-0.057, -0.004] | -0.002 [-0.007, +0.000] | -0.011, -0.038, -0.038 | +0.000, +0.000, -0.007 | -0.029 [-0.069, +0.010] |
| suland_ood | -0.023 [-0.035, -0.011] | +0.001 [-0.003, +0.006] | -0.018, -0.036, -0.015 | -0.003, +0.003, +0.003 | -0.023 [-0.051, +0.005] |
| grass | -0.023 [-0.050, +0.000] | - | +0.000, -0.020, -0.050 | - | -0.023 [-0.086, +0.039] |

Guards: suland_iid_recall_point ok, suland_iid_recall_ci ok, suland_iid_seed_floor ok, suland_ood_recall_point ok, suland_ood_recall_ci ok, suland_ood_seed_floor ok, grass_fp ok
Primary (pooled SULAND d FP CI upper < 0 and all guards): **WIN**

| seed | c0 | pi | tau | guard (verifier off) | thr95 S+V_S | VALC FP stage1 -> two-stage | VALC recall stage1 -> two-stage |
|---|---|---|---|---|---|---|---|
| 0 | 0.01 | 0.6 | 0.02 | False | 0.221 | 4.313 -> 2.152 | 0.929 -> 0.925 |
| 1 | 0.02 | none | 0.01 | False | 0.102 | 2.360 -> 1.500 | 0.929 -> 0.925 |
| 2 | 0.01 | 0.8 | 0.01 | False | 0.055 | 4.225 -> 2.813 | 0.931 -> 0.927 |

Chosen variant (dev rule): **V2**; stop rule fired: **False**

