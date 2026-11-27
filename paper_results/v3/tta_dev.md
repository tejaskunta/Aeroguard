# TTA on the dev halves (exploratory; sealed untouched)

Ultralytics augment=True defaults; per-seed points then TTA - plain across seeds 0-2 (95% t-CI).

| model | set | mAP50 plain -> TTA | mAP50-95 plain -> TTA | FP/img @thr95 plain -> TTA | recall plain -> TTA |
|---|---|---|---|---|---|
| S_s0 | grass_dev | - -> - | - -> - | 0.010 -> 0.080 | - -> - |
| S_s0 | suland_iid_dev | 0.823 -> 0.809 | 0.576 -> 0.563 | 0.104 -> 0.192 | 0.748 -> 0.762 |
| S_s0 | suland_ood_dev | 0.659 -> 0.695 | 0.465 -> 0.485 | 0.045 -> 0.071 | 0.552 -> 0.597 |
| S_s1 | grass_dev | - -> - | - -> - | 0.080 -> 0.100 | - -> - |
| S_s1 | suland_iid_dev | 0.766 -> 0.758 | 0.521 -> 0.520 | 0.330 -> 0.401 | 0.728 -> 0.735 |
| S_s1 | suland_ood_dev | 0.647 -> 0.674 | 0.456 -> 0.472 | 0.131 -> 0.125 | 0.561 -> 0.588 |
| S_s2 | grass_dev | - -> - | - -> - | 0.180 -> 0.050 | - -> - |
| S_s2 | suland_iid_dev | 0.779 -> 0.776 | 0.533 -> 0.530 | 0.335 -> 0.253 | 0.781 -> 0.762 |
| S_s2 | suland_ood_dev | 0.627 -> 0.648 | 0.465 -> 0.474 | 0.119 -> 0.098 | 0.558 -> 0.549 |
| base_s0 | grass_dev | - -> - | - -> - | 0.010 -> 0.010 | - -> - |
| base_s0 | suland_iid_dev | 0.045 -> 0.041 | 0.020 -> 0.015 | 1.813 -> 2.060 | 0.113 -> 0.126 |
| base_s0 | suland_ood_dev | 0.240 -> 0.260 | 0.166 -> 0.182 | 0.060 -> 0.074 | 0.182 -> 0.182 |
| base_s1 | grass_dev | - -> - | - -> - | 0.160 -> 0.090 | - -> - |
| base_s1 | suland_iid_dev | 0.014 -> 0.013 | 0.005 -> 0.005 | 4.571 -> 3.225 | 0.152 -> 0.139 |
| base_s1 | suland_ood_dev | 0.234 -> 0.263 | 0.159 -> 0.177 | 0.083 -> 0.057 | 0.167 -> 0.170 |
| base_s2 | grass_dev | - -> - | - -> - | 0.000 -> 0.010 | - -> - |
| base_s2 | suland_iid_dev | 0.023 -> 0.022 | 0.010 -> 0.009 | 0.912 -> 1.005 | 0.079 -> 0.086 |
| base_s2 | suland_ood_dev | 0.298 -> 0.341 | 0.213 -> 0.239 | 0.021 -> 0.051 | 0.173 -> 0.200 |

| arm | quantity | TTA - plain [t-CI] |
|---|---|---|
| S | suland_iid_dev_map50 | -0.008 [-0.022, +0.006] |
| S | suland_iid_dev_map50_95 | -0.006 [-0.021, +0.009] |
| S | suland_iid_dev_recall | +0.000 [-0.044, +0.044] |
| S | suland_iid_dev_fp_per_image | +0.026 [-0.208, +0.259] |
| S | suland_ood_dev_map50 | +0.028 [+0.010, +0.047] |
| S | suland_ood_dev_map50_95 | +0.015 [+0.001, +0.029] |
| S | suland_ood_dev_recall | +0.021 [-0.047, +0.089] |
| S | suland_ood_dev_fp_per_image | -0.000 [-0.061, +0.061] |
| S | grass_dev_fp_per_image | -0.013 [-0.272, +0.245] |
| base | suland_iid_dev_map50 | -0.002 [-0.007, +0.003] |
| base | suland_iid_dev_map50_95 | -0.002 [-0.007, +0.003] |
| base | suland_iid_dev_recall | +0.002 [-0.032, +0.036] |
| base | suland_iid_dev_fp_per_image | -0.335 [-2.519, +1.848] |
| base | suland_ood_dev_map50 | +0.030 [+0.002, +0.058] |
| base | suland_ood_dev_map50_95 | +0.020 [+0.007, +0.033] |
| base | suland_ood_dev_recall | +0.010 [-0.027, +0.047] |
| base | suland_ood_dev_fp_per_image | +0.006 [-0.067, +0.079] |
| base | grass_dev_fp_per_image | -0.020 [-0.128, +0.088] |
