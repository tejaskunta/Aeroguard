# A4 triage and calibration (BASE s0-4; val + dev only)

| seed | set | images (with mines) | alarm share at op. point | mine images caught at 10% / 20% / 30% review | ECE |
|---|---|---|---|---|---|
| base_s0 | v2_valid | 181 (174) | 0.95 | 0.10 / 0.21 / 0.31 | 0.023 |
| base_s0 | grass_dev | 100 (0) | 0.01 | - | 0.012 |
| base_s0 | suland_iid_dev | 182 (138) | 0.43 | 0.09 / 0.21 / 0.33 | 0.025 |
| base_s0 | suland_ood_dev | 336 (303) | 0.22 | 0.11 / 0.22 / 0.33 | 0.024 |
| base_s1 | v2_valid | 181 (174) | 0.96 | 0.10 / 0.21 / 0.31 | 0.024 |
| base_s1 | grass_dev | 100 (0) | 0.09 | - | 0.024 |
| base_s1 | suland_iid_dev | 182 (138) | 0.52 | 0.10 / 0.22 / 0.33 | 0.029 |
| base_s1 | suland_ood_dev | 336 (303) | 0.23 | 0.11 / 0.21 / 0.31 | 0.062 |
| base_s2 | v2_valid | 181 (174) | 0.95 | 0.10 / 0.21 / 0.31 | 0.026 |
| base_s2 | grass_dev | 100 (0) | 0.00 | - | 0.014 |
| base_s2 | suland_iid_dev | 182 (138) | 0.35 | 0.11 / 0.20 / 0.33 | 0.029 |
| base_s2 | suland_ood_dev | 336 (303) | 0.19 | 0.11 / 0.22 / 0.33 | 0.078 |
| base_s3 | v2_valid | 181 (174) | 0.96 | 0.10 / 0.21 / 0.31 | 0.022 |
| base_s3 | grass_dev | 100 (0) | 0.01 | - | 0.02 |
| base_s3 | suland_iid_dev | 182 (138) | 0.37 | 0.12 / 0.22 / 0.34 | 0.032 |
| base_s3 | suland_ood_dev | 336 (303) | 0.24 | 0.11 / 0.21 / 0.31 | 0.054 |
| base_s4 | v2_valid | 181 (174) | 0.96 | 0.10 / 0.21 / 0.31 | 0.024 |
| base_s4 | grass_dev | 100 (0) | 0.02 | - | 0.018 |
| base_s4 | suland_iid_dev | 182 (138) | 0.36 | 0.11 / 0.22 / 0.33 | 0.034 |
| base_s4 | suland_ood_dev | 336 (303) | 0.21 | 0.11 / 0.22 / 0.32 | 0.056 |

**Reading.** Image-level triage is uninformative on these sets: 76-96% of images contain mines (v2 val 174/181, SULAND-IID dev 138/182, SULAND-OOD dev 303/336), so any ranking catches roughly the review budget itself. ECE is computed over all detections at conf >= 0.001 and is dominated by the many low-confidence false positives in the lowest bin; treat it as descriptive only. Supplement material at most.
