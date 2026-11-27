# Third sealed look (RUN_LOG amendment 4): S + W vs S, sealed halves

Primary: pooled SULAND mAP50 d = +0.0431 [+0.0315, +0.0555] (per seed +0.0360, +0.0550, +0.0383); guards suland_iid_recall +0.006, suland_ood_recall +0.027, suland_ood_fp -0.038, grass_fp -0.101
**Verdict: WIN**

| seed | pooled SULAND mAP50 S -> S+cand | IID R | OOD R | OOD FP | grass FP |
|---|---|---|---|---|---|
| 0 | 0.652 -> 0.688 | 0.687 -> 0.722 | 0.503 -> 0.542 | 0.065 -> 0.054 | 0.057 -> 0.075 |
| 1 | 0.633 -> 0.688 | 0.696 -> 0.722 | 0.526 -> 0.542 | 0.121 -> 0.054 | 0.217 -> 0.075 |
| 2 | 0.650 -> 0.688 | 0.765 -> 0.722 | 0.516 -> 0.542 | 0.090 -> 0.054 | 0.255 -> 0.075 |

Descriptive (across-seed t-CI):

- suland_iid_map50: +0.020 [-0.078, +0.118]
- suland_iid_map50_95: +0.031 [-0.003, +0.064]
- suland_ood_map50: +0.051 [+0.040, +0.062]
- suland_ood_map50_95: +0.037 [-0.012, +0.086]
