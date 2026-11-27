# NMS ensemble vs weighted box fusion of the three S seeds (dev halves; amendment 5b)

S alone, pooled dev SULAND mAP50 (mean of seeds): 0.683

| fusion | pooled mAP50 | gain per seed | mean gain [t-CI] | mAP50-95 gain | thr95 | OOD FP / R | grass FP |
|---|---|---|---|---|---|---|---|
| NMS | 0.719 | +0.010, +0.044, +0.053 | +0.036 [-0.020, +0.092] | +0.020 | 0.487 | 0.045 / 0.555 | 0.010 |
| WBF | 0.718 | +0.010, +0.044, +0.052 | +0.035 [-0.020, +0.091] | +0.025 | 0.137 | 0.048 / 0.573 | 0.040 |
