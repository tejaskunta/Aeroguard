# Fold A (train ds0+ds1, test Jan+May): zooming in with n x n tiles

| grid | approx. median mine px at input | recall @0.05 (Jan / May) | FP/img @0.05 | recall @0.305 | FP/img @0.305 |
|---|---|---|---|---|---|
| 1x1 | 16 | 0.079 (0.073 / 0.080) | 0.178 | 0.064 | 0.093 |
| 2x2 | 33 | 0.105 (0.096 / 0.106) | 0.664 | 0.091 | 0.375 |
| 3x3 | 49 | 0.154 (0.138 / 0.156) | 0.860 | 0.135 | 0.474 |
| 4x4 | 66 | 0.212 (0.185 / 0.215) | 1.092 | 0.191 | 0.601 |
