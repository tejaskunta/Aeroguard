# Recall by mine size (revised rule, 5 seeds pooled)

| size (px) | boxes x seeds | recall B | recall C | C-B [95% CI] | extra misses by C |
|---|---|---|---|---|---|
| <16 | 100 | 0.830 | 0.720 | -0.110 [-0.196, -0.036] | 11 |
| 16-32 | 365 | 0.989 | 0.989 | +0.000 [+0.000, +0.000] | 0 |
| 32-64 | 325 | 0.972 | 0.972 | +0.000 [-0.009, +0.009] | 0 |
| >=64 | 475 | 0.996 | 0.998 | +0.002 [+0.000, +0.007] | -1 |

C misses 11 more mines < 16 px than B; its net extra misses over all sizes: 10.
