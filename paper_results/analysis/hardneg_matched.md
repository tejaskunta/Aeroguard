# Hard-negative detector: matched verifier, strong single-stage baseline, controls

## Main split (rule A re-selected on validation)

| seed | pipeline | B P/R/FP | C P/R/FP | C-B FP/img [95% CI] |
|---|---|---|---|---|
| 0 | base | 0.576 / 0.976 / 0.963 | 0.688 / 0.968 / 0.587 | -0.376 [-0.656, -0.132] |
| 0 | hn_old | 0.919 / 0.984 / 0.116 | 0.961 / 0.972 / 0.053 | -0.063 [-0.122, -0.021] |
| 0 | hn_match | 0.919 / 0.984 / 0.116 | 0.950 / 0.976 / 0.069 | -0.048 [-0.106, +0.000] |
| 1 | base | 0.533 / 0.976 / 1.143 | 0.590 / 0.980 / 0.910 | -0.233 [-0.455, -0.021] |
| 1 | hn_old | 0.818 / 0.976 / 0.291 | 0.818 / 0.960 / 0.286 | -0.005 [-0.069, +0.074] |
| 1 | hn_match | 0.818 / 0.976 / 0.291 | 0.774 / 0.972 / 0.381 | +0.090 [+0.021, +0.190] |
| 2 | base | 0.670 / 0.980 / 0.646 | 0.762 / 0.972 / 0.407 | -0.238 [-0.455, -0.063] |
| 2 | hn_old | 0.918 / 0.972 / 0.116 | 0.914 / 0.972 / 0.122 | +0.005 [-0.021, +0.032] |
| 2 | hn_match | 0.918 / 0.972 / 0.116 | 0.914 / 0.972 / 0.122 | +0.005 [-0.021, +0.032] |

## Strong single-stage (hard-negative B) vs original two-stage (base C); hard-negative B vs base B

| seed | hnB - baseC FP/img [95% CI] | recall hnB / baseC | hnB - baseB FP/img [95% CI] | recall hnB / baseB |
|---|---|---|---|---|
| 0 | -0.471 [-0.794, -0.196] | 0.984 / 0.968 | -0.847 [-1.444, -0.354] | 0.984 / 0.976 |
| 1 | -0.619 [-1.079, -0.243] | 0.976 / 0.980 | -0.852 [-1.423, -0.397] | 0.976 / 0.976 |
| 2 | -0.291 [-0.508, -0.106] | 0.972 / 0.972 | -0.529 [-0.937, -0.196] | 0.972 / 0.980 |

## Single-stage FP/img by source, base -> hard-negative detector

| seed | Jan_lwir | ds0 | ds1 |
|---|---|---|---|
| 0 | 16.200 -> 1.600 (n=10) | 0.079 -> 0.013 (n=151) | 0.286 -> 0.143 (n=28) |
| 1 | 16.100 -> 4.300 (n=10) | 0.278 -> 0.046 (n=151) | 0.464 -> 0.179 (n=28) |
| 2 | 11.100 -> 1.600 (n=10) | 0.033 -> 0.007 (n=151) | 0.214 -> 0.179 (n=28) |

## 20 grouped re-partitions x 3 seeds

| pipeline | C fewer FP | C sig. better | C sig. worse | median reduction | mean FP B / C | mean dR |
|---|---|---|---|---|---|---|
| base | 85% | 78% | 7% | 38% | 1.225 / 0.727 | -0.0033 |
| hn_old | 73% | 60% | 13% | 21% | 0.885 / 0.624 | -0.0042 |
| hn_match | 67% | 63% | 13% | 24% | 0.923 / 0.648 | -0.0043 |

Same splits: hard-negative B below base B in 63% of runs (median reduction 30%); below base C in 43% (median -41%); hard-negative C below base C in 47%.

## Random-repeat control (seed 0)

B FP/img base 0.963, random repeats 1.106, hard negatives 0.116; recall 0.976 / 0.976 / 0.984. randrep - base +0.143 [-0.20634920634920634, 0.42328042328042326]; hardneg - randrep -0.989 [-1.4234126984126985, -0.5978835978835979].
