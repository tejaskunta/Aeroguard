# Simulated altitude (content shrunk by s, thresholds frozen from clean validation)

| s | median mine px | <16 px share | B recall (mean) | C recall (mean) | B FP/img | C FP/img |
|---|---|---|---|---|---|---|
| 1.0 | 43.0 | 8% | 0.976 | 0.972 | 0.703 | 0.387 |
| 0.75 | 32.3 | 14% | 0.957 | 0.950 | 0.352 | 0.174 |
| 0.5 | 21.5 | 37% | 0.900 | 0.893 | 0.202 | 0.114 |
| 0.35 | 15.0 | 51% | 0.640 | 0.620 | 0.268 | 0.186 |
| 0.25 | 10.8 | 62% | 0.399 | 0.403 | 0.176 | 0.130 |

| mine px | boxes (seeds x scales) | recall B | recall C |
|---|---|---|---|
| <8 | 840 | 0.118 | 0.104 |
| 8-12 | 730 | 0.548 | 0.514 |
| 12-16 | 610 | 0.836 | 0.833 |
| 16-24 | 1115 | 0.928 | 0.926 |
| 24-32 | 690 | 0.943 | 0.943 |
| 32-48 | 875 | 0.897 | 0.895 |
| >=48 | 1465 | 0.969 | 0.969 |

First bin with recall >= 0.90: 16 px. Max altitude (AeroShield camera, HFOV 62.2 deg, 1280 px): 8cm_letterbox_640 2.7 m, 8cm_two_640_tiles 5.3 m, 12cm_letterbox_640 4.0 m, 12cm_two_640_tiles 8.0 m

s=1 check vs Table III (tp, fp, tp_ref, fp_ref): {'B': [[247, 178, 247, 182], [248, 231, 248, 227], [246, 64, 246, 63], [249, 106, 247, 124], [245, 85, 245, 85]], 'C': [[247, 102, 245, 111], [246, 106, 245, 105], [245, 47, 243, 44], [249, 65, 247, 75], [243, 46, 243, 45]]}
