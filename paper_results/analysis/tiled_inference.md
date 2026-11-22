# Tiled inference (full frame + 4 overlapping tiles), thresholds re-selected on tiled validation

| seed | C recall plain / tiled | C recall <16 px plain / tiled | C FP/img plain / tiled | dFP C-B plain / tiled |
|---|---|---|---|---|
| 0 | 0.968 / 0.968 | 0.75 / 0.75 (n=20) | 0.587 / 0.862 | -0.376 / -0.529 |
| 1 | 0.968 / 0.972 | 0.75 / 0.80 (n=20) | 0.556 / 0.683 | -0.646 / -1.037 |
| 2 | 0.960 / 0.960 | 0.70 / 0.70 (n=20) | 0.233 / 0.598 | -0.101 / +0.000 |

| seed | scale | C recall plain / tiled | C FP/img plain / tiled |
|---|---|---|---|
| 0 | 0.5 | 0.909 / 0.909 | 0.175 / 0.254 |
| 0 | 0.35 | 0.688 / 0.810 | 0.249 / 0.222 |
| 1 | 0.5 | 0.897 / 0.921 | 0.206 / 0.265 |
| 1 | 0.35 | 0.628 / 0.775 | 0.286 / 0.159 |
| 2 | 0.5 | 0.877 / 0.905 | 0.026 / 0.132 |
| 2 | 0.35 | 0.589 / 0.755 | 0.074 / 0.095 |
