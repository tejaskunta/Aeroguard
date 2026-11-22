# GPU improvements

## Detector-side hard negatives (vs selection-free pipeline, same seed)

| seed | B P/R/FP base | B P/R/FP hardneg | C P/R/FP base | C P/R/FP hardneg | C-B base | C-B hardneg |
|---|---|---|---|---|---|---|
| 0 | 0.576 / 0.976 / 0.963 | 0.919 / 0.984 / 0.116 | 0.688 / 0.968 / 0.587 | 0.961 / 0.972 / 0.053 | -0.376 | -0.063 |
| 1 | 0.533 / 0.976 / 1.143 | 0.818 / 0.976 / 0.291 | 0.590 / 0.980 / 0.910 | 0.818 / 0.960 / 0.286 | -0.233 | -0.005 |

## Strict cross-source split

| fold | test images | B P/R/FP | C P/R/FP | C-B FP/img [95% CI] | dR |
|---|---|---|---|---|---|
| A | 928 | 0.869 / 0.064 / 0.093 | 0.874 / 0.064 / 0.087 | -0.005 [-0.011, -0.001] | -0.000 |
|  Jan | 152 | 0.863 / 0.057 / 0.066 | 0.863 / 0.057 / 0.066 | | |
|  May | 776 | 0.869 / 0.066 / 0.098 | 0.876 / 0.065 / 0.091 | | |
