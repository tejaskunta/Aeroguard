# Selection-free pipelines (detector last.pt, own-crop verifier, fixed 30 epochs)

## Main split

| seed | c0 | pi, tau | B P/R/FP | C P/R/FP | dFP [95% CI] | dR |
|---|---|---|---|---|---|---|
| 0 | 0.02 | 0.4, 0.10 | 0.576/0.976/0.963 | 0.688/0.968/0.587 | -0.376 [-0.656, -0.132] | -0.008 |
| 1 | 0.005 | 0.4, 0.25 | 0.533/0.976/1.143 | 0.590/0.980/0.910 | -0.233 [-0.455, -0.021] | +0.004 |
| 2 | 0.02 | 0.4, 0.29 | 0.670/0.980/0.646 | 0.762/0.972/0.407 | -0.238 [-0.455, -0.063] | -0.008 |
| 3 | 0.045 | 0.8, 0.01 | 0.795/0.980/0.339 | 0.670/0.988/0.651 | +0.312 [+0.132, +0.508] | +0.008 |
| 4 | 0.05 | 0.4, 0.26 | 0.776/0.972/0.376 | 0.881/0.968/0.175 | -0.201 [-0.365, -0.069] | -0.004 |

## Ablations (each re-selected on validation; dFP = C minus its own matched B)

| seed | full: C FP/img, R, dFP | no protection | no hard negatives |
|---|---|---|---|
| 0 | 0.587, 0.968, -0.376 | 1.238, 0.964, -0.228 | 0.656, 0.972, -0.307 |
| 1 | 0.910, 0.980, -0.233 | 2.661, 0.972, +1.519 | 1.201, 0.984, +0.058 |
| 2 | 0.407, 0.972, -0.238 | 1.836, 0.988, +1.190 | 0.926, 0.988, +0.280 |
| 3 | 0.651, 0.988, +0.312 | 0.651, 0.988, +0.312 | 0.725, 0.988, +0.386 |
| 4 | 0.175, 0.968, -0.201 | 0.651, 0.976, +0.259 | 0.349, 0.976, -0.026 |

## Re-partitions (20 grouped splits x 5 seeds)

C fewer FP in 84% of runs (CI excludes zero 75%, significantly worse 6%); median reduction 30%; dR mean -0.0027, worst -0.0281; mean over seeds negative in 19/20 splits; per seed {'0': 0.8, '1': 1.0, '2': 0.75, '3': 0.75, '4': 0.9}.

## Summary

{"main_C_fewer_fp": 4, "main_fp_ci_excl_zero": 4, "main_rel_reduction_range": [-0.9218750000000001, 0.5352112676056338], "main_dR_range": [-0.007905138339921014, 0.007905138339920903], "ablation_no_protection_C_fewer_fp": 1, "ablation_no_hardneg_C_fewer_fp": 2}
