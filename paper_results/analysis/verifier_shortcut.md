# Verifier context / shortcut test (seed-0 verifier, proposals at c0=0.02, val+test)

| group | n | median p full | median p no-context | median p no-object | share p>=0.5 (full / no-ctx / no-obj) |
|---|---|---|---|---|---|
| Jan TP | 350 | 0.941 | 0.984 | 0.081 | 0.82 / 0.97 / 0.03 |
| Jan FP | 1119 | 0.049 | 0.623 | 0.041 | 0.04 / 0.62 / 0.01 |
| ds0/ds1 TP | 304 | 0.999 | 0.997 | 0.309 | 0.94 / 0.95 / 0.33 |
| ds0/ds1 FP | 69 | 0.030 | 0.242 | 0.072 | 0.16 / 0.29 / 0.17 |

Parity of re-computed full-crop scores with the recorded cls_p: max |diff| = 1.12e-02.
