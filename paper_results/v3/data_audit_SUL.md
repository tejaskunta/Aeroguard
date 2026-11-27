# v3_SUL training-set audit (ladder rows 1-2)

- train: 5273 images (3907 v2 + 1366 SULAND), labels missing 0, malformed 0, classes {'0': 12408}, boxes 12408, empty 586 -> **OK**
- valid identical to v2 valid (threshold set unchanged): **True**
- SULAND files byte-identical to source: **True**; SULAND test/valid files in train: **0**

Nearest SULAND-train image for every evaluation image (32 px RGB MSE; pHash Hamming), vs the nearest other image of the same half:

| set / half | n | to train: MSE median | MSE min | MSE<=200 | ham<=6 | within half: MSE median | ham<=6 |
|---|---|---|---|---|---|---|---|
| suland_test_iid/dev | 182 | 953 | 519 | 0 | 67 | 685 | 57 |
| suland_test_iid/sealed | 210 | 1006 | 328 | 0 | 84 | 1012 | 50 |
| suland_test_ood/dev | 336 | 848 | 582 | 0 | 204 | 570 | 195 |
| suland_test_ood/sealed | 355 | 789 | 565 | 0 | 238 | 553 | 236 |

Montage: audit_img/sul_train_montage.jpg (20 random SULAND train frames, boxes in red).
