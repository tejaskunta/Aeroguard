# Dev/sealed split audit

manifest sha256 `5ad93c2b2b76f26de61d7bc52ee57a9e7e8100096185e22a59d87145022acd9b`

| set | dev imgs | sealed imgs | dev boxes | sealed boxes | min share | sealed units |
|---|---|---|---|---|---|---|
| grass_cofly | 47 | 45 | 0 | 0 | 0.49 | cofly:first |
| grass_rumex | 53 | 61 | 0 | 0 | 0.46 | rumex:Herrenpuent:second, rumex:Mythen |
| suland_test_iid | 182 | 210 | 151 | 115 | 0.46 | video:ITA-v19, video:ITA-v27, video:ITA-v44 |
| suland_test_ood | 336 | 355 | 335 | 308 | 0.49 | video:US3, video:US4, video:US5, video:US7, video:US8 |
| grass_all | 100 | 106 |  |  | 0.49 |  |

## Near-duplicates of sealed images (nearest neighbour)

| family | reference | n sealed | ham<=6 | ham<=10 | MSE<=80 | MSE<=200 | MSE median | MSE min |
|---|---|---|---|---|---|---|---|---|
| suland | dev | 565 | 312 | 516 | 0 | 0 | 794 | 248 |
| suland | train | 565 | 392 | 545 | 0 | 0 | 724 | 300 |
| suland | (within sealed, baseline) | | | | | | 714 | |
| grass | dev | 106 | 48 | 92 | 0 | 0 | 1130 | 208 |
| grass | train | 106 | 76 | 103 | 0 | 0 | 911 | 214 |
| grass | (within sealed, baseline) | | | | | | 1030 | |
