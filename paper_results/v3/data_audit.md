# v3 dataset audit (Step 0)

## Inventory

| set | images | labels | missing | orphan | empty | boxes | classes | malformed | sizes | box long side px q5/50/95 |
|---|---|---|---|---|---|---|---|---|---|---|
| v2_train | 3907 | 3907 | 0 | 0 | 20 | 11550 | {'0': 11550} | 0 | 2 (640x640 x3031) | 7/22/197 |
| v2_valid | 181 | 181 | 0 | 0 | 7 | 419 | {'0': 419} | 0 | 2 (640x640 x139) | 14/26/141 |
| v2_test | 189 | 189 | 0 | 0 | 5 | 253 | {'0': 253} | 0 | 2 (640x640 x179) | 14/49/189 |
| suland_train | 1366 | 1366 | 0 | 0 | 566 | 858 | {'0': 858} | 0 | 1 (480x640 x1366) | 10/33/99 |
| suland_valid | 161 | 161 | 0 | 0 | 73 | 100 | {'0': 100} | 0 | 1 (480x640 x161) | 14/32/110 |
| suland_test_iid | 392 | 392 | 0 | 0 | 139 | 266 | {'0': 266} | 0 | 1 (480x640 x392) | 11/35/86 |
| suland_test_ood | 691 | 691 | 0 | 0 | 90 | 643 | {'0': 643} | 0 | 1 (480x640 x691) | 21/69/118 |
| grass_rumex | 300 | 300 | 0 | 0 | 300 | 0 | {} | 0 | 1 (640x424 x300) | 0/0/0 |
| grass_cofly | 183 | 183 | 0 | 0 | 183 | 0 | {} | 0 | 1 (640x360 x183) | 0/0/0 |

## SULAND conversion fidelity

manifest rows 2610 {'train': 1366, 'valid': 161, 'test_iid': 392, 'test_ood': 691}; source labels missing 0; source non-5-token lines 0; converted boxes != source boxes 0; manifest n_boxes != disk 0; long side != 640 0
source classes (split:id -> boxes) {'train:0': 442, 'train:1': 416, 'valid:0': 51, 'valid:1': 49, 'test_iid:0': 135, 'test_iid:1': 131, 'test_ood:1': 232, 'test_ood:0': 411}
videos per split {'train': 34, 'valid': 5, 'test_iid': 6, 'test_ood': 10}

## Grass

{"rumex": {"images": 300, "A": 186, "B": 114, "A_and_B": 0, "A_or_B_equals_all": true, "nonempty_labels": 0, "nonempty_examples": []}, "cofly": {"images": 183, "A": 91, "B": 92, "A_and_B": 0, "A_or_B_equals_all": true, "nonempty_labels": 0, "nonempty_examples": []}}

## R-arm provenance

{"0": {"repeats": 1899, "in_train": 1899, "in_val_or_test": 0}, "1": {"repeats": 1927, "in_train": 1927, "in_val_or_test": 0}, "2": {"repeats": 1621, "in_train": 1621, "in_val_or_test": 0}, "3": {"repeats": 1926, "in_train": 1926, "in_val_or_test": 0}, "4": {"repeats": 2163, "in_train": 2163, "in_val_or_test": 0}}
