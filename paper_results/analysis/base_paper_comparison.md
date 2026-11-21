# Base-paper recipe vs our systems, same frozen test split

Test: 189 images, of which 5 contain no mine. Image-level metrics with so few negatives have very wide intervals; object-level metrics exist only for detection-based systems.

| system | thr (val) | img acc | img bal. acc | kappa | img recall | obj P | obj R | FP/img |
|---|---|---|---|---|---|---|---|---|
| base recipe A_224_b64_seed0 | 0.816 | 0.974 | 0.500 | 0.000 | 1.000 | n/a | n/a | n/a |
| base recipe AB_224_b64_seed0 | 0.927 | 0.979 | 0.697 | 0.490 | 0.995 | n/a | n/a | n/a |
| base recipe AB_224_b64_seed1 | 0.928 | 0.984 | 0.797 | 0.659 | 0.995 | n/a | n/a | n/a |
| base recipe AB_224_b64_seed2 | 0.925 | 0.979 | 0.697 | 0.490 | 0.995 | n/a | n/a | n/a |
| base recipe A_224_seed0 (batch 32) | 0.769 | 0.968 | 0.497 | -0.009 | 0.995 | n/a | n/a | n/a |
| base recipe AB_224_seed0 (batch 32) | 0.853 | 0.974 | 0.597 | 0.275 | 0.995 | n/a | n/a | n/a |
| base recipe AB_224_seed1 (batch 32) | 0.844 | 0.968 | 0.497 | -0.009 | 0.995 | n/a | n/a | n/a |
| base recipe AB_224_seed2 (batch 32) | 0.871 | 0.963 | 0.592 | 0.203 | 0.984 | n/a | n/a | n/a |
| YOLOv8s single-stage (B) seed 0 | val | 1.000 | 1.000 | 1.000 | 1.000 | 0.576 | 0.976 | 0.963 |
| YOLOv8s single-stage (B) seed 1 | val | 0.984 | 0.797 | 0.659 | 0.995 | 0.522 | 0.980 | 1.201 |
| YOLOv8s single-stage (B) seed 2 | val | 0.984 | 0.992 | 0.761 | 0.984 | 0.796 | 0.972 | 0.333 |
| YOLOv8s single-stage (B) seed 3 | val | 0.984 | 0.797 | 0.659 | 0.995 | 0.666 | 0.976 | 0.656 |
| YOLOv8s single-stage (B) seed 4 | val | 0.979 | 0.795 | 0.589 | 0.989 | 0.742 | 0.968 | 0.450 |
| two-stage (C) seed 0 | val | 0.995 | 0.900 | 0.886 | 1.000 | 0.688 | 0.968 | 0.587 |
| two-stage (C) seed 1 | val | 0.979 | 0.795 | 0.589 | 0.989 | 0.700 | 0.968 | 0.556 |
| two-stage (C) seed 2 | val | 0.984 | 0.992 | 0.761 | 0.984 | 0.847 | 0.960 | 0.233 |
| two-stage (C) seed 3 | val | 0.989 | 0.897 | 0.795 | 0.995 | 0.767 | 0.976 | 0.397 |
| two-stage (C) seed 4 | val | 0.989 | 0.995 | 0.828 | 0.989 | 0.844 | 0.960 | 0.238 |

Grad-CAM in-box energy enrichment (median, n=182 paired images): YOLO 86.0x, base-paper MNv3 1.90x, stage-2 crop 2.13x; paired YOLO-minus-MNv3 mean 147.0 [125.4, 170.0].
