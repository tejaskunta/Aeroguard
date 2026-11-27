# Jan validation/test frames vs nearest training frame of the same AMLID video

| split | frames | coverage >= 0.5 | coverage >= 0.8 | boxes | boxes inside a train frame's view |
|---|---|---|---|---|---|
| valid | 42 | 24 | 15 | 287 | 191 |
| test | 10 | 6 | 6 | 77 | 55 |

| image | gap (frames) | coverage | inliers | boxes in view |
|---|---|---|---|---|
| Jan_Jan_Afternoon_0_lwir_1.jpg | 3 | 0.0 | 8 | 0/6 |
| Jan_Jan_Afternoon_0_lwir_59.jpg | 1 | 0.878 | 125 | 3/4 |
| Jan_Jan_Morning_0_lwir_lwir_3.jpg | 42 | 0.0 | 11 | 0/4 |
| Jan_Jan_Morning_0_lwir_lwir_5.jpg | 40 | 0.0 | 8 | 0/5 |
| Jan_Jan_Morning_0_lwir_lwir_21.jpg | 24 | 0.977 | 946 | 10/10 |
| Jan_Jan_Morning_0_lwir_lwir_24.jpg | 21 | 0.973 | 936 | 10/10 |
| Jan_Jan_Morning_0_lwir_lwir_26.jpg | 19 | 0.869 | 666 | 10/12 |
| Jan_Jan_Morning_0_lwir_lwir_36.jpg | 9 | 0.0 | 8 | 0/4 |
| Jan_Jan_Morning_0_lwir_lwir_48.jpg | 1 | 0.906 | 2135 | 11/11 |
| Jan_Jan_Morning_0_lwir_lwir_80.jpg | 4 | 0.887 | 1979 | 11/11 |
