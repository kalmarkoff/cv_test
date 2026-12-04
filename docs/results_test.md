Run `yolo11-tiny-p2_img960_b8_s42_100ep`, 352,911 params, imgsz 960, conf 0.2

Test (both eval clips):

| Metric | 0-200m | 200-400m |
|---|---|---|
| Detection rate | 0.24 | 0.06 |
| Precision | 0.29 | 0.05 |
| False alarms / min | 540.00 | 252.07 |
| Time to first detection, s | 1.80 | 0.59 |
| mAP@0.5 | 0.16 | 0.02 |
| GT boxes | 2859 | 665 |

Clip 13722965:

| Metric | 0-200m | 200-400m |
|---|---|---|
| Detection rate | 0.16 | nan |
| Precision | 0.04 | 0.00 |
| False alarms / min | 674.35 | 375.65 |
| Time to first detection, s | 0.07 | nan |
| mAP@0.5 | 0.02 | nan |
| GT boxes | 265 | 0 |

Clip 15008747:

| Metric | 0-200m | 200-400m |
|---|---|---|
| Detection rate | 0.25 | 0.06 |
| Precision | 0.51 | 0.18 |
| False alarms / min | 405.65 | 128.48 |
| Time to first detection, s | 2.20 | 0.59 |
| mAP@0.5 | 0.32 | 0.06 |
| GT boxes | 2594 | 665 |
