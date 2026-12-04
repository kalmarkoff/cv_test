Run `yolo11-tiny-p2-w25_img1100_b8_s42_100ep`, 495,987 params, imgsz 1100, conf 0.2

Test (both eval clips):

| Metric | 0-200m | 200-400m |
|---|---|---|
| Detection rate | 0.32 | 0.12 |
| Precision | 0.32 | 0.12 |
| False alarms / min | 615.98 | 182.61 |
| Time to first detection, s | 1.27 | 0.43 |
| mAP@0.5 | 0.19 | 0.05 |
| GT boxes | 2859 | 665 |

Clip 13722965:

| Metric | 0-200m | 200-400m |
|---|---|---|
| Detection rate | 0.13 | nan |
| Precision | 0.03 | 0.00 |
| False alarms / min | 684.78 | 88.70 |
| Time to first detection, s | 0.46 | nan |
| mAP@0.5 | 0.01 | nan |
| GT boxes | 265 | 0 |

Clip 15008747:

| Metric | 0-200m | 200-400m |
|---|---|---|
| Detection rate | 0.34 | 0.12 |
| Precision | 0.51 | 0.16 |
| False alarms / min | 547.17 | 276.52 |
| Time to first detection, s | 1.40 | 0.43 |
| mAP@0.5 | 0.36 | 0.06 |
| GT boxes | 2594 | 665 |
