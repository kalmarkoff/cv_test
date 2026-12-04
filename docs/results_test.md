Run `yolo11-tiny-p2-w25_img960_b8_s42_50ep`, 495,987 params, imgsz 960, conf 0.2

Test (both eval clips):

| Metric | 0-200m | 200-400m |
|---|---|---|
| Detection rate | 0.22 | 0.04 |
| Precision | 0.26 | 0.06 |
| False alarms / min | 590.22 | 134.35 |
| Time to first detection, s | 1.48 | 2.30 |
| mAP@0.5 | 0.13 | 0.01 |
| GT boxes | 2859 | 665 |

Clip 13722965:

| Metric | 0-200m | 200-400m |
|---|---|---|
| Detection rate | 0.22 | nan |
| Precision | 0.06 | 0.00 |
| False alarms / min | 558.26 | 157.17 |
| Time to first detection, s | 0.22 | nan |
| mAP@0.5 | 0.03 | nan |
| GT boxes | 265 | 0 |

Clip 15008747:

| Metric | 0-200m | 200-400m |
|---|---|---|
| Detection rate | 0.23 | 0.04 |
| Precision | 0.38 | 0.12 |
| False alarms / min | 622.17 | 111.52 |
| Time to first detection, s | 1.86 | 2.30 |
| mAP@0.5 | 0.22 | 0.03 |
| GT boxes | 2594 | 665 |
