# Aerial vehicle detection under 500k parameters

Single class `vehicle`, four Pexels training clips, two held-out eval clips. The pipeline is: extract frames → auto-label with Grounding DINO → review and correct → train a cut-down YOLO11 → measure per distance band.

## Data

| Role | Pexels ID | Scene | Frames used |
|---|---|---|---|
| train A | 8968356 | highway interchange, 1080p | 116 |
| train B | 5382494 | rural highway, 4K | 188 |
| train C | 8457857 | simple highway, top-down, 4K | 102 |
| train D | 3405804 | urban intersection, 4K | 148 |
| eval | 32179597 | city highway | 92 |
| eval 2 (rule 4) | 15008747 | residential area from higher altitude, camera tilts towards the horizon at the end | 92 |

The eval link 32179597 downloads as a file named `13722965_2160_3840_30fps.mp4`; it is the same clip, the file name is just what Pexels serves.

Frames are sampled at 3 fps. Neighbouring frames are almost identical, so a random split would leak. Each training video is split in time instead (`split_data.py`):

- **train** – first ~80 % of every training video (185 frames)
- **gap** – the 3 s right before the validation block (36 frames), used for nothing while choosing settings
- **valid** – last 20 % of every training video (56 frames); every decision is taken here
- **test** – both eval clips (184 frames); scored once, at the end

## Labels

**Starting point.** Grounding DINO tiny (`car. truck. bus. van.`, box 0.30, text 0.25, NMS 0.5) on full frames. Raw output is kept in `data/labels_gdino_raw/` for comparison: 4,773 boxes.

**Correction.** Every frame was opened in X-AnyLabeling and corrected by hand. Missing objects that showed up in neighbouring frames were propagated with a homography between frames plus template matching, and every propagated box was checked visually before it was kept. Removals were propagated the same way: an object deleted by hand was also deleted in neighbouring frames only if it matched by position and appearance.

| | Boxes |
|---|---|
| Raw Grounding DINO | 4,773 |
| Kept as is (IoU ≥ 0.85 with raw) | 3,871 |
| Fixed (IoU 0.3–0.85) | 436 |
| Removed (false positives: road marks, shadows, roofs, signs) | 432 |
| Added | 6,518 |
| **Final** | **10,825** |

Most additions are small objects that full-frame DINO misses on 4K frames: scooters and motorcycles at the urban intersection, and far cars.


## Training

YOLO11 cut down from 2.6 M to 352,911 parameters (`configs/yolo11-tiny-p2.yaml`). A 495,987-parameter variant with width 0.25 is also in the sweep (`configs/yolo11-tiny-p2-w25.yaml`).

| Change vs YOLO11n | Why |
|---|---|
| width 0.25 → 0.1875, max channels 256 | parameter budget |
| P5 head removed | vehicles are small; P5 is for large objects |
| P2 head added (stride 4) | far vehicles are 10–25 px |

**Setup:**

- trained from scratch, because the custom width does not fit COCO weights;
- single class, `deterministic=True`, batch 8, patience 10;
- augmentations: mosaic, scale, ±10° rotation, horizontal and vertical flips; colour augmentation is off.

**Sweep** (`sweep.py`):

- runs were made on one RTX 2070 Super; the score of a run is mean mAP@0.5 over the two bands on **valid**;
- runs done: width 0.1875 at 10/20/30 epochs (seeds 42 and 7, batch 8 and 16), width 0.25 at 20 epochs, then both widths at 50 epochs and up to 100 epochs (batch 8, seed 42; imgsz 960, and 1100 for the last run). Every run log is in `sweep_results/`;
- scores rose with longer training and with a larger input: width 0.1875 went 0.15 (30 ep) → 0.25 (50) → 0.37 (100, early stop at 67); width 0.25 went 0.15 (20) → 0.35 (50) → 0.44 (100 at imgsz 1100, early stop at 61); time did not allow imgsz 1280 or more seeds;
- the shipped checkpoint (best epoch by Ultralytics' valid fitness), the run and the confidence threshold are all chosen on **valid**; the eval clips are not used for any of them;
- the model is not retrained on train + gap + valid (`train.py --final` exists but was not run), so the shipped weights are the sweep checkpoint.

| Run (batch 8, seed 42) | Params | Imgsz / epochs | Valid score |
|---|---|---|---|
| yolo11-tiny-p2 | 352,911 | 960 / 30 | 0.149 |
| yolo11-tiny-p2 | 352,911 | 960 / 50 | 0.245 |
| yolo11-tiny-p2-w25 | 495,987 | 960 / 20 | 0.152 |
| yolo11-tiny-p2-w25 | 495,987 | 960 / 50 | 0.354 |
| yolo11-tiny-p2 | 352,911 | 960 / 100 (stopped at 67) | 0.370 |
| **yolo11-tiny-p2-w25** | **495,987** | **1100 / 100 (stopped at 61)** | **0.441** |


## Eval setup

**Distance.** Distance is estimated from the box size with a pinhole model:

```
d = L · f_px / l_px,    f_px = (W / 2) / tan(HFOV / 2)
```

Assumptions:

- `L = 4.5 m`, a typical car length
- `l_px` = the longer box side
- `HFOV = 82°`, typical for a DJI 4K camera
- for 3840 px width, f_px ≈ 2,209, so 200 m ≈ 50 px and 400 m ≈ 25 px

Known errors:

- **one class** – scooters (~2 m) come out about twice as far as they are, and trucks closer;
- **oblique views** – these shorten the box;
- **unknown camera** – the true HFOV is not known.

Boxes estimated beyond 400 m are not counted in either band.

| Split | 0–200 m | 200–400 m | > 400 m |
|---|---|---|---|
| train | 3,793 | 2,063 | 752 |
| valid | 932 | 1,164 | 253 |
| test (13722965) | 265 | **0** | 0 |
| test (15008747) | 2,594 | 665 | 108 |

**Rule 4.** The given eval clip is shot low and close: the farthest vehicle is about 130 m away, so the 200–400 m band is empty. A second eval clip was added, Pexels 15008747. It is shot from higher up, and towards the end the camera tilts so that the far part of the frame holds many vehicles at 200–400 m. It was labelled the same way as the rest (Grounding DINO, then manual correction) and is used only for the final metrics. Test metrics below are reported on this clip (15008747).

All metrics are computed by `metrics.py`, separately for each band.

- **Matching.** Greedy by confidence, IoU ≥ 0.5, one prediction per ground-truth box.
- **Bands.** A ground-truth box belongs to a band by its own estimated distance. An unmatched prediction (FP) belongs to a band by the size of the predicted box.
- **Detection rate** TP / (TP + FN); **Precision** TP / (TP + FP).
- **False alarms / min** FP × 60 / N_frames, as defined in the task. Frames are sampled at 3 fps, so this is per 60 sampled frames, which equals 20 s of video.
- **Time to first detection.** Ground-truth boxes are linked across frames into tracks by centre distance. The value is the time from a track's first labelled frame to the first frame where it is detected. A track's band is its band in the first frame. Resolution is 1/3 s. Tracks that are never detected are reported separately.
- **mAP@0.5** per band, 101-point interpolation.

## Results

**Selected model:** `yolo11-tiny-p2-w25`, **495,987 parameters**, imgsz 1100, best epoch 51 of 61 (early stop), confidence threshold **0.20**. The threshold maximises the mean F1 of the two bands on valid (`select_model.py`, grid 0.05–0.70). Selection log: `final.json`.

**Valid** (used for selection):

| Metric | 0–200 m | 200–400 m |
|---|---|---|
| Detection rate | 0.50 | 0.32 |
| Precision | 0.60 | 0.49 |
| False alarms / min | 326 | 410 |
| Time to first detection, s | 0.13 | 0.09 |
| mAP@0.5 | 0.52 | 0.37 |

**Test**, eval clip 15008747, scored once (`final_eval.py`):

| Metric | 0–200 m | 200–400 m |
|---|---|---|
| Detection rate | 0.34 | 0.12 |
| Precision | 0.51 | 0.16 |
| False alarms / min | 547 | 277 |
| Time to first detection, s | 1.40 | 0.43 |
| mAP@0.5 | 0.36 | 0.06 |
| GT boxes | 2,594 | 665 |

**Reading the numbers.**

- The model is weak on the eval clip and much weaker than on valid. A residential area with parked cars under trees is a scene the training set does not have; the training clips are mostly highways.
- 200–400 m is almost not detected on test. The far vehicles in 15008747 are 25–50 px in a 4K frame, which becomes 7–14 px at imgsz 1100.
- False alarms per minute are high because the formula counts every FP box per sampled frame, and the frames hold dozens of vehicles each.
- Time to first detection only covers tracks that get detected. Many are never detected: 111 of 194 tracks at 0–200 m and 367 of 418 at 200–400 m.

Eval frames with predictions and ground truth: `docs/eval_frames/` (green = ground truth, orange = prediction 0–200 m, magenta = prediction 200–400 m). Video: `docs/eval_15008747.mp4`. Weights: `weights/best.pt`.

## What next

- Add more data to increase model strength.
- Train and run inference on 640 px tiles of the full 4K frame instead of downscaling. Far vehicles lose most of their pixels at 1280.
- Label two-wheelers separately, so the distance estimate stops placing scooters too far.

**Decided not to do:**

- **COCO-pretrained YOLO11n then pruning.** The parameter gap (2.6 M → 0.5 M) is too large to prune without retraining anyway.
- **A random frame split.** It leaks through near-duplicate neighbouring frames.

## Use of AI

An AI coding assistant (Claude) was used to:

- write the scripts;
- run label propagation(for DINO after that reviewed and added labels by myself :) );
- draft this README.
