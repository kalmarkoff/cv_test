import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
VIDEOS = ROOT / "vids"

CAR_LENGTH_M = 4.5
HFOV_DEG = 82.0
BANDS = {"0-200m": (0, 200), "200-400m": (200, 400)}
IOU_MATCH = 0.5
TRACK_DIST = 1.0
IMGSZ = 1280
CONF = 0.25


def video_fps():
    fps = {}
    for p in VIDEOS.glob("*/*.mp4"):
        vid = re.match(r"\d+", p.name).group(0)
        fps[vid] = float(re.search(r"(\d+)fps", p.name).group(1))
    return fps


def distance_m(box, img_long_side):
    focal_px = (img_long_side / 2) / math.tan(math.radians(HFOV_DEG / 2))
    length_px = max(box[2] - box[0], box[3] - box[1], 1e-6)
    return CAR_LENGTH_M * focal_px / length_px


def band_of(box, img_long_side):
    d = distance_m(box, img_long_side)
    for name, (lo, hi) in BANDS.items():
        if lo <= d < hi:
            return name
    return None


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_gt(split):
    frames = []
    for img in sorted((DATA / "images" / split).glob("*.jpg")):
        w, h = Image.open(img).size
        boxes = []
        txt = DATA / "labels" / split / f"{img.stem}.txt"
        if txt.exists():
            for line in txt.read_text().split("\n"):
                if not line.strip():
                    continue
                _, xc, yc, bw, bh = map(float, line.split())
                boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
        video, idx = img.stem.rsplit("_", 1)
        frames.append({"img": img, "video": video, "idx": int(idx), "w": w, "h": h, "gt": boxes})
    return frames


def predict(weights, frames, device, imgsz=IMGSZ):
    model = YOLO(weights)
    for f in frames:
        r = model.predict(str(f["img"]), imgsz=imgsz, conf=0.001, max_det=1000, device=device, verbose=False)[0]
        f["pred"] = r.boxes.xyxy.cpu().numpy().tolist()
        f["conf"] = r.boxes.conf.cpu().numpy().tolist()


def match(frames):
    for f in frames:
        order = np.argsort(f["conf"])[::-1]
        gt_band = [band_of(g, max(f["w"], f["h"])) for g in f["gt"]]
        used = set()
        f["pred_status"] = [None] * len(f["pred"])
        f["gt_hit_conf"] = [None] * len(f["gt"])
        for i in order:
            p = f["pred"][i]
            best, best_j = IOU_MATCH, None
            for j, g in enumerate(f["gt"]):
                if j in used:
                    continue
                v = iou(p, g)
                if v >= best:
                    best, best_j = v, j
            if best_j is not None:
                used.add(best_j)
                f["gt_hit_conf"][best_j] = f["conf"][i]
                f["pred_status"][i] = ("tp", gt_band[best_j])
            else:
                f["pred_status"][i] = ("fp", band_of(p, max(f["w"], f["h"])))
        f["gt_band"] = gt_band


def build_tracks(frames):
    by_video = defaultdict(list)
    for f in frames:
        by_video[f["video"]].append(f)
    tracks = []
    for vf in by_video.values():
        vf.sort(key=lambda f: f["idx"])
        prev = []
        for f in vf:
            cur = []
            taken = set()
            for j, g in enumerate(f["gt"]):
                cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
                size = max(g[2] - g[0], g[3] - g[1])
                best, best_t = TRACK_DIST * size, None
                for t, pg in prev:
                    if t in taken:
                        continue
                    d = math.hypot(cx - (pg[0] + pg[2]) / 2, cy - (pg[1] + pg[3]) / 2)
                    if d < best:
                        best, best_t = d, t
                if best_t is None:
                    best_t = len(tracks)
                    tracks.append([])
                taken.add(best_t)
                tracks[best_t].append((f, j))
                cur.append((best_t, g))
            prev = cur
    return tracks


def average_precision(scores, is_tp, n_gt):
    if n_gt == 0:
        return float("nan")
    order = np.argsort(scores)[::-1]
    tp = np.array(is_tp, dtype=float)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        p = precision[recall >= r]
        ap += (p.max() if p.size else 0.0) / 101
    return float(ap)


def compute(frames, conf):
    fps = video_fps()
    n_frames = len(frames)
    out = {}
    tracks = build_tracks(frames)
    for band in BANDS:
        tp = fp = fn = 0
        scores, flags = [], []
        n_gt = 0
        for f in frames:
            for j, b in enumerate(f["gt_band"]):
                if b != band:
                    continue
                n_gt += 1
                c = f["gt_hit_conf"][j]
                if c is not None and c >= conf:
                    tp += 1
                else:
                    fn += 1
            for (status, b), c in zip(f["pred_status"], f["conf"]):
                if b != band:
                    continue
                scores.append(c)
                flags.append(status == "tp")
                if status == "fp" and c >= conf:
                    fp += 1

        ttfd, missed = [], 0
        for tr in tracks:
            f0, j0 = tr[0]
            if f0["gt_band"][j0] != band:
                continue
            t0 = f0["idx"] / fps[f0["video"]]
            hit = next((f["idx"] / fps[f["video"]] for f, j in tr
                        if f["gt_hit_conf"][j] is not None and f["gt_hit_conf"][j] >= conf), None)
            if hit is None:
                missed += 1
            else:
                ttfd.append(hit - t0)

        out[band] = {
            "gt_boxes": n_gt,
            "tp": tp, "fp": fp, "fn": fn,
            "detection_rate": tp / (tp + fn) if tp + fn else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "false_alarms_per_min": fp * 60 / n_frames if n_frames else float("nan"),
            "time_to_first_detection_s": float(np.mean(ttfd)) if ttfd else float("nan"),
            "tracks": len(ttfd) + missed,
            "tracks_never_detected": missed,
            "map50": average_precision(scores, flags, n_gt),
        }
    out["n_frames"] = n_frames
    out["conf"] = conf
    return out


def evaluate(weights, split, conf=CONF, device=None, out_dir=None, log_path=None, imgsz=IMGSZ):
    frames = load_gt(split)
    predict(weights, frames, device, imgsz)
    match(frames)
    res = compute(frames, conf)
    res["weights"] = str(weights)
    res["split"] = split
    if out_dir is not None:
        out_dir = Path(out_dir)
        (out_dir / f"metrics_{split}.json").write_text(json.dumps(res, indent=2))
        log = Path(log_path) if log_path else ROOT / "runs" / "metrics_log.csv"
        log.parent.mkdir(parents=True, exist_ok=True)
        new = not log.exists()
        with log.open("a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["run", "split", "conf", "band", "detection_rate", "precision",
                            "false_alarms_per_min", "time_to_first_detection_s", "map50",
                            "tp", "fp", "fn"])
            for band in BANDS:
                m = res[band]
                w.writerow([out_dir.name, split, conf, band,
                            f"{m['detection_rate']:.3f}", f"{m['precision']:.3f}",
                            f"{m['false_alarms_per_min']:.2f}", f"{m['time_to_first_detection_s']:.2f}",
                            f"{m['map50']:.3f}", m["tp"], m["fp"], m["fn"]])
    return res


def print_table(res):
    print(f"{'metric':28s}" + "".join(f"{b:>12s}" for b in BANDS))
    for key, label in [("detection_rate", "Detection rate"), ("precision", "Precision"),
                       ("false_alarms_per_min", "False alarms / min"),
                       ("time_to_first_detection_s", "Time to first detection s"),
                       ("map50", "mAP@0.5")]:
        print(f"{label:28s}" + "".join(f"{res[b][key]:12.3f}" for b in BANDS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--device", default=None)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    args = ap.parse_args()
    res = evaluate(args.weights, args.split, args.conf, args.device,
                   out_dir=Path(args.weights).resolve().parent.parent, imgsz=args.imgsz)
    print_table(res)


if __name__ == "__main__":
    main()
