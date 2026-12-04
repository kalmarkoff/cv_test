import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from metrics import CONF, IMGSZ, band_of

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "docs"

GT_COLOR = (0, 255, 0)
BAND_COLORS = {"0-200m": (0, 140, 255), "200-400m": (255, 0, 255), None: (160, 160, 160)}


def draw_pred(img, boxes, confs):
    long_side = max(img.shape[:2])
    thick = max(2, long_side // 800)
    for (x1, y1, x2, y2), c in zip(boxes, confs):
        color = BAND_COLORS[band_of([x1, y1, x2, y2], long_side)]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
        cv2.putText(img, f"{c:.2f}", (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * thick, color, max(1, thick // 2))


def draw_gt(img, txt):
    h, w = img.shape[:2]
    thick = max(2, max(h, w) // 800)
    if not txt.exists():
        return
    for line in txt.read_text().split("\n"):
        if not line.strip():
            continue
        _, xc, yc, bw, bh = map(float, line.split())
        cv2.rectangle(img, (int((xc - bw / 2) * w), int((yc - bh / 2) * h)),
                      (int((xc + bw / 2) * w), int((yc + bh / 2) * h)), GT_COLOR, max(1, thick // 2))


def legend(img, text):
    scale = max(img.shape[:2]) / 1500
    cv2.putText(img, text, (20, int(50 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                max(2, int(3 * scale)))


def frames(model, split, stems, conf, imgsz):
    out = OUT / "eval_frames"
    out.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        img = cv2.imread(str(DATA / "images" / split / f"{stem}.jpg"))
        if img is None:
            print(f"skip {stem}: not found in data/images/{split}")
            continue
        r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
        draw_gt(img, DATA / "labels" / split / f"{stem}.txt")
        draw_pred(img, r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist())
        legend(img, "green: ground truth | orange: pred 0-200 m | magenta: pred 200-400 m")
        cv2.imwrite(str(out / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(out / f"{stem}.jpg")


def video(model, src, dst, conf, imgsz, max_side, max_seconds):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = max_side / max(w, h)
    size = (int(w * s) // 2 * 2, int(h * s) // 2 * 2)
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    while True:
        ok, img = cap.read()
        if not ok or (max_seconds and n >= max_seconds * fps):
            break
        r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
        draw_pred(img, r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist())
        legend(img, f"detections: {len(r.boxes)} | orange 0-200 m | magenta 200-400 m")
        writer.write(cv2.resize(img, size))
        n += 1
    writer.release()
    print(dst, n, "frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--frames", nargs="*", default=[])
    ap.add_argument("--split", default="test")
    ap.add_argument("--video", nargs="*", default=[])
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--max-seconds", type=float, default=0)
    args = ap.parse_args()

    model = YOLO(args.weights)
    if args.frames:
        frames(model, args.split, args.frames, args.conf, args.imgsz)
    for src in args.video:
        src = Path(src)
        video(model, src, OUT / f"eval_{src.stem.split('_')[0]}.mp4", args.conf, args.imgsz,
              args.max_side, args.max_seconds)


if __name__ == "__main__":
    main()
