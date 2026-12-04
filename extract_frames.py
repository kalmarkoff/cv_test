from pathlib import Path

import cv2

TRAIN_VIDEOS = ["8968356", "5382494", "8457857", "3405804"]
TEST_VIDEOS = ["13722965", "15008747"]

VIDEOS_DIR = Path("vids")
OUT_DIR = Path("data/images")

SAMPLE_FPS = {"train": 3, "test": 3}

JPEG_QUALITY = 95


def extract(video_name: str, split: str) -> int:
    matches = sorted((VIDEOS_DIR / split).glob(f"{video_name}*.mp4"))
    if not matches:
        print(f"[skip] no video for {video_name} in {VIDEOS_DIR / split}")
        return 0
    video_path = matches[0]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[skip] cannot open {video_path}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / SAMPLE_FPS[split]))

    out_dir = OUT_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_idx, saved = 0, 0
    while True:
        if not cap.grab():
            break
        if frame_idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                out_path = out_dir / f"{video_name}_{frame_idx:05d}.jpg"
                cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                saved += 1
        frame_idx += 1

    cap.release()
    print(f"[{split}] {video_name}: fps={fps:.2f}, frames={total}, step={step}, saved={saved}")
    return saved


def main():
    for name in TRAIN_VIDEOS:
        extract(name, "train")
    for name in TEST_VIDEOS:
        extract(name, "test")


if __name__ == "__main__":
    main()
