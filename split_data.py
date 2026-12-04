import re
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEOS = ROOT / "vids/train"
VAL_FRACTION = 0.2
GAP_SEC = 3.0

DIRS = {
    ROOT / "data/images": [".jpg", ".json"],
    ROOT / "data/labels": [".txt"],
    ROOT / "data/labels_gdino_raw": [".txt"],
}


def video_fps(video: str) -> float:
    path = next(VIDEOS.glob(f"{video}*.mp4"))
    return float(re.search(r"(\d+)fps", path.name).group(1))


def main():
    if (ROOT / "data/images/valid").exists():
        raise SystemExit("data/images/valid already exists: split was done already")

    by_video = defaultdict(list)
    for img in (ROOT / "data/images/train").glob("*.jpg"):
        video, frame = img.stem.rsplit("_", 1)
        by_video[video].append((int(frame), img.stem))

    for video, frames in sorted(by_video.items()):
        frames.sort()
        n_val = max(1, round(len(frames) * VAL_FRACTION))
        val_start = frames[-n_val][0]
        gap = GAP_SEC * video_fps(video)

        dest = {stem: "valid" for _, stem in frames[-n_val:]}
        dest.update({stem: "gap" for f, stem in frames[:-n_val] if f >= val_start - gap})
        for stem, split in dest.items():
            for folder, exts in DIRS.items():
                (folder / split).mkdir(parents=True, exist_ok=True)
                for ext in exts:
                    src = folder / "train" / f"{stem}{ext}"
                    if src.exists():
                        shutil.move(str(src), str(folder / split / src.name))

        n_gap = sum(s == "gap" for s in dest.values())
        print(f"{video}: train {len(frames) - n_val - n_gap}, gap {n_gap}, valid {n_val}")


if __name__ == "__main__":
    main()
