import json
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

from metrics import BANDS, compute, load_gt, match, predict
from render import frames as render_frames, video as render_video

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "final.json"
DOCS = ROOT / "docs"
SHOW_FRAMES = ["13722965_00300", "13722965_00600", "15008747_00200", "15008747_00700", "15008747_00900"]
LABELS = [("detection_rate", "Detection rate"), ("precision", "Precision"),
          ("false_alarms_per_min", "False alarms / min"),
          ("time_to_first_detection_s", "Time to first detection, s"), ("map50", "mAP@0.5")]


def md_table(res):
    lines = ["| Metric | " + " | ".join(BANDS) + " |", "|---|" + "---|" * len(BANDS)]
    for key, label in LABELS:
        lines.append(f"| {label} | " + " | ".join(f"{res[b][key]:.2f}" for b in BANDS) + " |")
    lines.append("| GT boxes | " + " | ".join(str(res[b]["gt_boxes"]) for b in BANDS) + " |")
    return "\n".join(lines)


def main():
    cfg = json.loads(FINAL.read_text())
    weights = ROOT / cfg["weights"]
    conf, imgsz = cfg["conf"], cfg["imgsz"]

    frames = load_gt("test")
    predict(weights, frames, None, imgsz)
    match(frames)
    overall = compute(frames, conf)
    by_clip = defaultdict(list)
    for f in frames:
        by_clip[f["video"]].append(f)
    per_clip = {v: compute(fs, conf) for v, fs in sorted(by_clip.items())}

    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "metrics_test.json").write_text(json.dumps({"overall": overall, "per_clip": per_clip}, indent=2))
    md = [f"Run `{cfg['run']}`, {cfg['params']:,} params, imgsz {imgsz}, conf {conf}", "",
          "Test (both eval clips):", "", md_table(overall)]
    for v, r in per_clip.items():
        md += ["", f"Clip {v}:", "", md_table(r)]
    (DOCS / "results_test.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    model = YOLO(str(weights))
    render_frames(model, "test", SHOW_FRAMES, conf, imgsz)
    for src in sorted((ROOT / "vids" / "test").glob("*.mp4")):
        render_video(model, src, DOCS / f"eval_{src.stem.split('_')[0]}.mp4", conf, imgsz, 1280, 0)


if __name__ == "__main__":
    main()
