import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_CFG = ROOT / "configs/yolo11-tiny-p2.yaml"
MAX_PARAMS = 500_000


def write_data_yaml(final: bool) -> Path:
    train = ["images/train", "images/gap", "images/valid"] if final else ["images/train"]
    path = DATA / ("vehicle_final.yaml" if final else "vehicle.yaml")
    path.write_text(
        f"path: {DATA}\n"
        f"train: [{', '.join(train)}]\n"
        "val: images/valid\n"
        "names:\n  0: vehicle\n"
    )
    return path


def count_params(model: YOLO) -> int:
    return sum(p.numel() for p in model.model.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=str(MODEL_CFG))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--name", default="tiny_p2")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    model = YOLO(args.cfg)
    n = count_params(model)
    print(f"detector parameters: {n:,}")
    assert n < MAX_PARAMS, f"{n:,} params >= {MAX_PARAMS:,} limit"
    if args.dry_run:
        return

    data_yaml = write_data_yaml(args.final)
    model.train(
        data=str(data_yaml),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "runs"),
        name=args.name + ("_final" if args.final else ""),
        pretrained=False,
        single_cls=True,
        patience=0 if args.final else 50,
        mosaic=1.0,
        scale=0.5,
        degrees=10.0,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        close_mosaic=20,
        seed=0,
        plots=True,
    )


if __name__ == "__main__":
    main()
