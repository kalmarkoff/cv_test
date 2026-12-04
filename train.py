import argparse
from pathlib import Path

from ultralytics import YOLO

from metrics import evaluate, print_table

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_CFG = ROOT / "configs/yolo11-tiny-p2.yaml"
MAX_PARAMS = 500_000

SEED = 42
BATCH_SIZE = 16
IMGSZ = 1280
PATIENCE = 10
DEVICE = "mps"
PROJECT = str(ROOT / "runs")
NAME = "yolo11_tiny_p2"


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
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    model = YOLO(MODEL_CFG)
    n = count_params(model)
    print(f"detector parameters: {n:,}")
    assert n < MAX_PARAMS, f"{n:,} params >= {MAX_PARAMS:,} limit"
    if args.dry_run:
        return

    run_name = f"{NAME}_{args.epochs}ep" + ("_final" if args.final else "")
    model.train(
        data=str(write_data_yaml(args.final)),
        imgsz=IMGSZ,
        epochs=args.epochs,
        batch=BATCH_SIZE,
        device=DEVICE,
        project=PROJECT,
        name=run_name,
        exist_ok=True,
        pretrained=False,
        single_cls=True,
        patience=0 if args.final else PATIENCE,
        seed=SEED,
        deterministic=True,
        mosaic=1.0,
        scale=0.5,
        degrees=10.0,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        close_mosaic=0,
        plots=True,
    )

    if not args.final:
        run_dir = Path(PROJECT) / run_name
        res = evaluate(run_dir / "weights" / "best.pt", "valid", device=DEVICE, out_dir=run_dir)
        print_table(res)


if __name__ == "__main__":
    main()
