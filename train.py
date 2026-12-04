import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

from metrics import evaluate, print_table

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_CFG = ROOT / "configs/yolo11-tiny-p2.yaml"
MAX_PARAMS = 500_000

SEED = 42
BATCH_SIZE = 16
IMGSZ = 1280
EPOCHS = 10
PATIENCE = 10
WORKERS = 2
PROJECT = ROOT / "runs"
NAME = "yolo11_tiny_p2"


def default_device():
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = default_device()


def write_data_yaml(final: bool) -> Path:
    train = ["images/train", "images/gap", "images/valid"] if final else ["images/train"]
    path = DATA / ("vehicle_final.yaml" if final else "vehicle.yaml")
    path.write_text(
        f"path: {DATA.as_posix()}\n"
        f"train: [{', '.join(train)}]\n"
        "val: images/valid\n"
        "names:\n  0: vehicle\n"
    )
    return path


def count_params(model: YOLO) -> int:
    return sum(p.numel() for p in model.model.parameters())


def train_one(cfg=MODEL_CFG, epochs=EPOCHS, seed=SEED, batch=BATCH_SIZE, imgsz=IMGSZ,
              project=PROJECT, name=NAME, device=DEVICE, final=False, workers=WORKERS):
    model = YOLO(str(cfg))
    n = count_params(model)
    assert n < MAX_PARAMS, f"{n:,} params >= {MAX_PARAMS:,} limit"
    model.train(
        data=str(write_data_yaml(final)),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
        workers=workers,
        project=str(project),
        name=name,
        exist_ok=True,
        pretrained=False,
        single_cls=True,
        patience=0 if final else PATIENCE,
        seed=seed,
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
    return Path(project) / name, n, model.trainer.batch_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        print(f"detector parameters: {count_params(YOLO(str(MODEL_CFG))):,}")
        return

    name = NAME + ("_final" if args.final else "")
    run_dir, _, _ = train_one(epochs=args.epochs, name=name, final=args.final)
    if not args.final:
        res = evaluate(run_dir / "weights" / "best.pt", "valid", device=DEVICE, out_dir=run_dir, imgsz=IMGSZ)
        print_table(res)


if __name__ == "__main__":
    main()
