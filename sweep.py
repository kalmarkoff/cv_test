import csv
import gc
import json
import math
import time
import traceback
from itertools import product
from pathlib import Path

import torch

from metrics import BANDS, evaluate
from train import DEVICE, ROOT, train_one

OUT = ROOT / "sweep_results"

CFGS = [ROOT / "configs/yolo11-tiny-p2.yaml", ROOT / "configs/yolo11-tiny-p2-w25.yaml"]
IMGSZS = [960, 1280]
BATCHES = [8, 16]
SEEDS = [42, 7]
EPOCHS = [10, 20, 30]

SUMMARY_FIELDS = ["run", "cfg", "params", "imgsz", "batch", "batch_used", "seed", "epochs", "status", "minutes",
                  "score"] + [f"{b}_{k}" for b in BANDS for k in
                              ["detection_rate", "precision", "false_alarms_per_min",
                               "time_to_first_detection_s", "map50"]]


def score(res):
    vals = [res[b]["map50"] for b in BANDS]
    vals = [0.0 if (v is None or math.isnan(v)) else v for v in vals]
    return sum(vals) / len(vals)


def append_summary(row):
    path = OUT / "summary.csv"
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in SUMMARY_FIELDS})


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "sweep.log").open("a") as fh:
        fh.write(line + "\n")


def run(cfg, imgsz, batch, seed, epochs):
    name = f"{cfg.stem}_img{imgsz}_b{batch}_s{seed}_{epochs}ep"
    run_dir = OUT / "runs" / name
    done = run_dir / "metrics_valid.json"
    if done.exists():
        log(f"skip {name} (already done)")
        return json.loads(done.read_text())

    row = {"run": name, "cfg": cfg.stem, "imgsz": imgsz, "batch": batch, "seed": seed, "epochs": epochs}
    t0 = time.time()
    try:
        log(f"start {name}")
        kwargs = dict(cfg=cfg, epochs=epochs, seed=seed, batch=batch, imgsz=imgsz,
                      project=OUT / "runs", name=name, device=DEVICE)
        try:
            run_dir, params, batch_used = train_one(**kwargs)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            log(f"retry {name} with workers=0 after: {type(e).__name__}: {str(e)[:200]}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            run_dir, params, batch_used = train_one(workers=0, **kwargs)
        res = evaluate(run_dir / "weights" / "best.pt", "valid", device=DEVICE, out_dir=run_dir,
                       log_path=OUT / "metrics_log.csv", imgsz=imgsz)
        row.update(status="ok", params=params, batch_used=batch_used, score=f"{score(res):.4f}")
        for b in BANDS:
            for k in ["detection_rate", "precision", "false_alarms_per_min",
                      "time_to_first_detection_s", "map50"]:
                row[f"{b}_{k}"] = f"{res[b][k]:.4f}"
        log(f"done {name}: score {score(res):.4f}")
        return res
    except torch.cuda.OutOfMemoryError:
        row["status"] = "oom"
        log(f"OOM {name}")
        return None
    except Exception:
        row["status"] = "error"
        log(f"ERROR {name}\n{traceback.format_exc()}")
        return None
    finally:
        row["minutes"] = f"{(time.time() - t0) / 60:.1f}"
        append_summary(row)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"device {DEVICE}, cuda {torch.cuda.is_available()}, "
        f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")
    for cfg, imgsz, batch, seed in product(CFGS, IMGSZS, BATCHES, SEEDS):
        best = None
        for epochs in EPOCHS:
            res = run(cfg, imgsz, batch, seed, epochs)
            if res is None:
                break
            s = score(res)
            if best is not None and s <= best:
                log(f"no improvement at {epochs} epochs ({s:.4f} <= {best:.4f}), next config")
                break
            best = s
    log("sweep finished")


if __name__ == "__main__":
    main()
