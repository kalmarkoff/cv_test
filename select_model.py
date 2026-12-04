import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from metrics import BANDS, compute, load_gt, match, predict

ROOT = Path(__file__).resolve().parent
SWEEP = ROOT / "sweep_results"
FINAL = ROOT / "final.json"
WEIGHTS = ROOT / "weights" / "best.pt"
CONF_GRID = [round(c, 2) for c in np.arange(0.05, 0.71, 0.05)]


def f1(m):
    p, r = m["precision"], m["detection_rate"]
    if np.isnan(p) or np.isnan(r) or p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def pick_run():
    rows = [r for r in csv.DictReader((SWEEP / "summary.csv").open()) if r["status"] == "ok"]
    best = max(rows, key=lambda r: float(r["score"]))
    return best, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    best, rows = pick_run()
    if args.run:
        best = next(r for r in rows if r["run"] == args.run)
    run_dir = SWEEP / "runs" / best["run"]
    weights = run_dir / "weights" / "best.pt"
    imgsz = int(best["imgsz"])
    print(f"selected on valid: {best['run']} (score {best['score']})")

    frames = load_gt("valid")
    predict(weights, frames, args.device, imgsz)
    match(frames)
    table = []
    for conf in CONF_GRID:
        res = compute(frames, conf)
        table.append((float(np.mean([f1(res[b]) for b in BANDS])), conf, res))
        print(f"conf {conf:.2f}  " + "  ".join(
            f"{b}: DR {res[b]['detection_rate']:.3f} P {res[b]['precision']:.3f}" for b in BANDS))
    score, conf, res = max(table, key=lambda t: t[0])
    print(f"chosen conf {conf:.2f} (mean F1 over bands on valid {score:.3f})")

    train_args = dict(line.split(": ", 1) for line in (run_dir / "args.yaml").read_text().splitlines() if ": " in line)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(weights, WEIGHTS)
    FINAL.write_text(json.dumps({
        "run": best["run"],
        "cfg": best["cfg"],
        "params": int(best["params"]),
        "imgsz": imgsz,
        "batch": int(best["batch_used"] or best["batch"]),
        "seed": int(best["seed"]),
        "epochs": int(train_args["epochs"]),
        "conf": conf,
        "weights": str(WEIGHTS.relative_to(ROOT)),
        "valid": {b: res[b] for b in BANDS},
    }, indent=2))
    print(f"wrote {FINAL.name} and {WEIGHTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
