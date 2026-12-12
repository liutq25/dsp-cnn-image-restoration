"""Evaluate pinned checkpoints and baselines. Save predictions for the 32 new centers locally."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from paper_v3.src.metrics_v3 import compute_ciede2000
from ..evaluate import measure, predict
from ..prepare import digest, read, save
from ..predict import forward
from . import DATA, WORK, WEIGHTS
from .data import cache
from .inference import checkpoint

BASE = ("input", "phys-nafnet", "esdnet")


def configurations(folder):
    cfg = read(DATA / "protocol.json")
    for method in BASE:
        yield method, None, ""
    for seed in cfg["seeds"]:
        logs = [read(folder / f"{arm}_{seed}.json") for arm in cfg["arms"]]
        if len({(s["init_sha256"], s["schedule_sha256"], s["parameters"]) for s in logs}) != 1:
            raise ValueError("Mismatched training for " + str(seed))
        for arm, log in zip(cfg["arms"], logs, strict=True):
            yield arm, seed, log["weight_sha256"]


def score(name, device, folder, out):
    rows, x, y = cache(name)
    table = []
    for arm, seed, _ in configurations(folder):
        key = arm if seed is None else f"{arm}_{seed}"
        if seed is None:
            pred, _ = predict(arm, x, [False] * len(x), device, None)
        else:
            model = checkpoint(arm, seed, device, folder)
            pred = np.concatenate(
                [forward(model, b, [False] * len(b)) for b in (x[i : i + 4] for i in range(0, len(x), 4))]
            )
            del model
        if pred.shape != y.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid {name} {key}")
        if name == "confirmation" and (seed is None or seed == 41):
            np.save(out / (key + ".npy"), pred)
        records = []
        for row, image, target in zip(rows, pred, y, strict=True):
            values = measure(image, target)
            values["de00"] = compute_ciede2000(image, target)
            records.append(dict(**row, arm=arm, seed=seed, **values))
        table.extend(records)
        print(name, key, round(float(np.mean([r["psnr"] for r in records])), 4), flush=True)
    return table


def run(device, folder, full):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    out = WORK / ("full" if full else "primary")
    out.mkdir(exist_ok=True, parents=True)
    inputs = ["confirmation", "transfer", "clean"] if full else ["confirmation"]
    table = []
    for name in inputs:
        table.extend(score(name, device, folder, out))
        path = out / "scores.csv"
        with path.with_suffix(".tmp").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        path.with_suffix(".tmp").replace(path)
    save(
        out / "run.json",
        dict(
            device=device,
            torch=str(torch.__version__),
            sets=inputs,
            protocol=digest(DATA / "protocol.json"),
            scores=digest(path),
            weights={f"{a}_{s}": w for a, s, w in configurations(folder) if w},
        ),
    )
    print("Scores:", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--folder", type=Path, default=WEIGHTS)
    parser.add_argument("--full", action="store_true", help="Also run transfer and clean experiments")
    run(**vars(parser.parse_args()))
