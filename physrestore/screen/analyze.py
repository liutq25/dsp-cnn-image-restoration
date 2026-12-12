"""Paired statistics from the published CSV or a new run. No Torch, GPU or datasets needed."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..prepare import read, save, digest
from . import DATA

METRICS = ("psnr", "ssim", "grad", "mae255", "de00")
BASE = ("input", "phys-nafnet", "esdnet")
CLEAN = ("texture", "natural", "slats")


def unit(r):
    if r["group"] == "dcid":
        return r["family"].rsplit("_", 1)[0]
    return r["family"]


def intervals(diffs, ids, seed):
    """Cluster bootstrap. Preserve all observations in each sampled unit, weight each image equally."""
    _, index = np.unique(ids, return_inverse=True)
    n = int(index.max()) + 1
    sums = np.zeros((n, diffs.shape[1]))
    np.add.at(sums, index, diffs)
    counts = np.bincount(index)
    selection = np.random.default_rng(seed).integers(n, size=(10000, n))
    means = sums[selection].sum(axis=1) / counts[selection].sum(axis=1, keepdims=True)
    return dict(zip(METRICS, np.quantile(means, [0.025, 0.975], axis=0).T.tolist(), strict=True))


def load_scores(folder):
    cfg = read(DATA / "protocol.json")
    info = read(folder / "run.json")
    manifest = read(DATA / "inputs.json")
    if (
        info["protocol"] != digest(DATA / "protocol.json")
        or info["scores"] != digest(folder / "scores.csv")
        or info["sets"] not in (["confirmation"], ["confirmation", "transfer", "clean"])
    ):
        raise ValueError("Protocol or score mismatch")
    rows = [r for k in info["sets"] for r in manifest[k]["rows"]]
    meta = {r["id"]: r for r in rows}
    if len(rows) != len(meta):
        raise ValueError("Repeated sample")
    records = defaultdict(dict)
    with (folder / "scores.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            k = r["id"]
            if any(meta[k][field] != r[field] for field in ("family", "group")):
                raise ValueError("Sample identity mismatch")
            key = (r["arm"], int(r["seed"]) if r["seed"] else None)
            if key in records[k]:
                raise ValueError("Repeated method for " + k)
            scores = [float(r[m]) for m in METRICS]
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite metric")
            records[k][key] = scores
    keys = {(arm, s) for arm in cfg["arms"] for s in cfg["seeds"]} | {(a, None) for a in BASE}
    if records.keys() != meta.keys() or any(set(v) != keys for v in records.values()):
        raise ValueError("Incomplete paired table")
    return cfg, rows, records


def paired(a, b, units, seed):
    diff = a - b
    per_image = diff.mean(axis=0)
    d = per_image[:, 0]
    return dict(
        mean=dict(zip(METRICS, per_image.mean(axis=0).tolist(), strict=True)),
        psnr_per_seed=diff[:, :, 0].mean(axis=1).tolist(),
        median_db=float(np.median(d)),
        wins=int((d > 1.0e-6).sum()),
        losses=int((d < -1.0e-6).sum()),
        bootstrap95=intervals(per_image, units, seed),
    )


def summarize(folder):
    cfg, rows, records = load_scores(folder)
    groups = list(dict.fromkeys(r["group"] for r in rows))
    if "slats" in groups:
        groups.append("clean")
    result = {}
    for g in groups:
        obs = [r for r in rows if r["group"] in (CLEAN if g == "clean" else (g,))]
        units = [unit(r) for r in obs]
        means, values, contrasts = {}, {}, {}
        for arm in (*BASE, *cfg["arms"]):
            seeds = [None] if arm in BASE else cfg["seeds"]
            arr = np.array([[records[r["id"]][arm, s] for r in obs] for s in seeds])
            values[arm] = arr
            entry = dict(zip(METRICS, arr.mean(axis=(0, 1)).tolist(), strict=True))
            entry["psnr_per_seed"] = arr[:, :, 0].mean(axis=1).tolist()
            if g in (*CLEAN, "clean"):
                entry["gt48_per_seed"] = (arr[:, :, 0] > 48).sum(axis=1).tolist()
                entry["gt52_per_seed"] = (arr[:, :, 0] > 52).sum(axis=1).tolist()
                entry["worst_psnr"] = float(arr[:, :, 0].min())
            means[arm] = entry
        for arm in ("scaled", "rgb", "input", "phys-nafnet", "esdnet"):
            contrasts[arm] = paired(values["native"], values[arm], units, cfg["base_seed"])
        result[g] = dict(n=len(obs), units=len(set(units)), methods=means, native_minus=contrasts)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DATA)
    parser.add_argument("--save", action="store_true", help="Write summary.json beside the CSV")
    args = parser.parse_args()
    report = summarize(args.run)
    if args.save:
        save(args.run / "summary.json", report)
    for label, r in report.items():
        print(label, r["n"], "images,", r["units"], "units")
        print("  PSNR", ", ".join(f"{k} {v['psnr']:.3f}" for k, v in r["methods"].items()))
        for name in ("scaled", "rgb"):
            rec = r["native_minus"][name]
            print(
                f"  native minus {name} {rec['mean']['psnr']:+.3f} dB",
                np.round(rec["bootstrap95"]["psnr"], 3),
                "seeds",
                np.round(rec["psnr_per_seed"], 3),
            )
