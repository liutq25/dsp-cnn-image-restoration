"""Independent matched-pair check of the frozen guard on 40 extra UHDM items."""

import argparse

import cv2
import numpy as np
import torch

from ..evaluate import measure
from ..native import center
from ..predict import load_model, restore
from ..prepare import digest, read, load, save, OUT
from . import DATA, WORK, WEIGHTS
from .fetch import audit_ids, local_path
from .guard import evidence


def verify():
    cfg = read(DATA / "audit_protocol.json")
    rows = read(DATA / "audit.json")["rows"]
    if (
        cfg["guard"] != digest(DATA / "guard.json")
        or cfg["weights"] != digest(WEIGHTS / "native_41.pt")
        or [r["family"] for r in rows] != audit_ids()
        or cfg["cutoff"] != read(DATA / "guard.json")["default"]
    ):
        raise ValueError("Audit changed")

    def hashes(items):
        return {r[k + "_sha256"] for r in items for k in ("input", "target")}

    others = [
        r
        for f in (DATA / "training.json", DATA / "confirmation.json", OUT / "results/split.json")
        for r in read(f)["rows"]
    ]
    if len(hashes(rows)) != 80 or hashes(rows) & hashes(others):
        raise ValueError("Overlapping image in audit")
    return rows


def table(records):
    stats = {}
    for role in ("input", "target"):
        rows = [r[role] for r in records]
        result = dict(
            center_accepted=sum(r["used"] for r in rows), full_accepted=sum(r["full"] for r in rows)
        )
        for arm in ("input", "native", "guarded"):
            values = np.array([r[arm]["psnr"] for r in rows])
            diff = values - np.array([r["input"]["psnr"] for r in rows])
            sample = np.random.default_rng(20261212).choice(diff, size=(10000, len(diff))).mean(axis=1)
            result[arm] = dict(
                psnr=float(values.mean()),
                ssim=float(np.mean([r[arm]["ssim"] for r in rows])),
                grad=float(np.mean([r[arm]["grad"] for r in rows])),
                gt48=int((values > 48).sum()),
                wins=int((diff > 1e-6).sum()),
                losses=int((diff < -1e-6).sum()),
                delta=float(diff.mean()),
                bootstrap95=np.quantile(sample, [0.025, 0.975]).tolist(),
            )
        stats[role] = result
    return stats


def run(device):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    cfg = read(DATA / "guard.json")
    raw = load_model("screen-native", device)
    guarded = load_model("screen-guarded", device)
    records = []
    for i, row in enumerate(verify()):
        record = dict(id=row["id"])
        patches = {}
        for role in ("input", "target"):
            path = local_path(row, role)
            if digest(path) != row[role + "_sha256"]:
                raise ValueError(f"Image mismatch {path}")
            rgb = load(path)
            score = evidence(rgb, cfg)
            record[role] = dict(full_score=score, full=score > cfg["thresholds"][cfg["default"]])
            patches[role] = center(rgb).astype(np.float32) / 255
        for role, x in patches.items():
            y, _ = restore(raw, x, "screen")
            z, info = restore(guarded, x, "screen")
            expected = x if info["abstained"] else y
            if not np.allclose(z, expected, rtol=0, atol=1e-6):
                raise ValueError("Unexpected guard output")
            ref = patches["target"]
            record[role].update(
                center_score=info["screen_score"],
                used=not info["abstained"],
                input=measure(x, ref),
                native=measure(y, ref),
                guarded=measure(z, ref),
            )
        records.append(record)
        if (i + 1) % 10 == 0:
            print(i + 1, "pairs checked", flush=True)
    result = dict(
        device=device, protocol=digest(DATA / "audit_protocol.json"), records=records, summary=table(records)
    )
    save(WORK / "audit_results.json", result)
    for key, row in result["summary"].items():
        print(key, row["center_accepted"], row["full_accepted"], row["guarded"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    run(parser.parse_args().device)
