"""Audit one decision per image. Report abstention, clean false triggers and net gains."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from . import DATA, WORK
from .analyze import load_scores, METRICS
from .data import cache
from .guard import evidence
from ..prepare import read, save, digest, load, CACHE


def collect(cfg, full, team):
    obs = []
    for name in ["confirmation", "transfer", "clean"] if full else ["confirmation"]:
        rows, x, y = cache(name)
        for row, a, b in zip(rows, x, y, strict=True):
            value = evidence(np.rint(a * 255), cfg)
            paired = evidence(np.rint(b * 255), cfg) if name != "clean" else None
            obs.append(dict(id=row["id"], group=row["group"], value=value, reference=paired))
    examples = {}
    if team:
        for row in read(DATA / "team.json"):
            pixels = load(CACHE / "gallery" / row["id"] / "input.png")
            if sha256(pixels.tobytes()).hexdigest() != row["pixels"]:
                raise ValueError("Team pixels changed for " + row["id"])
            examples[row["id"]] = evidence(pixels, cfg)
    return dict(samples=obs, team=examples)


def summarize(cfg, decisions, folder=DATA):
    setup, rows, scores = load_scores(folder)
    meta = {r["id"]: r for r in rows}
    groups = defaultdict(list)
    for r in decisions["samples"]:
        if r["group"] != meta[r["id"]]["group"]:
            raise ValueError("Group mismatch")
        groups[r["group"]].append(r)
        if r["reference"] is None:
            groups["clean"].append(r)
    results = {}
    for label, cutoff in cfg["thresholds"].items():
        result = {}
        for name, items in groups.items():
            deltas, psnrs, absolute = [], [], []
            chosen = [r["value"] > cutoff for r in items]
            for r, apply in zip(items, chosen, strict=True):
                d = scores[r["id"]]
                pred = [d["native", seed] if apply else d["input", None] for seed in setup["seeds"]]
                deltas.append(np.mean(pred, axis=0) - d["input", None])
                absolute.append(np.mean(pred, axis=0))
                psnrs.append(np.array(pred)[:, 0])
            changes = np.array(deltas)
            row = dict(
                n=len(items),
                used=sum(chosen),
                wins=int((changes[:, 0] > 1e-6).sum()),
                losses=int((changes[:, 0] < -1e-6).sum()),
                deltas=dict(zip(METRICS, changes.mean(axis=0).tolist(), strict=True)),
                scores=dict(zip(METRICS, np.mean(absolute, axis=0).tolist(), strict=True)),
            )
            if items[0]["reference"] is not None:
                row["triggers_on_reference"] = sum(r["reference"] > cutoff for r in items)
            else:
                row["gt48"] = (np.array(psnrs) > 48).sum(axis=0).tolist()
            result[name] = row
        result["team_used"] = [k for k, v in decisions["team"].items() if v is not None and v > cutoff]
        results[label] = result
    return results


def run(path, full, team):
    cv2.setNumThreads(2)
    cfg = read(path)
    data = collect(cfg, full, team)
    data["guard_sha256"] = digest(path)
    data["summary"] = summarize(cfg, data)
    save(WORK / ("safety.json" if full else "safety_primary.json"), data)
    for label, table in data["summary"].items():
        print(label, table["team_used"])
        for name in ("confirmation", "uhdm", "vdmoire", "dcid", "clean"):
            if name not in table:
                continue
            row = table[name]
            print(
                name,
                row["used"],
                row["n"],
                round(row["deltas"]["psnr"], 3),
                row.get("gt48", row.get("triggers_on_reference")),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DATA / "guard.json")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--team", action="store_true")
    run(**vars(parser.parse_args()))
