"""Decode the reserved samples and, optionally, the earlier transfer and safety sets."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ..prepare import OUT, digest, load, locate, read, save, test_digest
from ..native import center
from .fetch import DATA, WORK, confirmation_ids, local_path
from .crops import validate

TRANSFER = ("uhdm", "vdmoire", "dcid")
CLEAN = ("natural", "texture", "slats")


def selection():
    train, _ = validate()
    old = read(OUT / "results/split.json")["rows"]
    new = read(DATA / "confirmation.json")["rows"]
    if [r["family"] for r in new] != confirmation_ids():
        raise ValueError("Confirmation order changed")

    def hashes(rows):
        return {r[k + "_sha256"] for r in rows for k in ("input", "target")}

    if len(hashes(new)) != 64 or hashes(new) & hashes(old + train):
        raise ValueError("Confirmation overlaps training or earlier pools")
    transfer = [r for r in old if r["split"] == "test" and r["group"] in TRANSFER]
    return new, transfer


def paired(rows, paths=None):
    decoded = []
    for row in rows:
        images = []
        shape = None
        for role in ("input", "target"):
            sha = row[role + "_sha256"]
            if paths is None:
                path = local_path(row, role)
                if digest(path) != sha:
                    raise ValueError(f"Unexpected test file {path.name}")
            else:
                path = paths[sha]
            image = load(path)
            if shape is not None and shape != image.shape:
                raise ValueError(f"Unpaired shape {row['id']}")
            shape = image.shape
            images.append(center(image).copy())
        decoded.append(images)
    return np.stack(decoded, axis=1)


def write(name, rows, x, y):
    manifest = dict(
        rows=[{k: r[k] for k in ("id", "family", "group")} for r in rows], sha256=test_digest(x, y)
    )
    WORK.mkdir(exist_ok=True, parents=True)
    np.savez(WORK / (name + ".npz"), x=x, y=y)
    save(WORK / (name + ".json"), manifest)
    print(name, Counter(r["group"] for r in rows), manifest["sha256"], flush=True)


def build(roots):
    cv2.setNumThreads(2)
    new, old = selection()
    write("confirmation", new, *paired(new))
    if roots:
        write("transfer", old, *paired(old, locate(old, roots)))
        from ..benchmark_data import cases

        records, x, y = cases()
        ids = [i for i, r in enumerate(records) if r["group"] in CLEAN]
        if len(ids) != 48 or not np.array_equal(x[ids], y[ids]):
            raise ValueError("Clean controls changed")
        write("clean", [records[i] for i in ids], x[ids], y[ids])


def cache(name):
    manifest = read(WORK / (name + ".json"))
    with np.load(WORK / (name + ".npz")) as db:
        x, y = db["x"], db["y"]
    if manifest["sha256"] != test_digest(x, y) or x.shape != y.shape or len(x) != len(manifest["rows"]):
        raise ValueError(f"Corrupt {name} cache")
    published = DATA / "inputs.json"
    if published.exists() and read(published)[name] != manifest:
        raise ValueError(f"Changed images or order in {name}. Check data and OpenCV.")
    return manifest["rows"], x.astype(np.float32) / 255, y.astype(np.float32) / 255


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transfer",
        nargs="+",
        type=Path,
        help="Directories containing 159 old test pairs. Requires old test cache for clean controls.",
    )
    build(parser.parse_args().transfer)
