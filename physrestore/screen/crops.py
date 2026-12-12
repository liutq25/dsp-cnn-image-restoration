"""Fixed original-pixel patches and whole-frame thumbnails, in the same pair order."""

import argparse
from collections import Counter
from hashlib import sha256

import cv2
import numpy as np

from .fetch import DATA, WORK, local_path, members
from ..prepare import OUT, digest, load, read, save


def validate():
    cfg = read(DATA / "protocol.json")
    if digest(DATA / "training.json") != cfg["training_sha256"]:
        raise ValueError("Training selection changed")
    rows = read(DATA / "training.json")["rows"]
    old = read(OUT / "results/split.json")["rows"]
    if [r["id"] for r in rows] != [r["id"] for r in old if members(r)] or Counter(
        r["group"] for r in rows
    ) != {"uhdm": 140, "vdmoire": 89}:
        raise ValueError("Wrong paired IDs")
    reserved = [r for r in old if r["split"] == "test"]
    if (DATA / "confirmation.json").exists():
        reserved.extend(read(DATA / "confirmation.json")["rows"])

    def hashes(records):
        return {r[k + "_sha256"] for r in records for k in ("input", "target")}

    def videos(records):
        return {r["family"] for r in records if r["group"] == "vdmoire"}

    if hashes(rows) & hashes(reserved) or videos(rows) & videos(reserved):
        raise ValueError("A test file or video appears in training")
    if len({r["input_sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training input")
    return rows, cfg


def boxes(h, w, side, count, rng):
    """Uniform quadrants with jitter. Apply the same coordinates to source and reference."""
    if min(h, w) < side or count % 4:
        raise ValueError("Invalid crop settings")
    for i in range(count):
        y = int((i % 2 + rng.random()) * 0.5 * (h - side + 1))
        x = int(((i // 2) % 2 + rng.random()) * 0.5 * (w - side + 1))
        yield y, x


def make_pool():
    cv2.setNumThreads(2)
    rows, cfg = validate()
    side, n = cfg["side"], cfg["crops"]
    seed = np.random.default_rng(cfg["base_seed"])
    native = np.empty((len(rows), n, 2, side, side, 3), np.uint8)
    scaled = np.empty((len(rows), 2, side, side, 3), np.uint8)
    coordinates = []
    for i, row in enumerate(rows):
        w, h = row["size"]
        coords = list(boxes(h, w, side, n, seed))
        coordinates.append(coords)
        for role, key in enumerate(("input", "target")):
            path = local_path(row, key)
            if digest(path) != row[key + "_sha256"]:
                raise ValueError(f"Changed original {path.name}")
            image = load(path)
            if image.shape != (h, w, 3):
                raise ValueError("Image shape changed")
            for k, (y, x) in enumerate(coords):
                native[i, k, role] = image[y : y + side, x : x + side]
            scaled[i, role] = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
        if (i + 1) % 40 == 0:
            print("Decoded", i + 1, "paired originals", flush=True)
    hashes = dict(
        native=sha256(memoryview(native)).hexdigest(),
        scaled=sha256(memoryview(scaled)).hexdigest(),
        coordinates=sha256(np.asarray(coordinates, dtype="<i4").tobytes()).hexdigest(),
    )
    record = DATA / "crops.json"
    if record.exists() and read(record) != hashes:
        raise ValueError("Decoded crops differ from stored hashes. Check OpenCV and NumPy.")
    if not record.exists():
        save(record, hashes)
    WORK.mkdir(exist_ok=True, parents=True)
    path = WORK / "patches.tmp.npz"
    np.savez(path, native=native, scaled=scaled)
    path.replace(WORK / "patches.npz")
    print("Prepared", len(rows), "pairs,", len(rows) * n, "native crops", flush=True)


def pool():
    rows, cfg = validate()
    uid = read(DATA / "crops.json")
    with np.load(WORK / "patches.npz") as db:
        native, scaled = db["native"], db["scaled"]
    for key, arr in (("native", native), ("scaled", scaled)):
        if sha256(memoryview(arr)).hexdigest() != uid[key]:
            raise ValueError("Training cache changed")
    return rows, cfg, native, scaled


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    make_pool()
