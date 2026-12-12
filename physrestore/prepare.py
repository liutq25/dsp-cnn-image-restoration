"""Prepare a content-checked common image pool for training and evaluation."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "physrestore"
CACHE = ROOT / "results/my_physrestore"
SOURCES = ("rifle", "bricker", "uhdm", "vdmoire", "enrico")
SIZE = 128


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf8", newline="\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def test_digest(inputs, targets):
    h = sha256()
    for data in (inputs, targets):
        h.update(data.tobytes())
    return h.hexdigest()


def load(path, size=None):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    if size:
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def family(key, row, mothers):
    if key == "rifle":
        return mothers[row.get("scene") or row["scene_or_type"]]
    if key == "vdmoire":
        return re.search(r"v[0-9]{5}", row["input"])[0]
    if key == "bricker":
        return row.get("content_type") or row["scene_or_type"]
    return row.get("group_id", row["id"])


def prepare(source):
    cv2.setNumThreads(2)
    split = read(source)["splits"]
    cache = OUT / "results/rifle_parents.json"
    if not cache.exists():
        url = ("https://huggingface.co/api/datasets/Laborrrrrrrr/RIFLE/tree/"
               "7e58aa9f234cddc88ac17a0867dd4e56ebb725c4/4K/gt?limit=1000")
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        save(cache, {Path(item["path"]).stem: item["lfs"]["oid"]
                     for item in response.json() if item["type"] == "file"})
    mothers = read(cache)
    for row in split["rifle"]["test"]:
        if family("rifle", row, mothers) != row["parent_sha256"]:
            raise ValueError("RIFLE parent differs from manifest")
    clean = split["stage1_clean"]
    tests = {k: split[k]["test"] for k in SOURCES if split[k]["test"]}
    tests.update(dcid=split["dcid_test"], natural=clean["test_kodak_bsds"], texture=clean["test_rule_textures"])
    blocked = {k: {family(k, row, mothers) for part in ("val", "test") for row in split[k][part]}
               for k in SOURCES}
    inputs, targets, meta = [], [], []
    reserved = set()
    excluded = Counter()

    def add(key, row, part):
        target_path = ROOT / row.get("target", row.get("path"))
        target_hash = digest(target_path)
        if target_hash != row.get("target_sha256", row.get("sha256")):
            raise ValueError(f"Reference hash mismatch: {target_path}")
        path = ROOT / row.get("input", row.get("path"))
        inp_hash = digest(path)
        if inp_hash != row.get("input_sha256", row.get("sha256", inp_hash)):
            raise ValueError(f"Input hash mismatch: {path}")
        if part == "train":
            if key in blocked and family(key, row, mothers) in blocked[key]:
                excluded[key + "_group"] += 1
                return
            if {target_hash, inp_hash} & reserved:
                excluded[key + "_hash"] += 1
                return
        else:
            reserved.update([target_hash, inp_hash])
        if part == "val":
            return
        image = load(path, SIZE)
        inputs.append(image)
        targets.append(load(target_path, SIZE) if "input" in row else image)
        meta.append(dict(group=key, split=part, id=row["id"].replace("_v2_", "_"),
                         family=family(key, row, mothers).replace("_v2_", "_"),
                         input_sha256=inp_hash, target_sha256=target_hash))

    for key, rows in tests.items():
        for row in rows:
            add(key, row, "test")
    for key in SOURCES:
        for row in split[key]["val"]:
            add(key, row, "val")
    for row in clean["val"]:
        add("natural", row, "val")
    for key in SOURCES:
        for row in split[key]["train"]:
            add(key, row, "train")
    for row in clean["train"]:
        add("natural", row, "train")
    counts = Counter(r["split"] + "_" + r["group"] for r in meta)
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / "pool.npz"
    x, y = np.stack(inputs), np.stack(targets)
    np.savez(path, inputs=x, targets=y)
    ids = [i for i, r in enumerate(meta) if r["split"] == "test"]
    data = dict(rows=meta, counts=dict(counts), excluded=dict(excluded), size=SIZE,
                input_manifest_sha256=digest(source), pool_sha256=digest(path),
                test_sha256=test_digest(x[ids], y[ids]))
    save(OUT / "results/split.json", data)
    print(counts, excluded, flush=True)


def locate(rows, directories):
    needed = {r[k] for r in rows for k in ("input_sha256", "target_sha256")}
    lookup = {digest(p): p for p in ROOT.glob("kodim*.png")}
    lookup = {k: p for k, p in lookup.items() if k in needed}
    for root in directories:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                key = digest(path)
                if key in needed:
                    lookup[key] = path
        if needed == lookup.keys():
            break
    if needed != lookup.keys():
        missing = sorted(needed-lookup.keys())
        save(CACHE / "missing.json", missing)
        raise ValueError(f"Missing {len(missing)} source hashes. See {CACHE/'missing.json'}")
    return lookup


def replay(directories, test_only=False):
    """Rebuild the pinned pool by content, without a machine-specific manifest."""
    manifest = read(OUT/"results/split.json")
    rows = [r for r in manifest["rows"] if not test_only or r["split"] == "test"]
    lookup = locate(rows, directories)
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / "replay.npz"
    np.savez(path, **{name: np.stack([load(lookup[r[key]], SIZE) for r in rows])
                      for name, key in (("inputs", "input_sha256"), ("targets", "target_sha256"))})
    if test_only:
        with np.load(path) as data:
            valid = test_digest(data["inputs"], data["targets"]) == manifest["test_sha256"]
    else:
        valid = digest(path) == manifest["pool_sha256"]
    if not valid:
        raise ValueError("Decoded pool mismatch. Check NumPy and OpenCV versions.")
    path.replace(CACHE/("test.npz" if test_only else "pool.npz"))
    (CACHE / "missing.json").unlink(missing_ok=True)
    print("Verified", len(rows), "records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path)
    parser.add_argument("--from-images", type=Path, nargs="+")
    parser.add_argument("--test-only", action="store_true", help="Rebuild only the held-out inputs and targets")
    args = parser.parse_args()
    if bool(args.manifest) == bool(args.from_images):
        parser.error("Provide either a local manifest or --from-images folders")
    if args.from_images:
        replay(args.from_images, args.test_only)
    elif args.test_only:
        parser.error("--test-only requires --from-images")
    else:
        prepare(args.manifest)
