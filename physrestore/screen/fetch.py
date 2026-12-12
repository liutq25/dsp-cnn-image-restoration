"""Retrieve official training or confirmation JPEGs by verified ZIP ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import re
import struct
import threading
import time
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import zlib

from PIL import Image
import requests

from fetch_paired_moire import ARCHIVE, ARCHIVE_SIZE
from paper_v3.experiments.exp10_vdmoire_data import ArchiveTail, ARCHIVES, url
from ..prepare import ROOT, OUT, read, save, digest
from . import WORK, DATA

FILES = WORK / "originals"
THREAD = threading.local()
SOURCES = {"uhdm": (ARCHIVE, ARCHIVE_SIZE), **{d: (url(d), values[1]) for d, values in ARCHIVES.items()}}


def get_range(key, start, stop, attempt):
    uri, size = SOURCES[key]
    if not 0 <= start < stop <= size:
        raise ValueError("Invalid archive range")
    if not hasattr(THREAD, "client"):
        THREAD.client = requests.Session()
    client = THREAD.client
    client.trust_env = (attempt % 3) != 2
    hdr = {"Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity"}
    query = {} if not attempt else {"part": f"{start}-{stop-1}", "attempt": attempt}
    with client.get(uri, headers=hdr, params=query, timeout=(12, 40), stream=True) as response:
        if (
            response.status_code != 206
            or response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{size}"
        ):
            raise OSError(f"Range rejected by {key}: HTTP {response.status_code}")
        payload = response.content
        if len(payload) != stop - start:
            raise OSError("Short range")
        return payload


def directory(key):
    suffix = 6 * 1024 * 1024
    size = SOURCES[key][1]
    old = (
        ROOT / "data/realphoto_v2_train/uhdm_6mb_tail.bin"
        if key == "uhdm"
        else ROOT / f"data/exp10_vdmoire/{key}_zip_tail.bin"
    )
    path = WORK / (key + "_tail.bin")
    pinned = DATA / "training.json"
    expected = read(pinned)["directory_sha256"][key] if pinned.exists() else None
    for candidate in (path, old):
        if candidate.is_file() and candidate.stat().st_size == suffix:
            if expected is None or digest(candidate) == expected:
                return candidate.read_bytes()
    for attempt in range(4):
        try:
            binary = get_range(key, size - suffix, size, attempt)
            if expected and sha256(binary).hexdigest() != expected:
                raise ValueError(f"{key} archive changed")
            path.write_bytes(binary)
            return binary
        except (OSError, requests.RequestException):
            if attempt == 3:
                raise


def members(row):
    """Keep confirmation members separate from the two training paths."""
    if row["split"] in ("confirmation", "audit"):
        code = row["family"]
        if not re.fullmatch(r"\d{4}", code):
            raise ValueError("Invalid confirmation ID")
        return "uhdm", [f"test/test/{code}_{role}.jpg" for role in ("moire", "gt")]
    if row["split"] != "train":
        return
    k = row["id"]
    if m := re.fullmatch(r"uhdm_(pair_\d+)_(\d+)", k):
        prefix = f"train/train/{m[1]}/{m[2]}"
        return "uhdm", [prefix + "_moire.jpg", prefix + "_gt.jpg"]
    if m := re.fullmatch(r"vdmoire_(iphone|tcl)_(v\d+)", k):
        return m[1], [f"{m[1]}/train/{role}/{m[2]}_00030.jpg" for role in ("source", "target")]


def decode(key, meta, attempt):
    start = meta.header_offset
    end = start + meta.compress_size + 1024
    payload = get_range(key, start, end, attempt)
    if payload[:4] != b"PK\x03\x04":
        raise OSError("Bad ZIP header")
    n, e = struct.unpack_from("<HH", payload, 26)
    if payload[30 : 30 + n] != meta.filename.encode("ascii"):
        raise OSError("Member mismatch")
    data = payload[30 + n + e : 30 + n + e + meta.compress_size]
    if meta.compress_type == ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif meta.compress_type != ZIP_STORED:
        raise ValueError("Unsupported compression")
    if len(data) != meta.file_size or zlib.crc32(data) != meta.CRC:
        raise OSError("Bad member size or CRC")
    return data


def local_path(row, role):
    return FILES / (row["id"] + "_" + role + ".jpg")


def fetch(row, entries):
    key, names = members(row)
    result = {k: row[k] for k in ("id", "group", "family")}
    result["archive"] = key
    for role, name in zip(("input", "target"), names, strict=True):
        dest = local_path(row, role)
        meta = entries[key][name]
        if (
            not dest.is_file()
            or dest.stat().st_size != meta.file_size
            or zlib.crc32(dest.read_bytes()) != meta.CRC
        ):
            for attempt in range(5):
                try:
                    payload = decode(key, meta, attempt)
                    temp = dest.with_suffix(".part")
                    temp.write_bytes(payload)
                    temp.replace(dest)
                    break
                except (OSError, requests.RequestException, zlib.error) as exc:
                    if attempt == 4:
                        return {"failed": name, "error": type(exc).__name__}
                    time.sleep(attempt + 1)
        with Image.open(dest) as im:
            dims = list(im.size)
            im.verify()
        if "size" in result and result["size"] != dims:
            raise ValueError(f"Unpaired dimensions for {name}")
        result.update(size=dims)
        result[role + "_sha256"] = digest(dest)
        result[role] = name
    return result


def confirmation_ids():
    cfg = read(DATA / "protocol.json")
    candidates = {f"{i:04d}" for i in range(500)} - set(cfg["exclusion_ids"])
    ids = sorted(candidates, key=lambda k: sha256((cfg["salt"] + k).encode()).digest())[:32]
    if ids != cfg["confirmation"]:
        raise ValueError("Confirmation selection changed")
    return ids


def audit_ids():
    cfg = read(DATA / "protocol.json")
    audit = read(DATA / "audit_protocol.json")
    candidates = {f"{i:04d}" for i in range(500)} - set(cfg["exclusion_ids"] + cfg["confirmation"])
    ids = sorted(candidates, key=lambda k: sha256((audit["salt"] + k).encode()).digest())[:40]
    if ids != audit["ids"]:
        raise ValueError("Guard audit selection changed")
    return ids


def run(workers, confirmation=False, audit=False):
    FILES.mkdir(exist_ok=True, parents=True)
    split = read(OUT / "results/split.json")["rows"]
    group = "audit" if audit else "confirmation" if confirmation else "training"
    if audit or confirmation:
        rows = [
            dict(group=group, split=group, family=k, id=group + "_" + k)
            for k in (audit_ids() if audit else confirmation_ids())
        ]
    else:
        rows = [row for row in split if members(row)]
        if len(rows) != 229 or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Training selection changed")
    tables, checksums = {}, {}
    for key in ("uhdm",) if confirmation or audit else SOURCES:
        binary = directory(key)
        checksums[key] = sha256(binary).hexdigest()
        with ZipFile(ArchiveTail(binary, SOURCES[key][1] - len(binary))) as z:
            tables[key] = {m.filename: m for m in z.infolist()}
    retries = []
    output = []
    then = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, item in enumerate(pool.map(lambda row: fetch(row, tables), rows), 1):
            if "failed" in item:
                retries.append(item)
            else:
                output.append(item)
            if i % 10 == 0 or i in (1, len(rows)):
                print(
                    "Original pairs",
                    len(output),
                    "failed",
                    len(retries),
                    round(time.monotonic() - then, 1),
                    "s",
                    flush=True,
                )
    if retries:
        save(WORK / "retry.json", retries)
        raise RuntimeError("Incomplete retrieval, rerun the same command to resume.")
    locked = DATA / (group + ".json")
    data = dict(directory_sha256=checksums, rows=output)
    if locked.exists() and data != read(locked):
        raise ValueError("Original files disagree with the pinned manifest")
    if not locked.exists():
        save(locked, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--confirmation", action="store_true")
    group.add_argument("--audit", action="store_true")
    run(**vars(parser.parse_args()))
