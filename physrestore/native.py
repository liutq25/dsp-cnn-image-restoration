"""Check screen transfer on a fixed, unresized 256-pixel centre crop per pair."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .prepare import OUT, load, locate, read, save
from .evaluate import ARMS, measure, predict


def center(image):
    h, w = image.shape[:2]
    if min(h, w) < 256:
        raise ValueError("Image too small for native probe")
    return image[h//2-128:h//2+128, w//2-128:w//2+128]


def check(roots, device):
    torch.set_num_threads(2)
    rows = [r for r in read(OUT/"results/split.json")["rows"]
            if r["split"] == "test" and r["group"] in ("uhdm", "vdmoire", "dcid")]
    paths = locate(rows, roots)
    pairs = []
    for row in rows:
        x, y = [load(paths[row[k]]) for k in ("input_sha256", "target_sha256")]
        if x.shape != y.shape:
            raise ValueError(row["id"])
        pairs.append((center(x).copy(), center(y).copy()))
    x, y = np.stack(pairs, axis=1).astype(np.float32)/255
    records = [dict(group=r["group"], id=r["id"], scores={}) for r in rows]
    summary = {}
    for method in ("input", "esdnet", *ARMS):
        pred, _ = predict(method, x, [False]*len(x), device, None)
        if not np.isfinite(pred).all():
            raise ValueError(method)
        for record, im, target in zip(records, pred, y, strict=True):
            record["scores"][method] = measure(im, target)
        for group in ("uhdm", "vdmoire", "dcid"):
            data = [r["scores"][method] for r in records if r["group"] == group]
            summary.setdefault(group, {})[method] = {k: float(np.mean([s[k] for s in data])) for k in data[0]}
        print(method, *(round(g[method]["psnr"], 3) for g in summary.values()), flush=True)
    save(OUT/"results/native.json", dict(device=device, side=256, results=summary, records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    check(args.roots, args.device)
