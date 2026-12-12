"""Exploratory image-level abstention. Fit and set cutoffs on separate training families only."""

import argparse
from hashlib import sha256

import cv2
import numpy as np
from scipy.optimize import minimize

from ..prepare import read, save, digest
from . import DATA, WORK

CUTOFF = "99"
PATH = DATA / "guard.json"


def features(rgb):
    """Compare colour and brightness detail at three scales, in 8-bit intensity units."""
    x = np.asarray(rgb, np.float32)
    y = x @ np.array([0.299, 0.587, 0.114], np.float32)
    z = np.stack([y, x[..., 0] - x[..., 1], x[..., 2] - x[..., 1]], axis=2)
    stats = []
    for sigma in (1.0, 2.0, 5.0):
        blurred = cv2.GaussianBlur(z, (0, 0), sigma)
        d = z - blurred
        z = blurred
        lum = d[..., 0]
        colour = d[..., 1:]
        sigma_y = float(np.sqrt(np.mean(lum**2) + 0.01))
        sigma_c = float(np.sqrt(np.mean(colour**2) + 0.01))
        correlation = np.linalg.norm((lum[..., None] * colour).mean((0, 1))) / (sigma_c * sigma_y)
        stats.extend(
            [
                np.log(sigma_y),
                np.log(sigma_c),
                correlation,
                np.mean(np.abs(lum)) / sigma_y,
                np.mean(np.abs(colour)) / sigma_c,
                np.mean(colour[..., 0] * colour[..., 1]) / sigma_c**2,
            ]
        )
    return np.array(stats, np.float64)


def calibration(row):
    # Both devices recording the same video stay together.
    key = ("guard/" + row["group"] + "/" + row["family"]).encode()
    return int.from_bytes(sha256(key).digest()[:4], "big") % 5 == 0


def fit():
    from .crops import pool

    rows, _, crops, scaled = pool()
    fit_rows, labels, held, kept = [], [], [], []
    for i, row in enumerate(rows):
        hold = calibration(row)
        if hold:
            kept.append(row["id"])
        for a, b in crops[i, :12]:
            if hold:
                held.append(features(b))
            else:
                fit_rows.extend([features(a), features(b)])
                labels.extend([1, 0])
        if hold:
            held.append(features(scaled[i, 1]))
        else:
            fit_rows.append(features(scaled[i, 1]))
            labels.append(0)
    arr, y = np.array(fit_rows), np.array(labels)
    mu, sig = arr.mean(0), arr.std(0).clip(1e-6)
    x = np.column_stack([np.ones(len(y)), (arr - mu) / sig])

    def loss(w):
        t = x @ w
        v = np.sum(np.logaddexp(0, t) - y * t) + 0.5 * (w[1:] @ w[1:])
        g = x.T @ (1 / (1 + np.exp(-t)) - y)
        g[1:] += w[1:]
        return v, g

    result = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise ValueError(str(result.message))
    w = result.x
    control = (np.array(held) - mu) / sig @ w[1:] + w[0]
    thresholds = {str(q): float(np.percentile(control, q, method="higher")) for q in (90, 95, 99)}
    cfg = dict(
        fit_pairs=len(rows) - len(kept),
        fit_examples=len(y),
        fit_positive=int(y.sum()),
        calibration_ids=kept,
        calibration_examples=len(held),
        mean=mu.tolist(),
        std=sig.tolist(),
        coef=w.tolist(),
        thresholds=thresholds,
        default=CUTOFF,
        crops=digest(DATA / "crops.json"),
    )
    save(WORK / "guard.json", cfg)
    print("Fit", len(y), "examples. Calibration references", len(held), thresholds)


def evidence(image, cfg):
    """Single raw decision score, averaged over up to 25 original-scale tiles."""
    h, w = image.shape[:2]
    if min(h, w) < 128:
        return None

    def offsets(length):
        return (
            np.linspace(0, length - 128, num=min(5, length // 128), dtype=int)
            if length >= 256
            else [(length - 128) // 2]
        )

    rows = [features(image[y : y + 128, x : x + 128]) for y in offsets(h) for x in offsets(w)]
    normalized = (np.mean(rows, axis=0) - cfg["mean"]) / cfg["std"]
    return float(np.r_[1.0, normalized] @ cfg["coef"])


def decision(image):
    cfg = read(PATH)
    if cfg["crops"] != digest(DATA / "crops.json"):
        raise ValueError("Guard training cache mismatch")
    value = evidence(np.rint(image * 255).astype(np.uint8), cfg)
    return value is not None and value > cfg["thresholds"][CUTOFF], value


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    cv2.setNumThreads(2)
    fit()
