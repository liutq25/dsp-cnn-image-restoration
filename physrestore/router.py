"""Fit a small scene selector on training images only. The score is not a calibrated probability."""
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .prepare import OUT, read, save

PATH = OUT/"results/router.json"


def features(rgb):
    x = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
    y = x @ [.2126, .7152, .0722]
    z = np.log(.01+y**2.2)
    v = [y.mean(), y.std(), (y < .15).mean(), (y > .9).mean(), np.std(x-y[..., None])]
    for axis in (0, 1):
        p = z.mean(axis=axis)
        spec = np.abs(np.fft.rfft(p-p.mean()))/len(p)
        d = np.diff(z, axis=1-axis)
        stripes = np.abs(d.mean(axis=axis))
        v.extend([spec[2:28].max(), np.linalg.norm(spec[2:28]), np.linalg.norm(spec[28:]),
                  stripes.mean(), stripes.std(), np.abs(d).mean(), np.std(d),
                  stripes.mean()/(np.abs(d).mean()+1e-4), np.abs(np.diff(y, axis=axis)).mean()])
    return np.array(v)


def fit():
    import torch
    from .train import pool, degrade, SEED
    torch.set_num_threads(2)
    rows, x, _ = pool()
    keep = [i for i, r in enumerate(rows) if r["split"] == "train"]
    groups = [rows[i]["group"] for i in keep]
    clean = x[keep][np.array(groups) == "natural"]
    samples = np.concatenate([x[keep], degrade(clean, SEED, True), degrade(clean, SEED+1, False)])
    y = np.isin(groups+["compound"]*len(clean)+["waves"]*len(clean),
                ["bricker", "rifle", "compound"]).astype(float)
    data = np.stack([features(a.astype(np.float32)/255) for a in samples])
    mean, scale = data.mean(0), data.std(0).clip(1.e-6)
    design = np.column_stack([np.ones(len(data)), (data-mean)/scale])

    def loss(beta):
        logits = design @ beta
        value = np.sum(np.logaddexp(0, logits) - y*logits) + .5*np.sum(beta[1:]**2)
        grad = design.T @ (expit(logits)-y)
        grad[1:] += beta[1:]
        return value, grad

    result = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    save(PATH, dict(mean=mean.tolist(), scale=scale.tolist(), beta=result.x.tolist(),
                    threshold=.5, n=len(y), positives=int(y.sum()), pool_sha256=read(OUT/"results/split.json")["pool_sha256"]))
    print("Training cases:", len(y))


def choose(image):
    cfg = read(PATH)
    standardized = (features(image)-cfg["mean"])/cfg["scale"]
    score = float(expit(np.r_[1., standardized] @ cfg["beta"]))
    return score >= cfg["threshold"], score


if __name__ == "__main__":
    fit()
