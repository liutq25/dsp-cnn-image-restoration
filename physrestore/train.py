"""Train paired compact backbones with the same inputs, updates and initial weights."""
import argparse
from hashlib import sha256
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .models import Restorer
from .prepare import OUT, CACHE, read, save, digest
from .waves import synthesize_flicker_gpu, synthesize_moire_gpu

SEED = 12122026
ARMS = ("nafnet", "phys-nafnet", "restormer", "phys-restormer")


def network(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return Restorer(arm.removeprefix("phys-"), arm.startswith("phys-"))


def degrade(images, seed, mixed):
    """Reproducible curved waves, optional flicker, shot and read noise, actual JPEG coding."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    if mixed:
        x = synthesize_flicker_gpu(x, gen)
    x = synthesize_moire_gpu(x, gen).permute(0, 2, 3, 1).numpy()
    photons = rng.uniform(150, 800, (len(x), 1, 1, 1))
    y = rng.poisson(x * photons) / photons + rng.normal(0, .008, x.shape)
    decoded = []
    for rgb in np.rint(255 * y.clip(0, 1)).astype(np.uint8):
        quality = int(rng.integers(65, 96))
        ok, jpg = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        decoded.append(cv2.imdecode(jpg, cv2.IMREAD_COLOR)[..., ::-1])
    return np.stack(decoded)


def pool():
    manifest = read(OUT / "results/split.json")
    path = CACHE / "pool.npz"
    if digest(path) != manifest["pool_sha256"]:
        raise ValueError("Training pool changed. Run physrestore.prepare again.")
    with np.load(path) as data:
        return manifest["rows"], data["inputs"], data["targets"]


def training_data(steps, device):
    rows, inputs, targets = pool()
    ids = [i for i, row in enumerate(rows) if row["split"] == "train"]
    images, labels = inputs[ids], targets[ids]
    groups = np.array([rows[i]["group"] for i in ids])
    flicker = np.flatnonzero(np.isin(groups, ["bricker", "rifle"]))
    screens = np.flatnonzero(np.isin(groups, ["vdmoire", "uhdm", "enrico"]))
    clean = np.flatnonzero(groups == "natural")
    offset = len(images)
    mixed = degrade(images[clean], SEED, True)
    waves = degrade(images[clean], SEED+1, False)
    images = np.concatenate([images, mixed, waves])
    labels = np.concatenate([labels, labels[clean], labels[clean]])
    rng = np.random.default_rng(SEED)

    def draws(indices, n):
        return np.concatenate([rng.permutation(indices) for _ in range(1+n//len(indices))])[:n]

    schedule = np.column_stack([draws(flicker, steps), draws(screens, steps*2).reshape(-1, 2),
                                draws(clean, steps), draws(np.arange(len(clean)), steps)+offset,
                                draws(np.arange(len(clean)), steps)+offset+len(clean)])
    augmentation = rng.integers(0, 4, size=steps)
    uid = sha256()
    for item in (images, labels, schedule, augmentation):
        uid.update(item.tobytes())
    def tensor(array):
        return torch.from_numpy(array).to(device).permute(0, 3, 1, 2)
    return tensor(images), tensor(labels), torch.tensor(schedule, device=device), augmentation, uid.hexdigest()


def train(arm, steps, data, device):
    torch.manual_seed(SEED)
    model = network(arm).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0004, weight_decay=.0001, fused=device=="cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00002)
    images, labels, schedule, aug, stream = data
    mask = torch.tensor([True, False, False, False, True, False], device=device)[:, None, None, None]
    stats = dict(arm=arm, seed=SEED, steps=steps, batch=6, resolution=128, lr=.0004, device=device,
                 parameters=sum(p.numel() for p in model.parameters()), stream_sha256=stream, history=[])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step, indices in enumerate(schedule, 1):
        x = images[indices].float() / 255
        y = labels[indices].float() / 255
        axes = ((), (2,), (3,), (2, 3))[aug[step-1]]
        if axes:
            x, y = x.flip(axes), y.flip(axes)
        optimizer.zero_grad(set_to_none=True)
        pred = model(x, mask, protect=False)
        error = pred - y
        loss = error.abs().mean() + .15 * (error.diff(dim=-1).abs().mean() + error.diff(dim=-2).abs().mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0 or step == steps:
            stats["history"].append([step, loss.item()])
            print(arm, step, round(loss.item(), 5), round(time.perf_counter()-start, 1), flush=True)
    stats["seconds"] = time.perf_counter()-start
    if device == "cuda":
        stats["peak_MiB"] = torch.cuda.max_memory_allocated()/2**20
    folder = OUT / "weights"
    folder.mkdir(exist_ok=True)
    dest = folder / (arm + ".pt")
    tmp = dest.with_suffix(".part")
    torch.save(model.cpu().state_dict(), tmp)
    tmp.replace(dest)
    stats["weight_sha256"] = digest(dest)
    save(OUT / "results" / (arm + ".json"), stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch = training_data(args.steps, device)
    for arm in args.arms:
        train(arm, args.steps, batch, device)
