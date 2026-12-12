"""Matched training at two sampling scales, plus a native RGB control, with fixed seeds."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from .crops import pool
from . import DATA, WORK
from ..prepare import digest, read, save
from ..train import network


def schedule(rows, cfg, seed):
    rng = np.random.default_rng(seed)
    steps = cfg["steps"]
    groups = np.array([r["group"] for r in rows])

    def draws(ids, size):
        return np.concatenate([rng.permutation(ids) for _ in range(1 + size // len(ids))])[:size]

    pairs = [draws(np.flatnonzero(groups == g), steps * 2).reshape(steps, 2) for g in ("uhdm", "vdmoire")]
    ids = np.column_stack([*pairs, draws(np.arange(len(rows)), steps)])
    patch = rng.integers(cfg["crops"], size=ids.shape)
    flips = rng.integers(4, size=steps)
    key = sha256()
    for arr in (ids, patch, flips):
        key.update(arr.astype("<i8").tobytes())
    return ids, patch, flips, key.hexdigest()


def state_hash(model):
    state = sha256()
    for k, v in model.state_dict().items():
        state.update(k.encode())
        state.update(v.detach().cpu().contiguous().numpy().tobytes())
    return state.hexdigest()


def make_model(arm):
    if arm not in ("native", "scaled", "rgb"):
        raise ValueError(arm)
    return network("nafnet" if arm == "rgb" else "phys-nafnet")


def train(arm, seed, cfg, tensors, draws, folder, device):
    policy = cfg["optimizer"]
    torch.manual_seed(seed)
    model = make_model(arm)
    initial = state_hash(model)
    model.to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=policy["initial_lr"],
        weight_decay=policy["weight_decay"],
        fused=device == "cuda",
    )
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], eta_min=policy["final_lr"])
    native, scaled = tensors
    ids, patches, flips, signature = draws
    ids = torch.as_tensor(ids, device=device)
    patches = torch.as_tensor(patches, device=device)
    screen = torch.zeros((cfg["batch"], 1, 1, 1), dtype=torch.bool, device=device)
    stats = dict(
        arm=arm,
        seed=seed,
        updates=cfg["steps"],
        init_sha256=initial,
        schedule_sha256=signature,
        protocol_sha256=digest(DATA / "protocol.json"),
        crops_sha256=digest(DATA / "crops.json"),
        parameters=sum(p.numel() for p in model.parameters()),
        device=device,
        history=[],
    )
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = []
    for i in range(cfg["steps"]):
        index, loc = ids[i], patches[i]
        # The fifth example is always an uncorrupted reference crop, even in the thumbnail arm.
        if arm == "scaled":
            batch = scaled[index]
            batch[-1] = native[index[-1:], loc[-1:], 1].expand(2, -1, -1, -1)
        else:
            batch = native[index, loc]
            batch[-1, 0] = batch[-1, 1]
        axes = ((), (2,), (3,), (2, 3))[flips[i]]
        if axes:
            batch = batch.flip(axes)
        x, y = (batch.movedim(-1, 2).float() / 255).unbind(1)
        opt.zero_grad(set_to_none=True)
        error = model(x, screen, protect=False) - y
        # Do not penalize an exposure offset the zero-mean screen head cannot express.
        err = error - error.mean((-1, -2), keepdim=True)
        loss = err.abs().mean() + 0.15 * (err.diff(dim=-1).abs().mean() + err.diff(dim=-2).abs().mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        losses.append(loss.detach())
        if (i + 1) % 100 == 0 or i + 1 == cfg["steps"] or not i:
            avg = torch.stack(losses).mean().item()
            stats["history"].append(dict(step=i + 1, mean_loss=avg, n=len(losses)))
            losses.clear()
            print(seed, arm, i + 1, round(avg, 5), round(time.perf_counter() - start, 1), "s", flush=True)
    if device == "cuda":
        torch.cuda.synchronize()
        stats["allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    stats["seconds"] = time.perf_counter() - start
    weight = folder / f"{arm}_{seed}.pt"
    tmp = weight.with_suffix(".part")
    torch.save(model.cpu().state_dict(), tmp)
    tmp.replace(weight)
    stats["weight_sha256"] = digest(weight)
    save(weight.with_suffix(".json"), stats)


def run(folder, arms, seeds, device):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    rows, cfg, native, scaled = pool()
    tensors = tuple(torch.from_numpy(arr).to(device) for arr in (native, scaled))
    folder.mkdir(exist_ok=True, parents=True)
    for seed in seeds:
        draws = schedule(rows, cfg, seed)
        for arm in arms:
            weight = folder / f"{arm}_{seed}.pt"
            log = weight.with_suffix(".json")
            if weight.is_file() and log.is_file():
                saved = read(log)
                if (
                    saved["weight_sha256"] != digest(weight)
                    or saved["schedule_sha256"] != draws[-1]
                    or saved["protocol_sha256"] != digest(DATA / "protocol.json")
                    or saved["crops_sha256"] != digest(DATA / "crops.json")
                ):
                    raise ValueError(f"Changed checkpoint or schedule {weight}")
                print("Verified, already complete:", weight.name, flush=True)
                continue
            train(arm, seed, cfg, tensors, draws, folder, device)


if __name__ == "__main__":
    config = read(DATA / "protocol.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--arms", nargs="+", choices=config["arms"], default=config["arms"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=config["seeds"], default=config["seeds"])
    parser.add_argument("--folder", type=Path, default=WORK / "models")
    args = parser.parse_args()
    run(args.folder, args.arms, args.seeds, args.device)
