"""Load a matched, screen-only checkpoint and check its training provenance."""

import torch

from ..prepare import digest, read
from ..train import network
from . import DATA, WEIGHTS


def checkpoint(arm, seed, device, folder=WEIGHTS):
    cfg = read(DATA / "protocol.json")
    if arm not in cfg["arms"] or seed not in cfg["seeds"]:
        raise ValueError("Unknown specialist")
    path = folder / f"{arm}_{seed}.pt"
    info = read(path.with_suffix(".json"))
    if (
        info["arm"] != arm
        or info["seed"] != seed
        or info["updates"] != cfg["steps"]
        or info["weight_sha256"] != digest(path)
        or info["protocol_sha256"] != digest(DATA / "protocol.json")
        or info["crops_sha256"] != digest(DATA / "crops.json")
    ):
        raise ValueError(f"Unexpected checkpoint or protocol for {path.name}")
    model = network("nafnet" if arm == "rgb" else "phys-nafnet")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.screen_only = True
    return model.eval().to(device, memory_format=torch.channels_last)
