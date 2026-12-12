"""Verified prediction. Mode selection is separate from the matched network comparison."""
import cv2
import numpy as np
import torch

from .prepare import OUT, read, digest
from .train import network


def load_model(arm, device):
    if arm in ("screen-native", "screen-rgb", "screen-guarded"):
        from .screen.inference import checkpoint
        model = checkpoint("rgb" if arm=="screen-rgb" else "native", 41, device)
        model.screen_guard = arm == "screen-guarded"
        return model
    net = network(arm)
    path = OUT / "weights" / (arm + ".pt")
    record = read(OUT / "results" / (arm + ".json"))
    if digest(path) != record["weight_sha256"]:
        raise ValueError(f"Weight checksum failed for {arm}")
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().to(device, memory_format=torch.channels_last)


@torch.inference_mode()
def forward(model, x, flicker, protect=True):
    device = next(model.parameters()).device
    tensor = torch.from_numpy(np.ascontiguousarray(x)).movedim(-1, 1).to(device)
    mask = torch.as_tensor(flicker, device=device, dtype=torch.bool).reshape(-1, 1, 1, 1)
    pred = model(tensor, mask, protect=protect).clamp(0, 1)
    return pred.movedim(1, -1).cpu().numpy()


def neural(model, image, flicker, protect=True):
    """Use overlapping tiles, plus a thumbnail residual only for the mixed-task networks."""
    native = getattr(model, "screen_only", False)
    if native and flicker:
        raise ValueError("Screen-only model cannot estimate flicker")
    h, w = image.shape[:2]
    tile = 256
    if max(h, w) <= tile:
        return forward(model, image[None], [flicker], protect)[0]
    if not native:
        small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
        correction = forward(model, small[None], [flicker], protect)[0] - small
    result = np.zeros_like(image)
    weight = np.zeros((h, w, 1), np.float32)
    def offsets(length):
        return sorted(set(min(n, max(0, length-tile)) for n in range(0, length, 192)))
    window = np.outer(np.hanning(min(h, tile)), np.hanning(min(w, tile)))
    window = np.maximum(window[..., None], .005).astype(np.float32)
    for y in offsets(h):
        for x in offsets(w):
            crop = np.s_[y:y+tile, x:x+tile]
            patch = image[crop]
            residual = forward(model, patch[None], [flicker], protect)[0] - patch
            result[crop] += window * residual
            weight[crop] += window
    result /= weight
    if not native:
        result *= .5
        result += .5 * cv2.resize(correction, (w, h), interpolation=cv2.INTER_LINEAR)
    if not flicker:
        result -= result.mean((0, 1), keepdims=True)
    return np.clip(image + result, 0, 1)


def restore(model, image, mode, *, fit_periodic=False):
    if getattr(model, "screen_only", False) and (mode != "screen" or fit_periodic):
        raise ValueError("Screen specialists require --mode screen without --fit-periodic")
    if mode not in ("auto", "screen", "flicker", "periodic"):
        raise ValueError(mode)
    h, w = image.shape[:2]
    device = next(model.parameters()).device
    info = {"requested": mode, "periodic_components": 0}
    if getattr(model, "screen_guard", False):
        from .screen.guard import decision
        use_screen, value = decision(image)
        info["screen_score"] = value
        info["abstained"] = not use_screen
        if not use_screen:
            info["selected"] = "identity"
            return image.copy(), info
    if mode == "auto":
        from .router import choose
        use_flicker, info["flicker_score"] = choose(image)
        mode = "flicker" if use_flicker and image.std() > 1e-6 else "screen"
    if mode == "periodic" or fit_periodic:
        if min(h, w) < 64 or max(h, w) > 1024:
            raise ValueError("Use a crop with sides between 64 and 1024 pixels for periodic fitting.")
        from paper_v3.src.structured_rank2 import estimate_structured_rank2
        image, components, _ = estimate_structured_rank2(image, device=str(device))
        info["periodic_components"] = len(components)
        image = np.clip(image, 0, 1).astype(np.float32)
    info["selected"] = mode
    return neural(model, image, mode == "flicker"), info
