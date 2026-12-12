"""Probe the optional explicit operator, auto routing and texture protection separately."""
import argparse
import warnings

import numpy as np
import torch
from real_sensor_artifacts import remove_rolling_shutter_banding
from paper_v3.src.structured_rank2 import estimate_structured_rank2
from .prepare import CACHE, OUT, save, read
from .evaluate import cases, CLEAN, FLICKER, measure, wave_reference
from .predict import forward, load_model
from .train import ARMS, SEED
from .router import choose


def probe(device):
    rows, inputs, _ = cases()
    picks = []
    images = []
    for i, (row, rgb) in enumerate(zip(rows, inputs, strict=True)):
        x = rgb.astype(np.float32)/255
        # The archived detector fills fully clipped rows using the unmasked median.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning,
                                    module="real_sensor_artifacts")
            _, info = remove_rolling_shutter_banding(x)
        item = dict(index=i, id=row["id"], group=row["group"], flicker=bool(info.get("accepted")))
        if row["group"] in (*CLEAN, "compound"):
            y, components, _ = estimate_structured_rank2(x, device=device)
            item["components"] = len(components)
        else:
            y = x
        images.append(np.clip(y, 0, 1))
        picks.append(item)
        if (i+1) % 25 == 0:
            print("routing", i+1, flush=True)
    save(CACHE/"decisions.json", picks)
    np.save(CACHE/"explicit.npy", np.array(images, np.float32))


def analyze(device):
    rows, inputs, targets = cases()
    picks = read(CACHE/"decisions.json")
    y = targets.astype(np.float32)/255
    x = inputs.astype(np.float32)/255
    fitted = np.load(CACHE/"explicit.npy")
    if [r["id"] for r in rows] != [r["id"] for r in picks]:
        raise ValueError("Probe dataset differs")
    flags = np.array([r["group"] in FLICKER for r in rows])
    for r, image in zip(picks, x, strict=True):
        r["old_detector"] = r.pop("flicker")
        selected, r["score"] = choose(image)
        r["auto_flicker"] = bool(selected and image.std() > 1e-6)
    auto = np.array([r["auto_flicker"] for r in picks])
    wave = wave_reference(rows, y)
    result = {}
    mixed_scores = []
    for arm in ARMS:
        model = load_model(arm, device)
        for scenario, source, mask, protect in (("standard", x, flags, True),
                                                ("auto", x, auto, True),
                                                ("without_gate", x, flags, False),
                                                ("explicit", fitted, flags, True)):
            inds = [i for i, r in enumerate(rows)
                    if scenario in ("standard", "auto") or r["group"] in CLEAN or
                    (scenario == "explicit" and r["group"] == "compound")]
            pred = np.concatenate([forward(model, source[batch], mask[batch], protect)
                                   for batch in (inds[j:j+4] for j in range(0, len(inds), 4))])
            groups = {}
            for idx, image in zip(inds, pred, strict=True):
                r = rows[idx]
                s = measure(image, y[idx], wave.get(idx))
                if scenario in ("standard", "explicit") and r["group"] == "compound":
                    mixed_scores.append(dict(arm=arm, scenario=scenario, id=r["id"], **s))
                groups.setdefault(r["group"], []).append(s)
                if r["group"] in CLEAN:
                    groups.setdefault("clean", []).append(s)
            stats = {}
            for group, scores in groups.items():
                stats[group] = {k: float(np.mean([r[k] for r in scores])) for k in scores[0]}
                stats[group]["gt48"] = sum(r["psnr"] > 48 for r in scores)
                stats[group]["gt52"] = sum(r["psnr"] > 52 for r in scores)
            result.setdefault(arm, {})[scenario] = stats
            print(arm, scenario, round(stats["clean"]["mae255"], 4), flush=True)
    paired = {}
    for arm in ARMS:
        before, after = [[r for r in mixed_scores if r["arm"] == arm and r["scenario"] == key]
                         for key in ("standard", "explicit")]
        assert [r["id"] for r in before] == [r["id"] for r in after]
        delta = np.array([b["psnr"] - a["psnr"] for a, b in zip(before, after, strict=True)])
        rng = np.random.default_rng(SEED)
        samples = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
        paired[arm] = dict(mean_db=float(delta.mean()), wins=int((delta > 1e-5).sum()),
                           losses=int((delta < -1e-5).sum()),
                           bootstrap_95=np.quantile(samples, [.025, .975]).tolist())
    save(OUT/"results/diagnostics.json", dict(decisions=picks, results=result, mixed=mixed_scores,
                                             explicit_minus_standard=paired))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "analyze"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    (probe if args.stage == "probe" else analyze)(args.device)
