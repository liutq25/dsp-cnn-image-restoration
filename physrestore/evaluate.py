"""Evaluate every image at the same scale. Keep the clean controls separate."""
import argparse
import csv
from hashlib import sha256
import time

import numpy as np
import torch

from paper_v3.src.metrics_v3 import compute_ssim, compute_gradient_l1
from paper_v3.src.classical_baselines import wavelet_fft_destripe, vsnr_destripe_gpu
from .benchmark_data import cases
from .prepare import OUT, CACHE, digest, read, save
from .predict import load_model, forward
from .train import ARMS, SEED, synthesize_flicker_gpu, synthesize_moire_gpu

BASELINES = ("input", "wavelet", "vsnr", "arpenos", "drunet", "course", "esdnet")
METHODS = BASELINES + ARMS
CLEAN = ("natural", "texture", "slats")
FLICKER = ("rifle", "bricker", "compound")
DEST = OUT / "results"


def tensor(x, device):
    return torch.from_numpy(x).movedim(-1, 1).to(device)


@torch.inference_mode()
def predict(arm, inputs, flags, device, uid):
    def counted(model):
        return sum(p.numel() for p in model.parameters())
    if arm == "input":
        return inputs.copy(), 0
    if arm == "arpenos":
        info = read(CACHE/"arpenos.json")
        if info["inputs_sha256"] != uid or info["outputs_sha256"] != digest(CACHE/"arpenos.npy"):
            raise ValueError("Run physrestore.benchmark_data on this split first")
        return np.load(CACHE/"arpenos.npy"), 0
    if arm == "wavelet":
        return np.stack([wavelet_fft_destripe(x) for x in inputs]), 0
    if arm == "vsnr":
        return np.stack([vsnr_destripe_gpu(x, device=device) for x in inputs]), 0
    if arm == "course":
        from restore_rank2 import load_verified_backbone, infer, input_array, tensor_features
        m = load_verified_backbone("course", 511)[0]
        return np.stack([infer(m, tensor_features(input_array(x))) for x in inputs]), counted(m)
    if arm == "drunet":
        from restoration import Restorer
        dr = Restorer(device=device, threads=2)
        return np.stack([dr.denoise(x) for x in inputs]), counted(dr.model)
    if arm == "esdnet":
        from paper_v3.experiments.exp5_real import load_esdnet
        model = load_esdnet(device)
        parts = [model(tensor(x[None], device))[0].clamp(0, 1).movedim(1, -1).cpu().numpy() for x in inputs]
    else:
        model = load_model(arm, device)
        parts = [forward(model, inputs[i:i+4], flags[i:i+4]) for i in range(0, len(inputs), 4)]
    return np.concatenate(parts), counted(model)


def wave_reference(records, targets):
    # Isolate the known curved colour field BEFORE sensor noise and JPEG.
    ids = [i for i, r in enumerate(records) if r["group"] == "compound"]
    gen = torch.Generator().manual_seed(SEED+2)
    illum = synthesize_flicker_gpu(tensor(targets[ids], "cpu"), gen)
    wave = (synthesize_moire_gpu(illum, gen) - illum).movedim(1, -1).numpy()
    return dict(zip(ids, wave, strict=True))


def measure(pred, ref, wave=None):
    err = pred.astype(np.float64) - ref
    out = dict(psnr=float(-10*np.log10(max(np.mean(err**2), 1.e-10))),
               ssim=compute_ssim(pred, ref), grad=compute_gradient_l1(pred, ref),
               mae255=float(np.abs(err).mean()*255))
    if wave is not None:
        out["wave"] = float(abs(np.sum(err*wave))/np.sum(wave.astype(float)**2))
    return out


def summarize(records, table):
    summary = {}
    groups = list(dict.fromkeys(r["group"] for r in records)) + ["clean"]
    for group in groups:
        indices = [i for i, r in enumerate(records) if r["group"] in (CLEAN if group == "clean" else (group,))]
        by_method = {}
        for arm, results in table.items():
            scores = [results[i] for i in indices]
            by_method[arm] = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
            by_method[arm]["gt48"] = sum(s["psnr"] > 48 for s in scores)
            by_method[arm]["gt52"] = sum(s["psnr"] > 52 for s in scores)
            by_method[arm]["min_psnr"] = min(s["psnr"] for s in scores)
            by_method[arm]["wins_input"] = sum(s["psnr"] > table["input"][i]["psnr"]+1e-6
                                               for i, s in zip(indices, scores, strict=True))
        pairs = {}
        for rgb, phys in zip(ARMS[::2], ARMS[1::2], strict=True):
            if rgb not in table or phys not in table:
                continue
            diffs = np.asarray([table[phys][i]["psnr"] - table[rgb][i]["psnr"] for i in indices])
            d = dict(mean_db=float(diffs.mean()), wins=int((diffs > 1e-6).sum()),
                     losses=int((diffs < -1e-6).sum()))
            if group == "compound":
                rng = np.random.default_rng(SEED)
                sample = rng.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1)
                d["bootstrap_95"] = np.quantile(sample, [.025, .975]).tolist()
            pairs[rgb] = d
        summary[group] = dict(n=len(indices), methods=by_method, paired=pairs)
    return summary


def run(methods, device):
    torch.set_num_threads(2)
    records, inputs, targets = cases()
    uid = sha256(inputs.tobytes()).hexdigest()
    x, y = inputs.astype(np.float32)/255, targets.astype(np.float32)/255
    flags = [row["group"] in FLICKER for row in records]
    wave = wave_reference(records, y)
    table, counts = {}, {}
    trials = [read(DEST/(arm+".json")) for arm in methods if arm in ARMS]
    if len({(m["seed"], m["steps"], m["stream_sha256"]) for m in trials}) > 1:
        raise ValueError("Unmatched schedules")
    for arm in dict.fromkeys(("input", *methods)):
        start = time.perf_counter()
        pred, counts[arm] = predict(arm, x, flags, device, uid)
        if pred.shape != y.shape or not np.isfinite(pred).all() or pred.min() < 0 or pred.max() > 1:
            raise ValueError(f"Invalid predictions: {arm}")
        table[arm] = [measure(p, t, wave.get(i)) for i, (p, t) in enumerate(zip(pred, y, strict=True))]
        if arm != "arpenos":
            np.save(CACHE/(arm+".npy"), pred)
        print(arm, counts[arm], round(time.perf_counter()-start, 1), "s", flush=True)
    complete = tuple(table) == METHODS
    dest = DEST if complete else CACHE
    with (dest/"scores.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames="group id method psnr ssim grad mae255 wave".split(),
                                lineterminator="\n")
        writer.writeheader()
        for i, record in enumerate(records):
            for arm in table:
                writer.writerow(dict(group=record["group"], id=record["id"], method=arm, **table[arm][i]))
    stats = summarize(records, table)
    info = dict(device=device, parameters=counts, n=len(records), inputs_sha256=uid,
                targets_sha256=sha256(targets.tobytes()).hexdigest(),
                scores_sha256=digest(dest/"scores.csv"), results=stats)
    if "arpenos" in table:
        info["arpenos"] = read(CACHE/"arpenos.json")
    if trials:
        info["trials"] = {m["arm"]: m["weight_sha256"] for m in trials}
    save(dest/"benchmark.json", info)
    for group, item in stats.items():
        print(group, item["n"], " ".join(f"{r['psnr']:.3f}" for r in item["methods"].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    opt = parser.parse_args()
    run(opt.methods, opt.device)
