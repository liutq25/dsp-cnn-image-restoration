"""Draw the paired-effect plot offline and recreate both endpoints of the synthetic comparison."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from .predict import forward, load_model
from .prepare import CACHE, OUT, read, save, digest
from .train import ARMS

DATA = OUT/"results"
NAMES = ["NAFNet", "Phys-NAFNet", "Restormer", "Phys-Restormer"]
COLORS = ["#33628e", "#107969", "#33628e", "#107969"]


def plot():
    d = read(DATA/"diagnostics.json")
    fig, ax = plt.subplots(figsize=(10, 3.7), layout="constrained")
    ax.set_title("显式条纹拟合对四个固定后端的影响", loc="left", fontsize=17, pad=18, color="#17344a")
    ax.axvline(0, color="#abbccc", lw=1.1)
    for i, arm in enumerate(ARMS):
        r = d["explicit_minus_standard"][arm]
        l, h = r["bootstrap_95"]
        z = r["mean_db"]
        ax.plot([l,h], [i,i], color=COLORS[i], lw=3)
        ax.scatter([z],[i], color=COLORS[i], s=90, zorder=5)
        ax.text(.403,i,f"{z:+.3f}   [{l:.3f}, {h:.3f}]", va="center", color=COLORS[i], fontsize=12)
    ax.set(yticks=range(4), yticklabels=NAMES, ylim=(3.6,-.6), xlim=(-.015,.65), xticks=[0,.1,.2,.3,.4])
    ax.tick_params(length=0, labelsize=12)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("开启拟合后 PSNR 的平均变化（dB）及 95% 配对自举区间，28 张复合仿真图", fontsize=11, labelpad=10)
    fig.savefig(DATA/"gain.png", dpi=170, facecolor="white")
    plt.close(fig)


def extremes(device):
    from .benchmark_data import cases
    from .evaluate import measure
    torch.set_num_threads(2)
    rows, inputs, targets = cases()
    if read(DATA/"benchmark.json")["scores_sha256"] != digest(DATA/"scores.csv"):
        raise ValueError("Changed scores")
    with (DATA/"scores.csv").open(encoding="utf8", newline="") as stream:
        scores = list(csv.DictReader(stream))
    sel = {z["id"]: z for z in read(DATA/"diagnostics.json")["mixed"]
           if z["arm"] == "phys-restormer" and z["scenario"] == "explicit"}
    ranking = []
    for i, r in enumerate(rows):
        if r["group"] == "compound":
            k = r["id"]
            vals = {s["method"]: float(s["psnr"]) for s in scores if s["id"] == k}
            top = max(("wavelet","vsnr","arpenos"), key=vals.get)
            ranking.append(dict(index=i, id=k, top=top, gap=sel[k]["psnr"]-vals[top],
                                combined=sel[k]["psnr"], **vals))
    ranking.sort(key=lambda r: r["gap"])
    save(DATA/"ranking.json", dict(wins=sum(r["gap"]>0 for r in ranking),
         mean_db=float(np.mean([r["gap"] for r in ranking])), cases=ranking))
    model = load_model("phys-restormer", device)
    def cached(name, i):
        return np.load(CACHE/(name+".npy"), mmap_mode="r")[i]
    fig, axes = plt.subplots(2, 5, figsize=(13.6, 6.45))
    for j, rec in enumerate([ranking[-1], ranking[0]]):
        i = rec["index"]
        reference = targets[i].astype(np.float32)/255
        filtered = cached("explicit",i).copy()
        result = forward(model, filtered[None], [True])[0]
        top = rec["top"]
        data = [cached("input",i), cached(top,i), cached("restormer",i), result, reference]
        if j == 0:
            Image.fromarray(inputs[i]).save(DATA/"example.png")
            Image.fromarray(np.rint(255*result).astype(np.uint8)).save(DATA/"restored.png")
        for ax, image, label, key in zip(axes[j], data,
                ["输入", {"arpenos":"ARPENOS", "vsnr":"VSNR", "wavelet":"小波 + FFT"}[top],
                 "Restormer", "拟合 + Phys-Restormer", "参考图"],
                ["input",top,"restormer","combined",None], strict=True):
            if key:
                score = measure(image, reference)["psnr"]
                np.testing.assert_allclose(score, rec[key], atol=.002, rtol=0)
                caption = f"{score:.2f} dB"
            else:
                caption = f"相对最强传统对照 {rec['gap']:+.2f} dB"
            ax.imshow(image, interpolation="nearest")
            ax.set_title(label, fontsize=13, color="#193448")
            ax.set_xlabel(caption, fontsize=12, color="#106c60" if key=="combined" else "#193448")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=.015, right=.985, bottom=.06, top=.94, wspace=.055, hspace=.26)
    fig.savefig(DATA/"extremes.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extremes", action="store_true", help="Requires local test pool and cached predictions")
    parser.add_argument("--font", default="Microsoft YaHei")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    plt.rcParams["font.family"] = args.font
    plot()
    if args.extremes:
        extremes(args.device)
