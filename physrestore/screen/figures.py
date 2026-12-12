"""Reproduce the paired plot offline and optionally generate the local 32-image inspection sheet."""

import argparse
from pathlib import Path
from html import escape

from PIL import Image
import numpy as np

from . import DATA, WORK
from .analyze import load_scores


def draw(folder, output, font):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager

    if Path(font).exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"] = font
    plt.rcParams["axes.unicode_minus"] = False
    ink, teal, rust, grey = "#163550", "#00736C", "#B04827", "#536A7C"
    cfg, rows, records = load_scores(folder)
    ids = [r["id"] for r in rows if r["group"] == "confirmation"]

    def values(arm):
        return np.array([[records[k][arm, s][0] for s in cfg["seeds"]] for k in ids])

    scale = values("native") - values("scaled")
    prior = values("native") - values("rgb")
    order = scale.mean(axis=1).argsort()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
    fig.subplots_adjust(top=0.726, left=0.061, bottom=0.21, right=0.974, wspace=0.22)
    fig.text(0.025, 0.91, "同一批 32 张拍屏照片，分开看两种改动", fontsize=20, color=ink, weight="bold")
    fig.text(
        0.025,
        0.831,
        "每个点代表一张图，细线表示三个随机种子的最小值与最大值。纵轴为 PSNR 差值（dB）。",
        fontsize=12,
        color=grey,
    )
    for ax, arr, title in zip(
        axes, (scale, prior), ("原尺寸裁片 − 缩小整图", "加入物理先验 − 仅用 RGB"), strict=True
    ):
        a = arr[order]
        x = np.arange(1, len(a) + 1)
        mu = a.mean(axis=1)
        ax.set_title(title + f"    平均 {mu.mean():+.3f} dB", fontsize=13, color=ink, loc="left", pad=9)
        ax.axhline(0, color=ink, lw=1)
        ax.vlines(x, a.min(axis=1), a.max(axis=1), color="#87A2B1", lw=1.6)
        ax.scatter(x, mu, c=np.where(mu >= 0, teal, rust), s=26, zorder=4)
        ax.set_xticks((1, 8, 16, 24, 32))
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", colors=grey, labelsize=10, length=0, pad=6)
        ax.grid(axis="y", color="#DFE6EC", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.set_xlim(0.3, 32.7)
        if ax is axes[0]:
            ax.set_ylim(-0.35, max(8, a.max() + 0.4))
    fig.text(
        0.025,
        0.046,
        "两图的横轴顺序一致，按左图平均增益从低到高排列。左图固定先验，右图固定原尺寸裁片。两图纵轴范围不同。",
        color=grey,
        fontsize=11,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def gallery(folder):
    from .data import cache

    cfg, _, records = load_scores(folder)
    rows, x, y = cache("confirmation")
    out = folder / "inspection"
    out.mkdir(parents=True, exist_ok=True)
    methods = {
        "input": "原图",
        "scaled_41": "缩小训练",
        "rgb_41": "原尺寸 RGB",
        "native_41": "原尺寸加先验",
        "esdnet": "ESDNet",
        "target": "干净参考",
    }
    preds = {
        a: np.load(folder / (a + ".npy"), mmap_mode="r") for a in methods if a not in ("input", "target")
    }
    preds.update(input=x, target=y)

    def gain(k):
        return float(np.mean([records[k]["native", s][0] - records[k]["scaled", s][0] for s in cfg["seeds"]]))

    blocks = []
    for i in sorted(range(len(rows)), key=lambda j: gain(rows[j]["id"])):
        k = rows[i]["id"]
        tiles = []
        for arm, title in methods.items():
            img = preds[arm][i]
            fn = f"{k}_{arm}.png"
            Image.fromarray(np.rint(img * 255).astype(np.uint8)).save(out / fn)
            if arm != "target":
                key = (arm[:-3], 41) if arm.endswith("_41") else (arm, None)
                psnr = records[k][key][0]
                actual = -10 * np.log10(max(float(((img.astype(float) - y[i]) ** 2).mean()), 1.0e-10))
                if abs(psnr - actual) > 1.0e-5:
                    raise ValueError("Stale image " + fn)
                title += f" · {psnr:.2f} dB"
            tiles.append(
                f'<figure><img loading="lazy" src="{fn}" alt="{escape(title)}"><figcaption>{title}</figcaption></figure>'
            )
        blocks.append(
            f'<h2>UHDM {rows[i]["family"]}　{gain(k):+.3f} dB</h2><section>' + "".join(tiles) + "</section>"
        )
    (out / "index.html").write_text(
        """<!doctype html><meta charset="utf-8"><title>32 组原尺寸拍屏对照</title>
<style>body{font:16px/1.5 "Microsoft YaHei",sans-serif;color:#193752;margin:2rem}
section{display:flex;gap:12px;overflow:auto}figure{margin:0}h2{color:#006860;font-size:18px}img{width:256px}</style>
<h1>32 组原尺寸拍屏对照</h1>
<p>每张取中央 256 × 256 像素。按原尺寸先验组相对缩小训练组的三次平均增益升序排列。图下分数只对应图中这次输出，训练模型固定种子 41。</p>"""
        + "\n".join(blocks),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=WORK / "paired.png")
    parser.add_argument(
        "--gallery", action="store_true", help="Also create an inspection sheet from a local score run"
    )
    parser.add_argument("--font", default="C:/Windows/Fonts/msyh.ttc")
    args = parser.parse_args()
    draw(args.run, args.output, args.font)
    if args.gallery:
        if args.run.resolve() == DATA.resolve():
            parser.error("--gallery requires --run results/my_pixelstudy/primary or the full run")
        gallery(args.run)
