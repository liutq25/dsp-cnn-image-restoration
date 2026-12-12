"""Run the first paired seed on eight fixed, unpaired screen/texture photographs."""

import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from ..prepare import CACHE, OUT, read, save, digest, load
from ..predict import neural
from . import DATA, WEIGHTS, WORK
from .inference import checkpoint

LABELS = {
    "input": "手机原图",
    "scaled": "缩小整图训练",
    "rgb": "原尺寸训练 · RGB",
    "native": "原尺寸训练 · 加先验",
}
INK, TEAL = "#153044", "#00685f"


def metrics(im, original):
    """Descriptive only. Lower colour variation or higher contrast need not indicate restoration."""
    rgb = im.astype(np.float32)
    chroma = np.stack((rgb[..., 0] - rgb[..., 1], rgb[..., 2] - rgb[..., 1]), axis=-1)
    luma = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    grad = (np.abs(np.diff(luma, axis=0)).mean() + np.abs(np.diff(luma, axis=1)).mean()) / 2
    return dict(
        change_mae255=float(np.abs(rgb - original).mean()),
        chroma_std=float(np.sqrt(chroma.var(axis=(0, 1)).mean())),
        luma_step=float(grad),
    )


def montage(crops, title, font):
    side = crops[0].width
    pad = 10
    text_size = max(16, int(side * 0.059))
    upper = int(text_size * 4.5)
    sheet = Image.new("RGB", ((side + pad) * 4 + pad, upper + side + pad), "white")
    draw = ImageDraw.Draw(sheet)
    face = ImageFont.truetype(font, text_size)
    draw.text(
        (pad, 4),
        title + "    /    同位置原像素裁剪",
        font=ImageFont.truetype(font, int(text_size * 1.28)),
        fill=INK,
    )
    for k, (label, im) in enumerate(zip(LABELS.values(), crops, strict=True)):
        start = pad + k * (side + pad)
        draw.text((start, upper - int(text_size * 1.65)), label, font=face, fill=TEAL if k == 3 else INK)
        sheet.paste(im, (start, upper))
    return sheet


def run(device, font, source, folder):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    seed = read(DATA / "protocol.json")["seeds"][0]
    models = {a: checkpoint(a, seed, device, folder) for a in LABELS if a != "input"}
    out = WORK / "team"
    results, links = [], []
    for row in read(OUT / "results/team.json")[:8]:
        key = row["id"]
        meta = row["methods"]["input"]
        l, t, side = meta["crop"]
        target = out / key
        target.mkdir(parents=True, exist_ok=True)
        path = source / key / "input.png"
        original = load(path)
        if digest(path) != meta["output"]:
            # PNG compression varies between Pillow releases. Compare encoded pixels if available.
            pixel_manifest = DATA / "team.json"
            if not pixel_manifest.exists():
                raise ValueError("Unknown source " + key)
            if sha256(original.tobytes()).hexdigest() != read(pixel_manifest)[int(key) - 1]["pixels"]:
                raise ValueError("Changed pixels " + key)
        x = original.astype(np.float32) / 255
        crops = []
        values = {}
        for name in LABELS:
            y = x if name == "input" else neural(models[name], x, False)
            if y.shape != x.shape or not np.isfinite(y).all():
                raise ValueError("Bad image " + key)
            im = Image.fromarray(np.rint(y * 255).astype(np.uint8))
            im.save(target / (name + ".png"))
            crop = im.crop((l, t, l + side, t + side))
            crops.append(crop)
            values[name] = metrics(np.asarray(crop), original[t : t + side, l : l + side])
            values[name]["output_sha256"] = digest(target / (name + ".png"))
        chart = montage(crops, key + "  " + row["name"], font)
        chart.save(out / (key + ".png"))
        results.append(
            dict(
                id=key,
                name=row["name"],
                crop=meta["crop"],
                seed=seed,
                pixels=sha256(original.tobytes()).hexdigest(),
                figure_sha256=digest(out / (key + ".png")),
                measures=values,
            )
        )
        links.append(
            f'<h2>{key} {row["name"]}</h2>'
            + "　".join(f'<a href="{key}/{name}.png">{label}</a>' for name, label in LABELS.items())
            + f'<p><a href="{key}.png"><img src="{key}.png" style="max-width:100%"></a></p>'
        )
        print(key, row["name"], flush=True)
    save(out / "team.json", results)
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>拍屏实验</title>'
        "<h1>原尺寸训练与缩小整图训练</h1><p>点击列名查看整图，点击四联图查看原像素裁剪。"
        "团队样例均无干净参考，不能据此计算恢复分数。</p>" + "\n".join(links),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default="C:/Windows/Fonts/msyh.ttc")
    parser.add_argument("--source", type=Path, default=CACHE / "gallery")
    parser.add_argument("--folder", type=Path, default=WEIGHTS)
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    run(**vars(parser.parse_args()))
