"""Full-resolution team comparisons with identical fixed crops across methods."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from paper_v3.src.classical_baselines import wavelet_fft_destripe
from .prepare import ROOT, OUT, CACHE, digest, read, save, load
from .predict import neural, load_model
from .train import ARMS

NAMES = ("投影文字", "北极熊屏摄", "鲨鱼屏摄", "系统设置", "衬衫织纹", "SQL 代码",
         "文件管理器", "笔记本屏幕", "手写笔记", "超市货架（输入已经处理）")
LABELS = dict(zip(ARMS, ("NAFNet", "Phys-NAFNet", "Restormer", "Phys-Restormer"), strict=True))
DIR = CACHE / "gallery"


def sources(path):
    if path.is_dir():
        return {digest(p): p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    rows = read(path)["splits"]["team_showcase"]
    return {digest(ROOT/r["path"]): ROOT/r["path"] for r in rows}


def compute(source, methods, device):
    import cv2
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    paths = sources(source)
    models = {a: load_model(a, device) for a in methods if a in ARMS}
    for row in read(OUT/"team.json"):
        k = row["id"]
        folder = DIR/f"{k:02}"
        folder.mkdir(exist_ok=True, parents=True)
        if row["sha256"] not in paths:
            raise ValueError(f"Team input {k} missing or hash mismatch")
        img = load(paths[row["sha256"]])
        h, w = img.shape[:2]
        x = img.astype(np.float32)/255
        for arm in methods:
            if arm == "input":
                y = x
            elif arm == "wavelet":
                y = wavelet_fft_destripe(x)
            else:
                y = neural(models[arm], x, row["mode"] == "flicker")
            if not np.isfinite(y).all() or y.shape != x.shape:
                raise ValueError(f"Bad prediction {arm} {k}")
            out = Image.fromarray(np.rint(255*y).astype(np.uint8))
            out.save(folder/(arm+".png"), compress_level=2)
            cx, cy, side = row["roi"]
            l = min(w-side, max(0, round(w*cx-side/2)))
            t = min(h-side, max(0, round(h*cy-side/2)))
            out.crop((l, t, l+side, t+side)).save(folder/(arm+"-crop.png"))
            save(folder/(arm+".json"), dict(width=w, height=h, crop=[l, t, side],
                 change_mae255=float(255*np.abs(y-x).mean()), weight=digest(OUT/"weights"/(arm+".pt"))
                 if arm in ARMS else None, output=digest(folder/(arm+".png"))))
        print(k, w, h, methods, flush=True)


def make_chart(folder, title, arm, font):
    names = ["input", "wavelet", arm, "phys-"+arm]
    labels = ["输入", "小波 + FFT", LABELS[arm], LABELS["phys-"+arm]]
    sheet = Image.new("RGB", (4*690+48, 890), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((24, 15), title, font=ImageFont.truetype(font, 48), fill="#10314a")
    for i, (name, label) in enumerate(zip(names, labels, strict=True)):
        left = 24+690*i
        with Image.open(folder/(name+"-crop.png")) as im:
            sheet.paste(im.resize((676, 676), Image.Resampling.LANCZOS), (left, 100))
        draw.text((left, 802), label, font=ImageFont.truetype(font, 40), fill="#10314a")
    sheet.save(folder/(arm+"-comparison.png"))


def render(font):
    lines = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>PhysRestore 实拍</title>',
             '<style>body{font:18px/1.6 system-ui;color:#173348;margin:3% auto;max-width:1350px}'
             'img{width:100%}a{color:#006965;margin-right:20px}h2{margin-top:2em}</style>',
             '<h1>PhysRestore · 手机照片对比</h1><p>每组的两幅图分别比较两种网络。点击名称打开完整分辨率的 PNG。'
             '所有方法对照同一位置。没有干净参考，无法计算恢复质量分数。第 10 组以旧处理图为输入。</p>']
    results = []
    for row, title in zip(read(OUT/"team.json"), NAMES, strict=True):
        key = f'{row["id"]:02}'
        folder = DIR/key
        lines.append(f'<h2>{key}　{title}</h2>')
        stats = {}
        for name, label in {"input": "输入", "wavelet": "小波 + FFT", **LABELS}.items():
            stats[name] = read(folder/(name+".json"))
            if name in ARMS and stats[name]["weight"] != digest(OUT/"weights"/(name+".pt")):
                raise ValueError(f"Stale output {key}/{name}")
            lines.append(f'<a href="{key}/{name}.png">{label}</a>')
        for arm in ARMS[::2]:
            make_chart(folder, f"{key}   {title}", arm, font)
            link = f"{key}/{arm}-comparison.png"
            lines.append(f'<a href="{link}"><img loading="lazy" alt="{title}" src="{link}"></a>')
        results.append(dict(id=key, name=title, methods=stats))
    save(OUT/"results/team.json", results)
    (DIR/"index.html").write_text("\n".join(lines)+"</html>", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="Folder with original team files or team manifest")
    parser.add_argument("--methods", nargs="+", choices=("input", "wavelet", *ARMS), default=["input", "wavelet", *ARMS])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--font", default="msyh.ttc")
    parser.add_argument("--render", action="store_true", help="Build charts and HTML from saved outputs")
    args = parser.parse_args()
    if args.source:
        compute(args.source, args.methods, args.device)
    if args.render:
        render(args.font)
    if not args.source and not args.render:
        parser.error("Supply team images or --render")
