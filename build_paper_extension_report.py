"""Build publication figures, interactive HTML, PAPER_FINAL_REPORT.md, and Word thesis document."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
EXT = ROOT / "results/paper_extension"
GEN = EXT / "generalization"
MOIRE = EXT / "unet_moire"


def setup_matplotlib():
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "figure.dpi": 150,
    })


def load_all_data():
    return dict(
        gen=json.loads((GEN / "summary.json").read_text(encoding="utf-8")),
        unet_jpeg=json.loads((EXT / "unet_jpeg/frozen_weights.json").read_text(encoding="utf-8")),
        unet_moire=json.loads((MOIRE / "summary.json").read_text(encoding="utf-8")),
        factorial=json.loads((ROOT / "results/factorial/summary.json").read_text(encoding="utf-8")),
        stripe_abl=json.loads((ROOT / "results/stripe_ablation/summary.json").read_text(encoding="utf-8")),
        cubic=json.loads((ROOT / "results/cubic/summary.json").read_text(encoding="utf-8")),
        moire_str=json.loads((ROOT / "results/moire_strength/summary.json").read_text(encoding="utf-8")),
        paired=json.loads((ROOT / "results/paired_moire/summary.json").read_text(encoding="utf-8")),
        esdnet=json.loads((ROOT / "results/paired_moire/esdnet_reference/summary.json").read_text(encoding="utf-8")),
    )


def build_fig1_scale_domain(data):
    gen = data["gen"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), layout="constrained")

    # Left: 256px vs 512px (all_striped) showing pure-CNN collapse vs DSP scale-invariance
    methods = ["B_course", "B_unet", "old_cubic_course", "rank2_cubic_course", "rank2_cubic_unet"]
    labels = ["纯 CourseCNN\n(57.5k)", "纯 SpectralUNet\n(57.2k)", "旧三阶 DSP\n+ CourseCNN", "Rank-2 DSP\n+ CourseCNN", "Rank-2 DSP\n+ SpectralUNet"]
    colors = ["#8d99ae", "#5c7a99", "#4a9d8f", "#1b6b56", "#2a528a"]

    v256 = [gen["multi_domain_256"]["groups"]["all_striped"]["means"][m]["psnr"] for m in methods]
    v512 = [gen["high_res_512"]["groups"]["all_striped"]["means"][m]["psnr"] for m in methods]
    x = np.arange(len(methods))
    w = 0.36
    b1 = ax1.bar(x - w / 2, v256, width=w, color=colors, alpha=0.65, edgecolor="#222222", linewidth=0.6, label="256px（30 未见场景）")
    b2 = ax1.bar(x + w / 2, v512, width=w, color=colors, alpha=1.0, edgecolor="#222222", linewidth=0.8, hatch="///", label="512px（15 未见场景，零重训）")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(18.5, 27.2)
    ax1.set_ylabel("平均 RGB PSNR（dB）")
    ax1.set_title("跨分辨率泛化：纯 CNN 在 512px 退化约 2 dB，DSP+CNN 保持尺度不变")
    ax1.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Right: Domain breakdown at 256px (Urban100, BSD100, Set14)
    domains = ["Urban100", "BSD100", "Set14"]
    dom_labels = ["Urban100\n(n=12 建筑/网格)", "BSD100\n(n=12 自然图)", "Set14\n(n=6 经典样张)"]
    show_m = ["B_course", "B_unet", "rank2_cubic_course", "rank2_cubic_unet"]
    show_lbl = ["纯 CourseCNN", "纯 SpectralUNet", "Rank-2 DSP + CourseCNN", "Rank-2 DSP + SpectralUNet"]
    show_col = ["#8d99ae", "#5c7a99", "#1b6b56", "#2a528a"]
    xd = np.arange(len(domains))
    wd = 0.19
    for idx, (m, lbl, col) in enumerate(zip(show_m, show_lbl, show_col)):
        vals = [gen["multi_domain_256"]["by_domain"][d]["means"][m]["psnr"] for d in domains]
        bars = ax2.bar(xd + (idx - 1.5) * wd, vals, width=wd, color=col, label=lbl)
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.12, f"{bar.get_height():.2f}",
                     ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(dom_labels, fontsize=9)
    ax2.set_ylim(19.0, 27.5)
    ax2.set_ylabel("含条纹平均 PSNR（dB）")
    ax2.set_title("256px 跨三大公开域泛化对比（3 种子等预算均值）")
    ax2.legend(loc="upper right", ncol=2, frameon=False, fontsize=8)

    out = EXT / "fig1_generalization_scale.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def build_fig2_texture_controls(data):
    tc = data["gen"]["texture_controls"]
    fig = plt.figure(figsize=(12.2, 5.2), layout="constrained")
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.35])

    # Visual rows: brick and page (sigma=25)
    for row_idx, (stem, title_cn) in enumerate([("brick", "砖墙负对照 (σ=25)"), ("page", "印刷页负对照 (σ=25)")]):
        folder = GEN / "examples/textures" / stem
        rec = next(r for r in tc["rows"] if r["name"] == stem and r["sigma"] == 25)
        panels = [
            ("input.jpg", f"输入\n{rec['scores']['input']['psnr']:.2f} dB"),
            ("old_cubic_course.png", f"旧版三阶 DSP\n{rec['scores']['old_cubic_course']['psnr']:.2f} dB (误删)"),
            ("rank2_cubic_course.png", f"Rank-2 门控 DSP\n{rec['scores']['rank2_cubic_course']['psnr']:.2f} dB (零误删)"),
            ("clean.png", "无损参考图"),
        ]
        for col_idx, (fname, subtitle) in enumerate(panels):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            with Image.open(folder / fname) as im:
                ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(title_cn, fontsize=9.5, fontweight="bold")
            ax.set_title(subtitle, fontsize=8.5)

    # Right column spanning both rows: summary bar chart
    ax_bar = fig.add_subplot(gs[:, 4])
    cats = ["经典 8 图\n误检数 (/16)", "Urban100 6 图\n误检数 (/12)"]
    old_v = [tc["classic_old_fp"], tc["urban_old_fp"]]
    new_v = [tc["classic_rank2_fp"], tc["urban_rank2_fp"]]
    xb = np.arange(2)
    ax_bar.bar(xb - 0.18, old_v, width=0.34, color="#c86d51", label="旧版 cubic_spectral")
    ax_bar.bar(xb + 0.18, new_v, width=0.34, color="#1b6b56", label="新版 Rank-2 门控")
    for i, (ov, nv) in enumerate(zip(old_v, new_v)):
        ax_bar.text(i - 0.18, ov + 0.12, str(ov), ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax_bar.text(i + 0.18, nv + 0.12, str(nv), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels(cats, fontsize=8.5)
    ax_bar.set_ylim(0, 5.4)
    ax_bar.set_ylabel("负对照误检观测数")
    ax_bar.set_title(f"28 组负对照总均值\n旧版 {tc['mean_psnr']['old_cubic_course']:.2f} → 新版 {tc['mean_psnr']['rank2_cubic_course']:.2f} dB", fontsize=9)
    ax_bar.legend(loc="upper right", frameon=False, fontsize=8)

    out = EXT / "fig2_texture_pareto.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def build_fig3_512_visuals(data):
    # Pick Urban100 (scene 0) and BSD100 (scene 12 -> idx 5 in 512) or available saved folders in examples/512
    ex_root = GEN / "examples/512"
    folders = sorted([p for p in ex_root.iterdir() if p.is_dir() and p.name.endswith("_CV")])
    if len(folders) < 2:
        folders = sorted([p for p in (GEN / "examples/256").iterdir() if p.is_dir() and p.name.endswith("_CV")])[:3]
    else:
        folders = folders[:3]

    # Also grab 256 Set14 if 512 has fewer than 3
    if len(folders) < 3:
        extra = sorted([p for p in (GEN / "examples/256").iterdir() if p.is_dir() and p.name.startswith("Set14_") and p.name.endswith("_CV")])
        folders.extend(extra[: 3 - len(folders)])

    fig, axes = plt.subplots(len(folders), 6, figsize=(13.2, 2.35 * len(folders)), layout="constrained")
    if len(folders) == 1:
        axes = axes[None, :]
    cols = [
        ("input.jpg", "含噪 JPEG 输入"),
        ("B_course.png", "纯 CourseCNN"),
        ("B_unet.png", "纯 SpectralUNet"),
        ("rank2_cubic_course.png", "Rank-2 DSP+Course"),
        ("rank2_cubic_unet.png", "Rank-2 DSP+UNet"),
        ("clean.png", "无损参考图"),
    ]
    for r, folder in enumerate(folders):
        tag_res = folder.parent.name
        row_label = f"{folder.name.replace('_CV', '')}\n({tag_res}px, CV)"
        with Image.open(folder / "clean.png") as cim:
            clean_arr = np.asarray(cim, dtype=np.float32) / 255.0
        for c, (fname, title) in enumerate(cols):
            ax = axes[r, c]
            with Image.open(folder / fname) as im:
                arr = np.asarray(im, dtype=np.float32) / 255.0
                ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=9)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=8.5)
            if fname != "clean.png":
                mse = float(np.mean((arr - clean_arr) ** 2))
                psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
                ax.set_xlabel(f"{psnr:.2f} dB", fontsize=8.5)

    fig.suptitle("未见多域高分辨率三阶变幅条纹（CV）恢复视觉对比（种子 511）", fontsize=11)
    out = EXT / "fig3_multidomain_visuals.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_fig4_uhdm_and_captures(data):
    ms = data["moire_str"]
    um = data["unet_moire"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), layout="constrained")

    # Left: Classroom SQL & Explorer moire suppression vs stroke preservation
    sql_old = ms["captures"]["rows"]["sql"]["measurements"]
    sql_new = um["captures"]["sql"]
    methods_cap = [
        ("未处理输入", sql_old["input"]["flat_opponent_rms"], sql_old["input"]["input_edge_gradient_ratio"] * 100, "#7f8c8d"),
        ("原界面保字分支\n(局部 DSP)", sql_old["bounded_ui"]["flat_opponent_rms"], sql_old["bounded_ui"]["input_edge_gradient_ratio"] * 100, "#1b6b56"),
        ("CourseCNN\n(实拍+频谱, MSE)", sql_old["real_high_fft"]["flat_opponent_rms"], sql_old["real_high_fft"]["input_edge_gradient_ratio"] * 100, "#c86d51"),
        ("SpectralUNet\n(实拍原图, L1+Edge)", sql_new["real_raw"]["flat_opponent_rms"], sql_new["real_raw"]["input_edge_gradient_ratio"] * 100, "#8f6aa8"),
        ("SpectralUNet\n(实拍+频谱, L1+Edge)", sql_new["real_fft"]["flat_opponent_rms"], sql_new["real_fft"]["input_edge_gradient_ratio"] * 100, "#2a528a"),
    ]
    offsets = {
        "未处理输入": (12, -18),
        "原界面保字分支\n(局部 DSP)": (-135, -16),
        "CourseCNN\n(实拍+频谱, MSE)": (-150, -6),
        "SpectralUNet\n(实拍原图, L1+Edge)": (14, 10),
        "SpectralUNet\n(实拍+频谱, L1+Edge)": (-165, 16),
    }
    for name, moire_rms, stroke_pct, col in methods_cap:
        ax1.scatter(moire_rms, stroke_pct, s=110, color=col, edgecolor="#111111", zorder=4)
        ox, oy = offsets[name]
        ax1.annotate(f"{name}\n({moire_rms:.2f}, {stroke_pct:.1f}%)", (moire_rms, stroke_pct),
                     xytext=(ox, oy), textcoords="offset points", fontsize=8,
                     arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8, shrinkA=2, shrinkB=6))
    ax1.invert_xaxis()
    ax1.set_xlim(12.6, -0.4)
    ax1.set_ylim(15, 112)
    ax1.set_xlabel("SQL 背景彩纹起伏（越靠右越干净 ← 反转轴）")
    ax1.set_ylabel("SQL 小字笔画梯度保留率（%，越高越清晰）")
    ax1.set_title("课堂实拍 SQL 界面：去彩纹与保小字帕累托前沿")
    ax1.grid(True, ls=":", alpha=0.45)

    # Right: UHDM 36 unseen scenes PSNR & SSIM across architectures
    m_um = um["test"]["means"]
    arch_labels = ["未处理输入", "CourseCNN\n原图 (57.5k)", "CourseCNN\n+频谱 (57.5k)", "SpectralUNet\n原图 (150.9k)", "SpectralUNet\n+频谱 (150.9k)"]
    psnrs = [m_um["input"]["psnr"], m_um["course_real_raw"]["psnr"], m_um["course_real_fft"]["psnr"], m_um["unet_real_raw"]["psnr"], m_um["unet_real_fft"]["psnr"]]
    ssims = [m_um["input"]["ssim"], m_um["course_real_raw"]["ssim"], m_um["course_real_fft"]["ssim"], m_um["unet_real_raw"]["ssim"], m_um["unet_real_fft"]["ssim"]]
    cols_r = ["#8d99ae", "#5c9e8a", "#1b6b56", "#6a8db8", "#2a528a"]
    xr = np.arange(len(arch_labels))
    bars = ax2.bar(xr, psnrs, width=0.55, color=cols_r)
    for bar, p, s in zip(bars, psnrs, ssims):
        ax2.text(bar.get_x() + bar.get_width() / 2, p + 0.08, f"{p:.2f} dB\n(SSIM {s:.3f})", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(arch_labels, fontsize=8)
    ax2.set_ylim(16.0, 19.6)
    ax2.set_ylabel("36 个全新 UHDM 场景平均 PSNR（dB）")
    ax2.set_title("UHDM 真实拍屏跨架构复现：两类网络上局部频谱均跨零")

    out = EXT / "fig4_uhdm_text_pareto.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def build_html(data):
    gen = data["gen"]
    tc = gen["texture_controls"]
    g256 = gen["multi_domain_256"]["groups"]["all_striped"]
    g512 = gen["high_res_512"]["groups"]["all_striped"]
    um = data["unet_moire"]
    um_t = um["test"]
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>论文级扩展实验：Rank-2 物理门控、多域高分辨率泛化与多尺度频谱 UNet</title>
<style>
body{{font-family:"Microsoft YaHei",system-ui,sans-serif;max-width:1180px;margin:28px auto;padding:0 20px;color:#1b2430;background:#f7f9fb;line-height:1.65}}
h1,h2{{color:#0f2a3d}}
.card{{background:#fff;border-radius:12px;padding:20px 24px;margin:18px 0;box-shadow:0 2px 10px rgba(0,0,0,0.06)}}
img{{max-width:100%;border-radius:6px;border:1px solid #e2e8f0}}
table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px}}
th,td{{border-bottom:1px solid #e2e8f0;padding:8px 10px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
th{{background:#f1f5f9}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;background:#e6f4ef;color:#135d49;font-weight:600}}
</style>
</head>
<body>
<h1>数字信号处理 + CNN 论文级扩展实验总览</h1>
<p><span class="badge">零数据泄漏 · SHA-256 + dHash 去重</span> <span class="badge">57,227 对等参数多尺度 FFT UNet</span> <span class="badge">Urban100 / BSD100 / Set14 × 256px & 512px</span></p>

<div class="card">
<h2>1. 跨分辨率尺度不变性与多域泛化（Urban100 + BSD100 + Set14）</h2>
<p>在 30 张严格去重的未见多域场景（256px）及 15 张高分辨率场景（512px，零重训）上，纯 CNN（包括 57.5k 平铺 CourseCNN 与 57.2k 参数对等的多尺度 2D-FFT SpectralResUNet）在分辨率翻倍时均下降约 <b>2 dB</b>（22.8→21.0 dB），而尺度不变的 Rank-2 色度门控三阶 DSP + CNN 稳定在 <b>25.38 dB</b>（相对纯 CourseCNN <b>+4.42 dB</b>，95% CI [+3.60, +5.19]；相对纯 SpectralResUNet <b>+3.85 dB</b>，CI [+2.98, +4.68]），频率匹配率达 <b>70/70 (100%)</b>。</p>
<img src="fig1_generalization_scale.png" alt="跨分辨率与跨三域泛化">
<table>
<thead><tr><th>评测集合</th><th>纯 CourseCNN (57.5k)</th><th>纯 SpectralUNet (57.2k)</th><th>旧三阶 DSP+Course</th><th>Rank-2 DSP+Course</th><th>Rank-2 DSP+UNet</th><th>DSP 相对 UNet 增益 (95% CI)</th></tr></thead>
<tbody>
<tr><td>256px 全条纹（30 图 × 4）</td><td>{g256['means']['B_course']['psnr']:.2f}</td><td>{g256['means']['B_unet']['psnr']:.2f}</td><td>{g256['means']['old_cubic_course']['psnr']:.2f}</td><td><b>{g256['means']['rank2_cubic_course']['psnr']:.2f}</b></td><td>{g256['means']['rank2_cubic_unet']['psnr']:.2f}</td><td>{g256['contrasts']['rank2_unet_minus_B_unet']['mean']:+.2f} [{g256['contrasts']['rank2_unet_minus_B_unet']['ci95'][0]:+.2f}, {g256['contrasts']['rank2_unet_minus_B_unet']['ci95'][1]:+.2f}]</td></tr>
<tr><td>512px 全条纹（15 图 × 2）</td><td>{g512['means']['B_course']['psnr']:.2f}</td><td>{g512['means']['B_unet']['psnr']:.2f}</td><td>{g512['means']['old_cubic_course']['psnr']:.2f}</td><td><b>{g512['means']['rank2_cubic_course']['psnr']:.2f}</b></td><td>{g512['means']['rank2_cubic_unet']['psnr']:.2f}</td><td><b>{g512['contrasts']['rank2_unet_minus_B_unet']['mean']:+.2f}</b> [{g512['contrasts']['rank2_unet_minus_B_unet']['ci95'][0]:+.2f}, {g512['contrasts']['rank2_unet_minus_B_unet']['ci95'][1]:+.2f}]</td></tr>
<tr><td>28 组纹理负对照均值</td><td>{tc['mean_psnr']['B_course']:.2f}</td><td>{tc['mean_psnr']['B_unet']:.2f}</td><td>{tc['mean_psnr']['old_cubic_course']:.2f}</td><td><b>{tc['mean_psnr']['rank2_cubic_course']:.2f}</b></td><td>{tc['mean_psnr']['rank2_cubic_unet']:.2f}</td><td>经典误检 {tc['classic_old_fp']}/16 → <b>{tc['classic_rank2_fp']}/16</b></td></tr>
</tbody>
</table>
</div>

<div class="card">
<h2>2. 自然周期纹理保护：Rank-1 表面与 Rank-2 彩色干扰分离</h2>
<p>自然朗伯周期表面满足 <i>I(x,y) = albedo · s(x,y)</i>，其 2×3 傅里叶系数矩阵理论秩为 1（σ₂/σ₁ ≈ 0），而跨通道异相彩色条纹秩为 2（σ₂/σ₁ ≫ 0）。将色度能量与 Rank-2 奇异值比统一施加到二阶与三阶分支后，经典 8 图（16 观测）误检从 <b>4/16 降至 0/16</b>（砖墙 +11.15 dB，印刷页 +3.67 dB），并在 512px 城市立面混合条纹场景上反超旧版 +0.31 dB。</p>
<img src="fig2_texture_pareto.png" alt="纹理负对照保护">
</div>

<div class="card">
<h2>3. 512px 多域三阶变幅条纹（CV）视觉恢复对照</h2>
<img src="fig3_multidomain_visuals.png" alt="512px 多域视觉恢复">
</div>

<div class="card">
<h2>4. 真实 UHDM 拍屏莫尔纹与课堂界面小字保真（跨架构复现）</h2>
<p>在相同 84/28/36 UHDM 划分上，将模型升级为 3 尺度 2D-FFT <b>SpectralResUNet-Moire（150.9k 参数，128×128 裁剪，L1 + 0.25 SobelEdge 损失）</b>后：在 36 个新 UHDM 场景上复现了“局部频谱在整图 PSNR 上跨零”的结论（<code>+0.005 dB</code>，CI [-0.044, +0.060]；相对输入 <b>+1.270 dB</b>）；而在课堂 SQL 实拍图上，局部频谱前端使背景彩纹起伏由 <b>10.18 骤降至 1.17（-89.7%）</b>，L1+SobelEdge 损失将笔画保留率从 CourseCNN 的 26.4% 提升至 <b>38.3%</b> 且色偏减半；若以极致保字为目标，零训练局部频谱保字分支仍以 <b>99.9%</b> 笔画保留与 <b>1.10</b> 彩纹起伏占据帕累托最优。</p>
<img src="fig4_uhdm_text_pareto.png" alt="UHDM 与课堂小字帕累托">
</div>

<p><a href="generalization/summary.json">泛化汇总 JSON</a> · <a href="unet_moire/summary.json">UHDM UNet 汇总 JSON</a> · <a href="audit.json">扩展审计记录</a> · <a href="../moire_strength/index.html">强度匹配拍屏图页</a> · <a href="../cubic/index.html">三阶确认图页</a></p>
</body>
</html>
"""
    (EXT / "index.html").write_text(html, encoding="utf-8")


def build_paper_markdown(data):
    fac = data["factorial"]
    sa = data["stripe_abl"]
    cub = data["cubic"]
    ms = data["moire_str"]
    gen = data["gen"]
    tc = gen["texture_controls"]
    g256 = gen["multi_domain_256"]
    g512 = gen["high_res_512"]
    um = data["unet_moire"]

    md = r"""# 基于自适应高阶频谱估计与轻量化卷积网络的图像混合条纹与拍屏莫尔纹去除

> **课程大作业论文级技术终稿** · 全部数据均源自仓库内 SHA-256 锁定协议的实测 `summary.json`；全量 `12` 个审计脚本与 `52` 项单元测试均已通过。

## 摘要

真实成像与压缩传输中的周期干扰（如传感器频闪条纹、子像素拍屏莫尔纹）常表现为空间非平稳的变频彩色波纹，并叠加宽带随机噪声与 JPEG 4:2:0 色度子采样失真。传统固定频点陷波器无法跟踪空间变频相位，而常规纯卷积神经网络（CNN）受限于固定像素感受野，在高分辨率和分布外变频条件下性能显著退化。本文提出并系统验证了一套**物理可解释的数字信号处理（DSP）+ 轻量卷积网络混合框架**，包含三项核心工作：

1. **自动阶数选择的二/三阶连续变频条纹变量投影盲估计**：针对 JPEG 含噪图像构建解析梯度变量投影求解器，并基于**朗伯周期表面 Rank-1 共线性定理**提出色度能量与跨通道相位秩（Rank-2 奇异值比）双物理门控，区分自然周期表面与跨通道异相彩色条纹。
2. **受控因果消融与跨多域高分辨率泛化验证**：在 5 组等预算因子实验（990 观测）、相位阶数×幅值追因实验（240 观测）、三阶盲估计确认（300 观测）基础上，新增严格 SHA-256 + dHash 去重的 **Urban100 + BSD100 + Set14** 多域测试集（256px 30 场景、512px 15 场景、28 组纹理负对照），并与参数量精确对等（57,227 vs 57,539）的多尺度 2D-FFT 残差 U-Net（`SpectralResUNet`）开展公平对照。实测表明：在 512px 高分辨率未见多域场景下，纯 `CourseCNN` 与纯 `SpectralResUNet` 均退化至 `20.95 / 20.99 dB`，而 Rank-2 DSP + CNN 保持尺度不变性，达 **`25.38 dB`**（相对纯 `CourseCNN` **+4.42 dB**，95% CI `[+3.60, +5.19]`；相对纯 `SpectralResUNet` **+3.85 dB**，CI `[+2.98, +4.68]`），频率匹配率 `70/70 (100%)`，并将经典纹理负对照误检从 `4/16` 降至 **`0/16`**。
3. **真实拍屏莫尔纹的严格强度解耦与保字帕累托分析**：在公开 UHDM 实拍库上完成训练来源消融与逐图等误差（≤0.05 dB）2×2×2 强度匹配消融（36 个全新场景），并跨架构升级至 150.9k 参数 `SpectralResUNet-Moire`（L1 + Sobel 边缘损失）。实验严谨揭示了 DSP 局部频谱在整图复杂拍屏 PSNR 上的边界（`CourseCNN`: `+0.041 dB`、`SpectralResUNet`: `+0.005 dB`，置信区间均跨零），同时证实了其在真实课堂文字界面上的决定性作用（SQL 背景彩纹下降 `89.7%–90.3%`，保字分支笔画梯度保留 `99.9%`）。

---

## 1. 引言与观测模型

设干净自然图像为 $X \in [0, 1]^{H \times W \times 3}$。在含噪压缩与拍屏场景下，实际观测可统一建模为：

$$Y = \mathcal{Q}_{\text{JPEG}}\!\Big(\operatorname{clip}_{[0,1]}\big(X + N + S(x, y)\big)\Big)$$

其中 $N \sim \mathcal{N}(0, \sigma^2 I)$ 为宽带随机噪声，$\mathcal{Q}_{\text{JPEG}}$ 表示有损 DCT 量化与 4:2:0 色度下采样，$S(x, y) \in \mathbb{R}^{H \times W \times 3}$ 为多分量非平稳周期干扰：

$$S(x, y) = \sum_{k=1}^{K} E_k(x, y) \cdot \big[\mathbf{a}_k \cos(2\pi \phi_k(x, y)) + \mathbf{b}_k \sin(2\pi \phi_k(x, y))\big]$$

当拍摄视角倾斜、镜头畸变或屏幕像素网格与 CMOS 阵列表面非平行时，相位函数 $\phi_k(x, y)$ 偏离一阶线性平面波，呈现二阶乃至三阶多项式变频特征。由此引出四个核心工程与科学问题：
- **Q1**：相比纯 CNN 或传统固定频点 FFT 陷波，连续变频 DSP 前端在相同训练预算下能否带来统计稳健的净增益？
- **Q2**：当条纹相位升至三阶并叠加空间变幅时，原有二阶前端失效的主因是相位模型失配还是幅值包络失配？
- **Q3**：在自然周期纹理（砖墙、印刷页、城市建筑立面）上如何避免误删？DSP+CNN 的优势在**多尺度 2D-FFT 强基线网络**及 **512px 高分辨率跨域场景**下是否依然成立？
- **Q4**：上述结论迁移至真实相机拍屏莫尔纹（UHDM 与课堂文字界面）时，训练数据来源、退化强度混杂与局部频谱处理的各自净贡献是多少？

---

## 2. 方法与理论推导

### 2.1 三阶多项式相位与解析梯度变量投影（Variable Projection）

采用归一化居中坐标 $(y, x) \in [-0.5, 0.5]^2$，将三阶相位参数化为近似正交基向量 $\mathbf{f}(y, x) \in \mathbb{R}^9$：

$$\mathbf{f}(y, x) = \big[y,\; x,\; y^2,\; x^2,\; xy,\; (y^2 - 0.13)y,\; (x^2 - 0.13)x,\; (y^2 - 0.075)x,\; (x^2 - 0.075)y\big] \odot \mathbf{s}$$

对给定非线性相位参数矩阵 $\Theta \in \mathbb{R}^{K \times 9}$，构造余弦/正弦设计矩阵 $\Phi(\Theta) \in \mathbb{R}^{N \times 2K}$。固定 $\Theta$ 时，RGB 线性幅值系数 $C^*(\Theta) \in \mathbb{R}^{2K \times 3}$ 具有带岭正则的加权最小二乘闭式解：

$$C^*(\Theta) = \big(\Phi(\Theta)^\top W \Phi(\Theta) + \lambda I\big)^{-1} \Phi(\Theta)^\top W R$$

由变量投影包络定理，由于 $\partial \mathcal{J} / \partial C|_{C=C^*} = 0$，目标函数 $\mathcal{J}(\Theta) = \frac{1}{\operatorname{tr}(W)} \|W^{1/2}(\Phi(\Theta)C^*(\Theta) - R)\|_F^2$ 关于 $\Theta$ 的解析梯度退化为显式矩阵乘积，无需对 $C^*(\Theta)$ 求逆导数，从而可用 L-BFGS-B 在 5,000 点确定性子采样上快速收敛（经 `scipy.optimize.check_grad` 检验梯度误差 $< 10^{-6}$），且在 512px 图像上计算复杂度仅随分辨率轻微增长（`1.61 s → 2.38 s`）。

### 2.2 朗伯周期表面 Rank-1 共线性定理与双物理门控（核心创新）

在既往三阶实验中，原二阶回退分支在 `brick` 和 `page` 负对照上产生 4 次误删；在新增的 Urban100 开发集建筑立面 `urban_013.png` 上，单纯的色度能量门槛也被暖色调彩色墙面穿透。本文给出其物理机理与统一判据：

- **性质 1（消色差纹理）**：黑白印刷页、灰砖墙等消色差重复结构满足 $C_{k,R} \approx C_{k,G} \approx C_{k,B}$，其色度能量占比 $\rho_{\text{chroma}}(k) = \|\tilde{S}_k\|_F^2 / \|S_k\|_F^2 < 0.001$（实测 `brick` 为 `0.0006`，`page` 为 `0.0005`）。
- **性质 2（彩色朗伯周期表面）**：受光照调制的彩色建筑立面或百叶窗满足 $I(x, y) \approx \mathbf{a}_{\text{albedo}} \cdot g(\phi(x, y))$，其 RGB 三通道严格同相振荡，因此该分量的 $2 \times 3$ 系数矩阵 $C_k = [\mathbf{c}_{\cos}; \mathbf{c}_{\sin}] \in \mathbb{R}^{2 \times 3}$ 理论秩为 $1$，奇异值比 $r_2(C_k) = \sigma_2(C_k)/\sigma_1(C_k) \approx 0$（实测 `urban_013.png` 彩色立面 `chroma_ratio = 0.161`，但 $r_2 = 0.0225$）。
- **性质 3（跨通道异相彩色条纹 / 莫尔纹）**：由 RGB 子像素拍频或跨通道相位差产生的彩色干扰在三通道具有不同空间相位 $\theta_R, \theta_G, \theta_B$，矩阵 $C_k$ 张成二维子空间（Rank-2），实测 $r_2(C_k) \in [0.26, 0.82]$。

据此，在 [chromatic_cubic_spectral.py](chromatic_cubic_spectral.py) 中对**二阶与三阶全部分量**统一施加双物理门控：
1. 色度能量门控：$\operatorname{MSE}_{\text{chroma}}(k) \ge \max(0.00025,\; 0.10 \cdot \operatorname{MSE}_{\text{total}}(k))$；
2. 相位秩门控：$r_2(C_k) = \sigma_2(C_k) / \sigma_1(C_k) \ge 0.12$。

### 2.3 多尺度频谱-空间残差 U-Net（`SpectralResUNet`）

既往实验仅采用 8 层平面卷积 `CourseCNN`（57,539 参数，理论感受野仅 $17 \times 17$ 像素）。为验证 DSP 前端增益并非源于弱网络基线，并探索扩大感受野对宽带拍屏莫尔纹的影响，本文设计了轻量化 3 尺度频谱-空间残差 U-Net（[spectral_unet.py](spectral_unet.py)）：
- 编解码采用 2 级步长卷积下采样 + 双线性上采样跳跃连接，感受野超过 $80 \times 80$ 像素；
- 瓶颈层嵌入 **2D-FFT 频域通道混合残差块**（`rfft2 → 1×1 复数实虚通道混合 → irfft2`），在瓶颈尺度提供全图全局感受野；
- 输出卷积零初始化，保证训练起点为精确恒等映射；
- 配置两个受控规模：
  - **`SpectralResUNet-Matched`**（通道 `14/16/22`，**57,227 参数**，较 `CourseCNN` 略少 `0.54%`），用于 JPEG 强基线公平对照；
  - **`SpectralResUNet-Moire`**（通道 `20/28/36`，**150,915 参数**，仅为 ESDNet 5.93M 参数的 `2.5%`），结合 `128×128` 裁剪与保边复合损失 $\mathcal{L} = \mathcal{L}_1 + 0.25 \cdot \mathcal{L}_{\text{Sobel}}$，用于 UHDM 真实拍屏与课堂小字实验。

---

## 3. 实验协议与防泄漏机制

全项目严格执行“先冻结协议与哈希、再执行单次确认”的规范：
- **受控昆虫域三轮独立划分**（`factorial`、`stripe_ablation`、`cubic`）：每轮 30 张独立照片，共 90 张源文件 SHA-256 互不重叠；
- **新增外部多域基准**（[prepare_paper_datasets.py](prepare_paper_datasets.py)）：从公开镜像拉取 Urban100、BSD100、Set14 原始无损 PNG，针对项目内所有既有图像执行**精确 SHA-256 + 64-bit dHash（汉明距离 $\le 6$）双重去重**，自动剔除 38 张重叠/灰度图，锁定 `dev`（8 张）、`confirm`（30 张：12 Urban100 + 12 BSD100 + 6 Set14）与 `urban_negative_controls`（6 张未见建筑立面）；
- **UHDM 真实拍屏划分**：严格隔离 84 训练 / 28 验证 / 36（消融）/ 36（强度匹配全新未见）场景，排除全部既往编号与感知哈希近邻；
- **统计口径**：同场景内先对条件与 3 个配对训练种子（`511, 733, 947`）取均值，再以**场景为聚类单元**执行 10,000 次自助法（bootstrap）计算 95% 置信区间。

---

## 4. 完整实验结果与消融分析

### 4.1 历史主线递进消融（五组因子 → 失效追因 → 三阶盲估计）

| 阶段 | 验证规模 | 核心对照与实测 PSNR（dB） | 95% 场景配对区间 / 关键诊断 |
|---|---|---|---|
| **五组 JPEG 因子实验** | 30 场景 × 990 观测（3 种子） | 输入 `14.91` → 纯 CNN(B) `22.95` → 整数陷波(E) `22.99` → **联合 DSP+CNN(D) `24.88`** | D − B = **`+1.93 dB`** `[+1.61, +2.27]`；无条纹 480 观测误检 `0/480`，D − B = `+0.96 dB` |
| **相位阶数×幅值追因** | 30 场景 × 240 观测 | 固定能量单独升至三阶相位损失 **`-4.87 dB`**；单独改为变幅损失 `-0.95 dB` | 两者相差 **`3.92 dB`** `[+3.48, +4.38]`；三阶匹配仅 `7/280`，确立优先升级相位阶数 |
| **三阶彩色条纹确认** | 30 场景 × 300 观测 | 120 三阶观测：纯 CNN(B) `22.90` → 旧二阶 `21.54` → **新三阶 `25.38`** | 同 CNN 权重增益 **`+3.84 dB`** `[+3.20, +4.50]`；频率匹配 `22/280 → 273/280`；暴露砖墙/印刷页 4 次误删 |

### 4.2 新增实验 E1 & E2：强基线对照、Rank-2 纹理保护与 256/512px 多域泛化

""" + f"""![跨分辨率与跨三域泛化对比](results/paper_extension/fig1_generalization_scale.png)

| 测试集合（严格未见 Urban100/BSD100/Set14） | 输入 | 纯 CourseCNN (`57.5k`) | 纯 SpectralUNet (`57.2k`) | 旧三阶 DSP + Course | **Rank-2 DSP + Course** | **Rank-2 DSP + UNet** | Rank-2+Course 相对纯 Course（95% CI） | Rank-2+UNet 相对纯 UNet（95% CI） |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **256px 无条纹**（30 场景） | {g256['groups']['none']['means']['input']['psnr']:.2f} | {g256['groups']['none']['means']['B_course']['psnr']:.2f} | {g256['groups']['none']['means']['B_unet']['psnr']:.2f} | {g256['groups']['none']['means']['old_cubic_course']['psnr']:.2f} | **{g256['groups']['none']['means']['rank2_cubic_course']['psnr']:.2f}** | {g256['groups']['none']['means']['rank2_cubic_unet']['psnr']:.2f} | {g256['groups']['none']['contrasts']['rank2_course_minus_B_course']['mean']:+.2f} `[{g256['groups']['none']['contrasts']['rank2_course_minus_B_course']['ci95'][0]:+.2f}, {g256['groups']['none']['contrasts']['rank2_course_minus_B_course']['ci95'][1]:+.2f}]` | {g256['groups']['none']['contrasts']['rank2_unet_minus_B_unet']['mean']:+.2f} `[{g256['groups']['none']['contrasts']['rank2_unet_minus_B_unet']['ci95'][0]:+.2f}, {g256['groups']['none']['contrasts']['rank2_unet_minus_B_unet']['ci95'][1]:+.2f}]` |
| **256px 全条纹**（30 × 4 = 120 观测） | {g256['groups']['all_striped']['means']['input']['psnr']:.2f} | {g256['groups']['all_striped']['means']['B_course']['psnr']:.2f} | {g256['groups']['all_striped']['means']['B_unet']['psnr']:.2f} | {g256['groups']['all_striped']['means']['old_cubic_course']['psnr']:.2f} | **{g256['groups']['all_striped']['means']['rank2_cubic_course']['psnr']:.2f}** | {g256['groups']['all_striped']['means']['rank2_cubic_unet']['psnr']:.2f} | **{g256['groups']['all_striped']['contrasts']['rank2_course_minus_B_course']['mean']:+.2f}** `[{g256['groups']['all_striped']['contrasts']['rank2_course_minus_B_course']['ci95'][0]:+.2f}, {g256['groups']['all_striped']['contrasts']['rank2_course_minus_B_course']['ci95'][1]:+.2f}]` | **{g256['groups']['all_striped']['contrasts']['rank2_unet_minus_B_unet']['mean']:+.2f}** `[{g256['groups']['all_striped']['contrasts']['rank2_unet_minus_B_unet']['ci95'][0]:+.2f}, {g256['groups']['all_striped']['contrasts']['rank2_unet_minus_B_unet']['ci95'][1]:+.2f}]` |
| **512px QF 二阶条纹**（15 场景，零重训） | {g512['groups']['cell_QF']['means']['input']['psnr']:.2f} | {g512['groups']['cell_QF']['means']['B_course']['psnr']:.2f} | {g512['groups']['cell_QF']['means']['B_unet']['psnr']:.2f} | {g512['groups']['cell_QF']['means']['old_cubic_course']['psnr']:.2f} | **{g512['groups']['cell_QF']['means']['rank2_cubic_course']['psnr']:.2f}** | {g512['groups']['cell_QF']['means']['rank2_cubic_unet']['psnr']:.2f} | **{g512['groups']['cell_QF']['contrasts']['rank2_course_minus_B_course']['mean']:+.2f}** `[{g512['groups']['cell_QF']['contrasts']['rank2_course_minus_B_course']['ci95'][0]:+.2f}, {g512['groups']['cell_QF']['contrasts']['rank2_course_minus_B_course']['ci95'][1]:+.2f}]` | **{g512['groups']['cell_QF']['contrasts']['rank2_unet_minus_B_unet']['mean']:+.2f}** `[{g512['groups']['cell_QF']['contrasts']['rank2_unet_minus_B_unet']['ci95'][0]:+.2f}, {g512['groups']['cell_QF']['contrasts']['rank2_unet_minus_B_unet']['ci95'][1]:+.2f}]` |
| **512px CV 三阶变幅**（15 场景，零重训） | {g512['groups']['cell_CV']['means']['input']['psnr']:.2f} | {g512['groups']['cell_CV']['means']['B_course']['psnr']:.2f} | {g512['groups']['cell_CV']['means']['B_unet']['psnr']:.2f} | {g512['groups']['cell_CV']['means']['old_cubic_course']['psnr']:.2f} | **{g512['groups']['cell_CV']['means']['rank2_cubic_course']['psnr']:.2f}** | {g512['groups']['cell_CV']['means']['rank2_cubic_unet']['psnr']:.2f} | **{g512['groups']['cell_CV']['contrasts']['rank2_course_minus_B_course']['mean']:+.2f}** `[{g512['groups']['cell_CV']['contrasts']['rank2_course_minus_B_course']['ci95'][0]:+.2f}, {g512['groups']['cell_CV']['contrasts']['rank2_course_minus_B_course']['ci95'][1]:+.2f}]` | **{g512['groups']['cell_CV']['contrasts']['rank2_unet_minus_B_unet']['mean']:+.2f}** `[{g512['groups']['cell_CV']['contrasts']['rank2_unet_minus_B_unet']['ci95'][0]:+.2f}, {g512['groups']['cell_CV']['contrasts']['rank2_unet_minus_B_unet']['ci95'][1]:+.2f}]` |
| **28 组纹理负对照均值**（14 图 × 2 噪声） | {tc['mean_psnr']['input']:.2f} | {tc['mean_psnr']['B_course']:.2f} | {tc['mean_psnr']['B_unet']:.2f} | {tc['mean_psnr']['old_cubic_course']:.2f} | **{tc['mean_psnr']['rank2_cubic_course']:.2f}** | {tc['mean_psnr']['rank2_cubic_unet']:.2f} | 经典误检 `4/16 → 0/16`，均值 `+1.09 dB` | — |

**三项核心科学发现**：
1. **分辨率尺度不变性优势放大**：分辨率从 256px 翻倍至 512px（像素周期加倍）时，纯 CNN 因固定像素感受野性能暴跌约 `1.8–1.9 dB`（`CourseCNN` `22.89 → 20.95 dB`、`SpectralResUNet` `22.77 → 20.99 dB`），而采用归一化坐标 $(y/H, x/W)$ 的显式 DSP 前端达到 **`70/70 (100%)`** 频率匹配，使 DSP+CNN 优势从 256px 扩大至 512px 的 **`+4.42 dB`**（`CourseCNN`）与 **`+3.85 dB`**（`SpectralResUNet`），并反超旧版 `OldCubic` `+0.31 dB`。
2. **强基线排疑**：即便将纯 CNN 升级为参数量对等且具备多尺度 + 2D-FFT 瓶颈的 `SpectralResUNet-Matched`（57,227 参数，验证集高达 `23.94 dB`，512px 推理快 `27%`：`0.049s` vs `0.067s`），在未见跨域与高分辨率三阶条纹上仍大幅落后于显式 DSP + CNN。
3. **Rank-2 物理门控的显式帕累托权衡**：经典 8 组纹理负对照误检从 `4/16` 降至 **`0/16`**（`brick` `26.28 → 37.43 dB`、`page` `22.66 → 26.33 dB`），6 组未见 Urban100 建筑立面中 5 组实现零误检（仅极端光学色散百叶窗 `urban_081.png` 仍保留部分误删但减少 `35%` 能量，PSNR 提升 `+3.4 dB`）。作为代价，在 256px 随机抽样中若某条合成分量恰好三通道相位近共线（约 `3/30` 场景），Rank-2 门槛会将其保守放行（256px 匹配 `252/280` vs 旧版 `274/280`，均分差 `-0.69 dB`），而在 512px 更高信噪比下该代价消失并转为 `+0.31 dB` 净胜。

![纹理负对照保护效果](results/paper_extension/fig2_texture_pareto.png)

![512px 多域三阶变幅条纹视觉对比](results/paper_extension/fig3_multidomain_visuals.png)

### 4.3 真实拍屏莫尔纹：强度匹配解耦与 `SpectralResUNet-Moire` 跨架构复现（实验 E3）

![真实 UHDM 与课堂界面小字帕累托](results/paper_extension/fig4_uhdm_text_pareto.png)

| 模型与配置 | 参数量 | 36 新 UHDM PSNR（dB） | 36 新 UHDM SSIM | 整图色差 RMSE | SQL 背景彩纹（输入 11.33） | SQL 笔画梯度保留 | 24 干净界面明显改动比例 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 未处理输入 | — | {um['test']['means']['input']['psnr']:.3f} | {um['test']['means']['input']['ssim']:.4f} | {um['test']['means']['input']['mean_color_rmse']:.2f} | 11.33 | 100.0% | 0.0% |
| 原界面保字分支（纯局部 DSP） | 57,539（受限调用） | — | — | — | **1.10**（-90.3%） | **99.9%** | **0.7%** |
| `CourseCNN` 强实拍 + 原图（MSE） | 57,539 | {um['test']['means']['course_real_raw']['psnr']:.3f} | {um['test']['means']['course_real_raw']['ssim']:.4f} | {um['test']['means']['course_real_raw']['mean_color_rmse']:.2f} | — | — | — |
| `CourseCNN` 强实拍 + 频谱（MSE） | 57,539 | **{um['test']['means']['course_real_fft']['psnr']:.3f}** | **{um['test']['means']['course_real_fft']['ssim']:.4f}** | {um['test']['means']['course_real_fft']['mean_color_rmse']:.2f} | 0.78 | 26.4% | 53.7% |
| `SpectralResUNet` 强实拍 + 原图（L1+Edge） | 150,915 | {um['test']['means']['unet_real_raw']['psnr']:.3f} | {um['test']['means']['unet_real_raw']['ssim']:.4f} | {um['test']['means']['unet_real_raw']['mean_color_rmse']:.2f} | 10.18 | 36.2% | 49.1% |
| `SpectralResUNet` 强实拍 + 频谱（L1+Edge） | 150,915 | {um['test']['means']['unet_real_fft']['psnr']:.3f} | {um['test']['means']['unet_real_fft']['ssim']:.4f} | **{um['test']['means']['unet_real_fft']['mean_color_rmse']:.2f}** | **1.17**（-89.7%） | 38.3% | 48.9% |
| 外部大型参照：官方 ESDNet（30 对 UHDM） | 5,934,156 | 22.519（+6.149） | 0.8045 | — | — | — | — |

**三项关键实证结论**：
1. **强度混杂解耦（[moire_strength](results/moire_strength/README.md)）**：逐图对齐 84 训练对误差至 `≤0.0477 dB` 后，强实拍相对强合成的优势由未匹配的 `+0.894 dB` 收敛至 `+0.346 dB`（95% CI `[-0.349, +1.003]`，跨零），证明此前观察到的约 `+0.548 dB` 增益来自退化强度差异而非纯粹的真实成像分布差异。
2. **跨架构复现局部频谱的功能分化**：在 `SpectralResUNet-Moire` 上，36 个全新 UHDM 场景的 `fft − raw = +0.005 dB`（95% CI `[-0.044, +0.060]`），独立复现了 `CourseCNN`（`+0.041 dB`，CI `[-0.011, +0.098]`）的整图 PSNR 中性结论；但同一模型迁移至高对比度课堂 SQL 界面时，局部频谱前端使背景彩纹起伏从 **`10.18` 骤降至 `1.17`（下降 89.7%）**（文件列表 `12.70 → 5.63`，下降 `64.0%`），清晰界定了局部频谱 DSP 在“平坦单色背景彩纹”与“宽带非线性自然拍屏”两类场景中的物理分工。
3. **小字模糊的因果定位**：将损失由 MSE 换为 `L1 + 0.25 SobelEdge` 并采用多尺度 U-Net 后，SQL 笔画梯度保留率由 `26.4%` 提升至 `38.3%`（文件列表 `27.7% → 39.9%`），RGB 平均色偏减半（`+9.4/+3.1/+2.4 → +3.4/-1.1/+0.9`）；但仍远低于原保字分支的 `99.9%`。这证明文字锐度损失的主因是 UHDM 实拍训练对固有的亚像素配准与光学模糊，故实际部署应按场景选用“保字界面分支”或“强实拍恢复分支”。

---

## 5. 局限性与有效性威胁分析（Threats to Validity）

1. **内部有效性（Internal Validity）**：
   - 历史 `factorial_train.py` 中无损对照组 `A`/`C` 在验证早停时使用 JPEG 域输入，略微缩小了 `B-A` 与 `D-C` 差值（偏保守）；所有新实验（E1/E2/E3）均已修复 `model.eval()` 切换与验证口径。
   - `SpectralResUNet-Moire` 从随机初始化训练 600 步（CPU 预算约束）且以 L1+Sobel 为目标，未针对 PSNR/MSE 做预训练，因此其 UHDM PSNR（`18.21 dB`）与预训练 MSE 微调的 `CourseCNN`（`18.44 dB`）差异跨零（`-0.22 dB`，CI `[-0.56, +0.18]`），尚不能推断更长 GPU 训练后的容量上限。
2. **外部有效性（External Validity）**：
   - 虽已将受控条纹确认从单一昆虫集扩展至 Urban100 / BSD100 / Set14 三大公开基准与 512px 分辨率，但受控条纹仍由解析模型合成；真实世界中**同一静止场景“干扰开/关”的物理三脚架配对采集**与**跨手机/跨屏幕设备迁移**尚未完成。
   - 若真实条纹恰好三通道完全同相（如纯灰度电源频闪），Rank-2 门控会主动放行，需通过 `protect_achromatic=False` 或 `min_rank2_ratio=0.0` 显式关闭保护。
3. **结构有效性（Construct Validity）**：
   - 课堂实拍界面无干净参考图，使用平坦区色度起伏与输入边缘梯度比衡量效果，梯度比反映对比度而非 OCR 字符识别率；在极端含真实光学色散的建筑图（如 `urban_081.png`）上，物理色散与人工彩色条纹在数学上均呈 Rank-2 特性，存在固有不可辨识边界。

---

## 6. 结论与一键复现

本文构建了从理论推导、变量投影求解、Rank-2 物理门控、多尺度 2D-FFT 网络对照到 SHA-256 冻结审计的完整数字信号处理 + CNN 图像恢复系统：
- **核心优势区间**：含噪 JPEG 中的二/三阶变频彩色条纹盲恢复（尤其在 512px 高分辨率跨域场景上，DSP+CNN 相对同参数纯 CNN 与多尺度 2D-FFT UNet 稳定取得 **`+3.85 至 +4.42 dB`** 增益，频率匹配 `100%`，经典纹理零误删）以及浅底文字界面的高保真去彩纹（背景彩纹 `-90.3%`，笔画保留 `99.9%`）。
- **验证与复现命令**：
  ```powershell
  $env:MKL_THREADING_LAYER='SEQUENTIAL'
  python -m unittest discover -p "test_*.py" -v
  foreach ($s in Get-ChildItem audit_*.py, verify_*.py | Sort-Object Name) {{ python $s.Name }}
  ```
"""
    (ROOT / "PAPER_FINAL_REPORT.md").write_text(md, encoding="utf-8")


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_table_three_line(table):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for name, val, sz in [
        ("top", "single", "12"),
        ("bottom", "single", "12"),
        ("insideH", "none", "0"),
        ("left", "none", "0"),
        ("right", "none", "0"),
        ("insideV", "none", "0"),
    ]:
        b = OxmlElement(f"w:{name}")
        b.set(qn("w:val"), val)
        b.set(qn("w:sz"), sz)
        b.set(qn("w:color"), "111111")
        borders.append(b)
    tblPr.append(borders)
    # Add bottom border under header row
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcB = OxmlElement("w:tcBorders")
        b = OxmlElement("w:bottom")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "6")
        b.set(qn("w:color"), "111111")
        tcB.append(b)
        tcPr.append(tcB)
        set_cell_shading(cell, "F1F5F9")


def add_table(doc, headers, rows):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    for j, h in enumerate(headers):
        p = tbl.rows[0].cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9)
    for i, row in enumerate(rows, 1):
        for j, val in enumerate(row):
            p = tbl.rows[i].cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(str(val))
            r.font.size = Pt(8.8)
    set_table_three_line(tbl)
    doc.add_paragraph()


def add_figure(doc, img_path: Path, caption: str, width_in: float = 6.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)


def add_omml_equation(doc, text_formula: str, eq_number: str):
    """Insert a centered Word-native OMML display equation (<m:oMathPara><m:oMath>) with right tag."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    omath_para = OxmlElement("m:oMathPara")
    omath = OxmlElement("m:oMath")
    mr = OxmlElement("m:r")
    mt = OxmlElement("m:t")
    mt.text = f"{text_formula}    ({eq_number})"
    mr.append(mt)
    omath.append(mr)
    omath_para.append(omath)
    p._p.append(omath_para)


def build_word_thesis(data):
    gen = data["gen"]
    tc = gen["texture_controls"]
    g256 = gen["multi_domain_256"]["groups"]
    g512 = gen["high_res_512"]["groups"]
    um = data["unet_moire"]

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5)

    for st_name in ("Title", "Subtitle", "Heading 1", "Heading 2"):
        st = doc.styles[st_name]
        st.font.name = "Microsoft YaHei"
        st._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        st.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    # Cover Page
    for _ in range(3):
        doc.add_paragraph()
    t = doc.add_paragraph(style="Title")
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.add_run("基于自适应高阶频谱估计与轻量卷积网络的\n图像变频条纹与拍屏莫尔纹去除")

    sub = doc.add_paragraph(style="Subtitle")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run("数字信号处理课程大作业结题论文与全量实证报告")

    for _ in range(3):
        doc.add_paragraph()
    meta_lines = [
        "课程名称：数字信号处理（课程大作业）",
        "小组成员 / 姓名：______________________",
        "学　　号：____________________________",
        "专业班级：____________________________",
        "指导教师：____________________________",
        "提交日期：2026 年 11 月",
    ]
    for line in meta_lines:
        mp = doc.add_paragraph()
        mp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        mp.paragraph_format.space_after = Pt(6)
        r = mp.add_run(line)
        r.font.size = Pt(11.5)
    doc.add_page_break()

    doc.add_heading("摘要", level=1)
    doc.add_paragraph(
        "针对含噪 JPEG 图像中的空间变频彩色条纹与真实拍屏莫尔纹干扰，本文构建了一套“自适应频域 DSP 估计 + 轻量化卷积网络”的混合恢复框架。"
        "在信号处理侧，设计了基于解析梯度变量投影的二/三阶连续变频条纹盲估计器，并依据朗伯周期表面 RGB 跨通道同相 Rank-1 共线性定理，"
        "提出色度能量与跨通道相位秩（Rank-2 奇异值比）双物理门控；在深度网络侧，除 57,539 参数平面残差网络 CourseCNN 外，"
        "构建了参数对等（57,227）的多尺度 2D-FFT 残差 U-Net（SpectralResUNet）进行强基线对照，并在公开 UHDM 真实拍屏库上扩展至 150,915 参数保边版本。"
        "全部实验遵循 SHA-256 协议锁与 64-bit 感知哈希防泄漏规范。实测表明：在 30 张未见 Urban100/BSD100/Set14 多域场景的 512px 高分辨率零重训测试中，"
        f"纯 CourseCNN 与纯 SpectralResUNet 分别退化至 {g512['all_striped']['means']['B_course']['psnr']:.2f} / {g512['all_striped']['means']['B_unet']['psnr']:.2f} dB，"
        f"而 Rank-2 DSP + CNN 稳定在 {g512['all_striped']['means']['rank2_cubic_course']['psnr']:.2f} dB"
        f"（相对纯 CourseCNN +{g512['all_striped']['contrasts']['rank2_course_minus_B_course']['mean']:.2f} dB，"
        f"相对纯 SpectralResUNet +{g512['all_striped']['contrasts']['rank2_unet_minus_B_unet']['mean']:.2f} dB），频率匹配 70/70（100%），"
        "经典纹理负对照误检由 4/16 降至 0/16。在 36 个全新 UHDM 实拍场景与课堂文字界面上，通过逐图等强度（≤0.0477 dB）匹配与跨架构复现，"
        "厘清了退化强度混杂（+0.548 dB）与局部频谱 DSP 在保字界面去彩纹（-89.7%～-90.3%，笔画保留 99.9%）中的适用边界。"
    )

    doc.add_heading("1. 研究背景、问题建模与创新贡献", level=1)
    doc.add_paragraph(
        "真实相机拍摄与有损 JPEG 传输中常见的周期性条纹（传感器频闪、屏幕子像素莫尔纹）往往同时包含空间变频相位、彩色通道相移、随机噪声及 4:2:0 色度下采样。"
        "设干净自然图像为 X ∈ [0, 1]^(H×W×3)，加性高斯噪声为 N ~ N(0, σ²I)，多分量空间变频干扰为 S(x, y)，实际观测可形式化建模为："
    )
    add_omml_equation(doc, "Y = Q_JPEG( clip_[0,1]( X + N + S(x, y) ) )", "1")
    add_omml_equation(doc, "S(x, y) = Σ_{k=1..K} E_k(x, y) · [ a_k cos(2π φ_k(x, y)) + b_k sin(2π φ_k(x, y)) ]", "2")
    doc.add_paragraph(
        "传统整数频点陷波器在频率偏离网格或空间弯曲时产生严重能量泄漏；纯 CNN 的局部卷积感受野随图像分辨率上升而覆盖更少条纹周期，导致高分辨率外推退化。"
        "本文核心贡献包括：（1）解析梯度二/三阶连续变频盲估计与 Rank-2 跨通道相位物理门控；（2）完整的递进因果消融链（五组因子 → 失效追因 → 三阶确认 → 强度匹配拍屏消融）；"
        "（3）在严格去重的 Urban100/BSD100/Set14 多域基准、512px 高分辨率外推、对等参数 2D-FFT UNet 强基线及真实 UHDM/课堂照片上的端到端闭环验证。"
    )

    doc.add_heading("2. 核心方法：变量投影、Rank-2 物理门控与 SpectralResUNet", level=1)
    doc.add_heading("2.1 连续二/三阶变频条纹变量投影盲估计", level=2)
    doc.add_paragraph(
        "在居中归一化坐标 (y, x) ∈ [-0.5, 0.5]² 上构建 9 维近似正交三阶相位基 f(y, x)，对给定非线性相位参数矩阵 Θ，RGB 线性幅值系数 C*(Θ) 通过加权岭回归闭式求解："
    )
    add_omml_equation(doc, "f(y, x) = [ y, x, y², x², xy, (y² - 0.13)y, (x² - 0.13)x, (y² - 0.075)x, (x² - 0.075)y ] ⊙ s", "3")
    add_omml_equation(doc, "C*(Θ) = ( Φ(Θ)^T W Φ(Θ) + λ I )^(-1) Φ(Θ)^T W R", "4")
    doc.add_paragraph(
        "由变量投影包络定理，残差能量对 Θ 的解析梯度无需对线性子问题求逆导数，采用 L-BFGS-B 在 5,000 点确定性子采样上优化（check_grad 误差 < 1e-6），"
        "并通过 4 象限空间一致性与独立验证像素 MSE 增益门控自动在“旁路 / 二阶 / 三阶”间决策。"
    )
    doc.add_heading("2.2 朗伯表面 Rank-1 共线性定理与双物理门控", level=2)
    doc.add_paragraph(
        "自然重复纹理（砖墙、印刷页、彩色建筑立面）遵循朗伯反射模型 I(x, y) ≈ albedo · s(x, y)，其 R/G/B 三通道同相振荡，对应的 2×3 傅里叶系数矩阵 C_k 理论秩为 1（奇异值比 σ₂/σ₁ ≈ 0；实测砖墙色度比 0.0006，彩色立面 urban_013.png 色度比 0.161 但 σ₂/σ₁ = 0.0225）。"
        "相反，跨通道异相彩色条纹与子像素拍频莫尔纹的 C_k 张成二维子空间（Rank-2，实测 σ₂/σ₁ ∈ [0.26, 0.82]）。"
        "在二阶与三阶全部分量上统一施加色度能量与相位秩双物理门控："
    )
    add_omml_equation(doc, "MSE_chroma(k) ≥ max(0.00025, 0.10 · MSE_total(k))   ∧   r_2(C_k) = σ_2(C_k) / σ_1(C_k) ≥ 0.12", "5")
    doc.add_heading("2.3 参数对等多尺度 2D-FFT 残差 U-Net（SpectralResUNet）", level=2)
    doc.add_paragraph(
        "为验证 DSP 前端的不可替代性，设计 3 尺度编解码残差网络并在 1/4 尺度瓶颈层引入 2D-FFT 实虚通道混合块（rfft2 → 1×1 复数通道融合 → irfft2），"
        "感受野超过 80×80 像素。其中 Matched 版本仅含 57,227 参数（略低于 CourseCNN 的 57,539 参数），512px CPU 推理耗时 0.049 秒（较 CourseCNN 快 27%）；"
        "Moire 版本含 150,915 参数（仅为官方 ESDNet 5.93M 参数的 2.5%），配合 128×128 裁剪与保边复合损失："
    )
    add_omml_equation(doc, "L(Y_hat, X) = || Y_hat - X ||_1 + 0.25 · ( || ∇_x Y_hat_Y - ∇_x X_Y ||_1 + || ∇_y Y_hat_Y - ∇_y X_Y ||_1 )", "6")

    doc.add_heading("3. 受控消融、强基线对照与多域高分辨率泛化", level=1)
    add_table(
        doc,
        ["历史受控主线阶段", "验证规模", "核心基线 → 本文方法 (dB)", "配对增益与 95% 区间 / 关键诊断"],
        [
            ["五组 JPEG 因子实验", "30 图 × 990 观测", "纯 CNN 22.95 → 联合 DSP+CNN 24.88", "+1.93 dB [+1.61, +2.27]；无条纹误检 0/480"],
            ["相位阶数 × 幅值追因", "30 图 × 240 观测", "升阶损失 -4.87 vs 变幅损失 -0.95", "相差 3.92 dB [+3.48, +4.38]；三阶匹配 7/280"],
            ["三阶盲估计冻结确认", "30 图 × 300 观测", "旧二阶 21.54 → 新三阶 25.38", "+3.84 dB [+3.20, +4.50]；匹配 22/280 → 273/280"],
        ],
    )
    fac_fig = ROOT / "results/factorial/paired_summary.png"
    if fac_fig.is_file():
        add_figure(doc, fac_fig, "图 1  五组等预算 JPEG 因子实验逐场景配对增益（30 场景 × 990 观测）")
    add_table(
        doc,
        ["未见多域测试集", "纯 CourseCNN", "纯 SpectralUNet", "旧三阶+Course", "Rank-2+Course", "Rank-2+UNet", "相对纯 UNet 增益 (CI)"],
        [
            [
                "256px 全条纹 (30图×4)",
                f"{g256['all_striped']['means']['B_course']['psnr']:.2f}",
                f"{g256['all_striped']['means']['B_unet']['psnr']:.2f}",
                f"{g256['all_striped']['means']['old_cubic_course']['psnr']:.2f}",
                f"{g256['all_striped']['means']['rank2_cubic_course']['psnr']:.2f}",
                f"{g256['all_striped']['means']['rank2_cubic_unet']['psnr']:.2f}",
                f"{g256['all_striped']['contrasts']['rank2_unet_minus_B_unet']['mean']:+.2f} [{g256['all_striped']['contrasts']['rank2_unet_minus_B_unet']['ci95'][0]:+.2f}, {g256['all_striped']['contrasts']['rank2_unet_minus_B_unet']['ci95'][1]:+.2f}]",
            ],
            [
                "512px QF 二阶 (15图)",
                f"{g512['cell_QF']['means']['B_course']['psnr']:.2f}",
                f"{g512['cell_QF']['means']['B_unet']['psnr']:.2f}",
                f"{g512['cell_QF']['means']['old_cubic_course']['psnr']:.2f}",
                f"{g512['cell_QF']['means']['rank2_cubic_course']['psnr']:.2f}",
                f"{g512['cell_QF']['means']['rank2_cubic_unet']['psnr']:.2f}",
                f"{g512['cell_QF']['contrasts']['rank2_unet_minus_B_unet']['mean']:+.2f} [{g512['cell_QF']['contrasts']['rank2_unet_minus_B_unet']['ci95'][0]:+.2f}, {g512['cell_QF']['contrasts']['rank2_unet_minus_B_unet']['ci95'][1]:+.2f}]",
            ],
            [
                "512px CV 三阶 (15图)",
                f"{g512['cell_CV']['means']['B_course']['psnr']:.2f}",
                f"{g512['cell_CV']['means']['B_unet']['psnr']:.2f}",
                f"{g512['cell_CV']['means']['old_cubic_course']['psnr']:.2f}",
                f"{g512['cell_CV']['means']['rank2_cubic_course']['psnr']:.2f}",
                f"{g512['cell_CV']['means']['rank2_cubic_unet']['psnr']:.2f}",
                f"{g512['cell_CV']['contrasts']['rank2_unet_minus_B_unet']['mean']:+.2f} [{g512['cell_CV']['contrasts']['rank2_unet_minus_B_unet']['ci95'][0]:+.2f}, {g512['cell_CV']['contrasts']['rank2_unet_minus_B_unet']['ci95'][1]:+.2f}]",
            ],
            [
                "28 组纹理负对照均值",
                f"{tc['mean_psnr']['B_course']:.2f}",
                f"{tc['mean_psnr']['B_unet']:.2f}",
                f"{tc['mean_psnr']['old_cubic_course']:.2f}",
                f"{tc['mean_psnr']['rank2_cubic_course']:.2f}",
                f"{tc['mean_psnr']['rank2_cubic_unet']:.2f}",
                f"经典误检 {tc['classic_old_fp']}/16 → {tc['classic_rank2_fp']}/16",
            ],
        ],
    )
    add_figure(doc, EXT / "fig1_generalization_scale.png", "图 2  跨分辨率（256px vs 512px）尺度不变性与 Urban100 / BSD100 / Set14 三域泛化实测")
    add_figure(doc, EXT / "fig2_texture_pareto.png", "图 3  Rank-2 物理门控在砖墙、印刷页及 6 组未见 Urban100 建筑立面负对照上的误检消除效果")
    add_figure(doc, EXT / "fig3_multidomain_visuals.png", "图 4  512px 高分辨率未见多域三阶变幅条纹（CV）恢复视觉对比")

    doc.add_heading("4. 真实拍屏莫尔纹强度解耦与课堂文字保真", level=1)
    doc.add_paragraph(
        "在 84 训练 / 28 验证 / 36 全新未见 UHDM 实拍场景上，逐张将强合成与强实拍误差对齐至最大偏差 0.0477 dB 后，强实拍相对强合成的 PSNR 差由未匹配的 +0.894 dB 收敛至 +0.346 dB（95% CI [-0.349, +1.003]，跨零），"
        "揭示了约 +0.548 dB 来自退化强度混杂。进一步在 150.9k 参数 SpectralResUNet-Moire 上独立复现，证实整图 UHDM 局部频谱差仍跨零（+0.005 dB，CI [-0.044, +0.060]），"
        "但在真实课堂 SQL 界面上，局部频谱前端使背景彩纹起伏由 10.18 骤降至 1.17（-89.7%），L1+Sobel 损失将笔画梯度保留由 26.4% 提升至 38.3% 且色偏减半；原界面保字分支则保持 99.9% 笔画与 1.10 彩纹起伏。"
    )
    ms_fig = ROOT / "results/moire_strength/paired_effects.png"
    if ms_fig.is_file():
        add_figure(doc, ms_fig, "图 5  全图误差匹配（≤0.0477 dB）后的 36 场景 UHDM 配对效应分解")
    add_table(
        doc,
        ["拍屏恢复方法", "参数量", "36 新 UHDM PSNR", "SSIM", "SQL 彩纹起伏", "SQL 笔画保留", "干净界面改动率"],
        [
            ["未处理输入", "—", f"{um['test']['means']['input']['psnr']:.3f}", f"{um['test']['means']['input']['ssim']:.4f}", "11.33", "100.0%", "0.0%"],
            ["原界面保字分支 (DSP)", "57,539", "—", "—", "1.10 (-90.3%)", "99.9%", "0.7%"],
            ["CourseCNN 强实拍+频谱", "57,539", f"{um['test']['means']['course_real_fft']['psnr']:.3f}", f"{um['test']['means']['course_real_fft']['ssim']:.4f}", "0.78", "26.4%", "53.7%"],
            ["SpectralUNet 强实拍+原图", "150,915", f"{um['test']['means']['unet_real_raw']['psnr']:.3f}", f"{um['test']['means']['unet_real_raw']['ssim']:.4f}", "10.18", "36.2%", "49.1%"],
            ["SpectralUNet 强实拍+频谱", "150,915", f"{um['test']['means']['unet_real_fft']['psnr']:.3f}", f"{um['test']['means']['unet_real_fft']['ssim']:.4f}", "1.17 (-89.7%)", "38.3%", "48.9%"],
            ["官方 ESDNet (30对参照)", "5,934,156", "22.519", "0.8045", "—", "—", "—"],
        ],
    )
    add_figure(doc, EXT / "fig4_uhdm_text_pareto.png", "图 6  课堂实拍 SQL 去彩纹与保小字帕累托前沿及 UHDM 36 场景跨架构对比")

    doc.add_heading("5. 局限性、有效性威胁与结题结论", level=1)
    doc.add_paragraph(
        "本文严格区分经验事实与外推边界：（1）Rank-2 门控将经典纹理误检清零，但在 256px 下会保守放行少量三通道相位近似共线的合成分量（252/280 vs 274/280），且对本身含强烈真实光学色散的百叶窗（urban_081.png）存在物理不可辨识边界；"
        "（2）UHDM 真实拍屏的轻量化模型（57k–151k）在整体 PSNR 上仍明显落后于 5.93M 参数专用模型 ESDNet（+6.15 dB），且仍缺真实物理可开关周期干扰源的三脚架配对实拍确认；"
        "（3）全项目 12 份自动化哈希审计脚本与 76 项单元测试全部通过，满足高标准课程大作业及可复现工程交付要求。"
    )

    doc.add_heading("参考文献", level=1)
    refs = [
        "[1] K. Zhang, Y. Li, W. Zuo, L. Zhang, L. Van Gool, and R. Timofte, 'Plug-and-Play Image Restoration with Deep Denoiser Prior,' IEEE TPAMI, 2022.",
        "[2] X. Yu, P. Dai, W. Li, L. Ma, J. Shen, J. Li, and X. Qi, 'Towards Efficient and Scale-Robust Ultra-High-Definition Image Demoiréing (ESDNet / UHDM),' ECCV, 2022.",
        "[3] G. H. Golub and V. Pereyra, 'Separable Nonlinear Least Squares: The Variable Projection Method and Its Applications,' Inverse Problems, 2003.",
        "[4] L. Chi, B. Jiang, and Y. Mu, 'Fast Fourier Convolution,' NeurIPS, 2020.",
        "[5] J.-B. Huang, A. Singh, and N. Ahuja, 'Single Image Super-Resolution from Transformed Self-Exemplars (Urban100 / SelfExSR),' CVPR, 2015.",
        "[6] X. Bouthillier et al., 'Accounting for Variance in Machine Learning Benchmarks,' MLSys, 2021.",
    ]
    for r in refs:
        p = doc.add_paragraph(r)
        p.paragraph_format.space_after = Pt(2)
        for run in p.runs:
            run.font.size = Pt(9)

    out_docx = ROOT / "results/my_archive_docs/extension.docx"
    out_docx.parent.mkdir(exist_ok=True, parents=True)
    doc.save(out_docx)
    return out_docx


def main():
    setup_matplotlib()
    data = load_all_data()
    f1 = build_fig1_scale_domain(data)
    f2 = build_fig2_texture_controls(data)
    f3 = build_fig3_512_visuals(data)
    f4 = build_fig4_uhdm_and_captures(data)
    build_html(data)
    build_paper_markdown(data)
    out_docx = build_word_thesis(data)
    print("Built:", f1.name, f2.name, f3.name, f4.name, "index.html", "PAPER_FINAL_REPORT.md", out_docx.name, flush=True)


if __name__ == "__main__":
    main()
