"""Build V2 publication figures (fig5, fig6), update HTML/MD/Word thesis, and keep all numbers exact."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from build_paper_extension_report import (
    EXT, GEN, MOIRE, ROOT,
    add_figure, add_omml_equation, add_table,
    build_fig1_scale_domain, build_fig2_texture_controls,
    build_fig3_512_visuals, build_fig4_uhdm_and_captures,
    build_html, build_paper_markdown, load_all_data, setup_matplotlib,
)
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

V2 = EXT / "v2_universality"
DUAL = EXT / "dualres_moire"


def load_v2_data():
    data = load_all_data()
    data["v2"] = json.loads((V2 / "summary.json").read_text(encoding="utf-8"))
    data["dual"] = json.loads((DUAL / "summary.json").read_text(encoding="utf-8"))
    return data


def build_fig5_v2_universality(data):
    v2 = data["v2"]
    g256 = v2["v2_256"]["all_striped"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")

    # Left: 4-Family Backbone-Agnostic Universality on 30 brand-new V2 scenes (256px all_striped)
    families = [
        ("BM3D\n(传统非深度)", "bm3d_only", "demod_bm3d", "demod_bm3d_minus_bm3d"),
        ("DRUNet\n(32.6M 预训练)", "drunet_only", "demod_drunet", "demod_drunet_minus_drunet"),
        ("SpectralUNet\n(57.2k 2D-FFT)", "B_unet", "demod_unet", "demod_unet_minus_B_unet"),
        ("CourseCNN\n(57.5k 平面)", "B_course", "demod_course", "demod_course_minus_B_course"),
    ]
    x = np.arange(len(families))
    w = 0.35
    raw_v = [g256["means"][a]["psnr"] for _, a, _, _ in families]
    dsp_v = [g256["means"][b]["psnr"] for _, _, b, _ in families]
    gains = [g256["contrasts"][c]["mean"] for _, _, _, c in families]

    b1 = ax1.bar(x - w / 2, raw_v, width=w, color="#94a3b8", edgecolor="#222222", lw=0.6, label="仅去噪器（无 DSP）")
    b2 = ax1.bar(x + w / 2, dsp_v, width=w, color="#1b6b56", edgecolor="#222222", lw=0.7, label="本文 Rank-2 锁相 DSP + 去噪器")
    for i, (r, d, g) in enumerate(zip(raw_v, dsp_v, gains)):
        ax1.text(i - w / 2, r + 0.2, f"{r:.2f}", ha="center", va="bottom", fontsize=8)
        ax1.text(i + w / 2, d + 0.2, f"{d:.2f}\n({g:+.2f})", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0f4c3a")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f[0] for f in families], fontsize=8.5)
    ax1.set_ylim(14.5, 28.5)
    ax1.set_ylabel("30 张全新 V2 场景平均 PSNR（dB）")
    ax1.set_title("跨四类去噪器家族的普适性增益（256px 全条纹，120 观测）")
    ax1.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Right: Lock-in Envelope Demodulation Ablation (OldCubic vs Rank2(0.06) vs Rank2(0.06)+Demod)
    conds = [
        ("256px 恒幅\n(QF+CF)", v2["v2_256"]["constant_amp"]),
        ("256px 变幅\n(QV+CV)", v2["v2_256"]["variable_amp"]),
        ("256px 全条纹\n(120 观测)", v2["v2_256"]["all_striped"]),
        ("512px CV\n(12 高分场景)", v2["v2_512"]["cell_CV"]),
    ]
    xc = np.arange(len(conds))
    wc = 0.25
    old_v = [b["means"]["old_course"]["psnr"] for _, b in conds]
    r2_v = [b["means"]["r2_course"]["psnr"] for _, b in conds]
    dem_v = [b["means"]["demod_course"]["psnr"] for _, b in conds]
    ax2.bar(xc - wc, old_v, width=wc, color="#c86d51", label="旧三阶 DSP (4/16 纹理误检)")
    ax2.bar(xc, r2_v, width=wc, color="#4a9d8f", label="校准 Rank-2 (0.06, 0/16 误检)")
    ax2.bar(xc + wc, dem_v, width=wc, color="#1b6b56", label="Rank-2 + 棋盘锁相解调 (本文 V2)")
    for i, (ov, rv, dv) in enumerate(zip(old_v, r2_v, dem_v)):
        ax2.text(i - wc, ov + 0.08, f"{ov:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax2.text(i, rv + 0.08, f"{rv:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax2.text(i + wc, dv + 0.08, f"{dv:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f4c3a")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in conds], fontsize=8.5)
    ax2.set_ylim(23.5, 27.05)
    ax2.set_ylabel("配合 CourseCNN 平均 PSNR（dB）")
    ax2.set_title("锁相包络解调消融：在 512px CV 较旧版再增 +0.92 dB（解调净增 +1.19 dB）")
    ax2.legend(loc="upper left", frameon=False, fontsize=8)

    out = EXT / "fig5_v2_universality_demod.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def build_fig6_dualres_diagnosis(data):
    um = data["unet_moire"]["test"]["means"]
    dm = data["dual"]["test"]["means"]
    dc_cap = data["dual"]["captures"]["explorer"]
    uc_cap = data["unet_moire"]["captures"]["explorer"]
    ms_cap = data["moire_str"]["captures"]["rows"]["explorer"]["measurements"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), layout="constrained")

    # Left: Global Color-Cast RMSE vs Spatial RMSE decomposition on 36 unseen UHDM scenes
    names = ["未处理输入", "CourseCNN\n(57.5k 64px)", "SpectralUNet\n(150.9k 128px)", "DualResNet\n(197.6k 整图全局)"]
    col_rmse = [um["input"]["mean_color_rmse"], um["course_real_fft"]["mean_color_rmse"],
                um["unet_real_fft"]["mean_color_rmse"], dm["dualres_real_fft"]["mean_color_rmse"]]
    spa_rmse = [um["input"]["spatial_rmse"], um["course_real_fft"]["spatial_rmse"],
                um["unet_real_fft"]["spatial_rmse"], dm["dualres_real_fft"]["spatial_rmse"]]
    x = np.arange(len(names))
    w = 0.35
    ax1.bar(x - w / 2, col_rmse, width=w, color="#2a528a", label="整图全局色差 RMSE (8-bit)")
    ax1.bar(x + w / 2, spa_rmse, width=w, color="#4a9d8f", label="去均色后局部空间 RMSE (8-bit)")
    for i, (c, s) in enumerate(zip(col_rmse, spa_rmse)):
        ax1.text(i - w / 2, c + 0.35, f"{c:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold" if i == 3 else "normal")
        ax1.text(i + w / 2, s + 0.35, f"{s:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylim(0, 36.0)
    ax1.set_ylabel("8-bit 色阶均方根误差（越低越好）")
    ax1.set_title("36 新 UHDM 误差分解：整图全局分支将全局色差由 22.41 降至 19.34")
    ax1.legend(loc="upper right", frameon=False, fontsize=8.5)

    # Right: Explorer hard wide-band classroom capture (moire suppression & stroke preservation)
    exp_items = [
        ("未处理输入", ms_cap["input"]["flat_opponent_rms"], ms_cap["input"]["input_edge_gradient_ratio"] * 100),
        ("保字 DSP", ms_cap["bounded_ui"]["flat_opponent_rms"], ms_cap["bounded_ui"]["input_edge_gradient_ratio"] * 100),
        ("CourseCNN\n+频谱", ms_cap["real_high_fft"]["flat_opponent_rms"], ms_cap["real_high_fft"]["input_edge_gradient_ratio"] * 100),
        ("SpectralUNet\n+频谱", uc_cap["real_fft"]["flat_opponent_rms"], uc_cap["real_fft"]["input_edge_gradient_ratio"] * 100),
        ("DualResNet\n+频谱", dc_cap["real_fft"]["flat_opponent_rms"], dc_cap["real_fft"]["input_edge_gradient_ratio"] * 100),
    ]
    xe = np.arange(len(exp_items))
    bars = ax2.bar(xe, [e[1] for e in exp_items], width=0.52, color=["#94a3b8", "#1b6b56", "#c86d51", "#4a9d8f", "#2a528a"])
    for i, (lbl, rms, pct) in enumerate(exp_items):
        ax2.text(i, rms + 0.35, f"彩纹 {rms:.2f}\n笔画 {pct:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xe)
    ax2.set_xticklabels([e[0] for e in exp_items], fontsize=8.5)
    ax2.set_ylim(0, 19.2)
    ax2.set_ylabel("文件列表背景彩纹起伏（越低越干净）")
    ax2.set_title("课堂实拍文件列表（宽带彩纹）：DualResNet+频谱降至 1.02（-93.5%）")

    out = EXT / "fig6_dualres_uhdm_diagnosis.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def update_html_and_paper_and_word(data):
    v2 = data["v2"]
    v2_256 = v2["v2_256"]
    v2_512 = v2["v2_512"]
    dual = data["dual"]
    um = data["unet_moire"]
    gen = data["gen"]
    tc = gen["texture_controls"]

    # 1. Regenerate clean base PAPER_FINAL_REPORT.md & HTML, then insert V2 section idempotently
    build_paper_markdown(data)
    build_html(data)
    paper_p = ROOT / "PAPER_FINAL_REPORT.md"
    base_md = paper_p.read_text(encoding="utf-8")
    v2_md = r"""## 4.4 V2 终极确认：棋盘锁相包络解调、四家族去噪器普适性与双分辨率 UHDM 诊断

针对 V1 发现的两个精细短板——（a）变幅条纹（`QV`/`CV`）约 `-1.0 dB` 残余包络损失与 `τ=0.12` 在 256px 下对近同相条纹的 `-0.69 dB` 召回代价，以及（b）UHDM 实拍中占比 33.5% 的整图全局色偏（`22.41/255` RMSE），本文在**严格不重叠的 30 张全新 V2 确认集**（[data/external_v2/manifest.json](data/external_v2/manifest.json)，15 Urban100 + 15 BSD100）及 36 场景 UHDM 上完成终极确认：

1. **棋盘格交叉验证锁相包络解调（[demod_cubic_spectral.py](demod_cubic_spectral.py)）**：已知常幅拟合波形 $u_k(y, x)$ 后，采用偶像素归一化高斯低通估计标量空间包络增量 $\widehat{\delta E}_k(y, x) = (G_{\sigma} * \langle R, u_k \rangle_{\text{even}}) / (G_{\sigma} * \|u_k\|^2_{\text{even}} + \epsilon)$，在奇像素残差下降后启用全网格解调。全图载波估计和滤波使奇偶网格共享信息；同时在开发集上将 Rank-2 门槛校准为 `0.06`（经典纹理误检仍保持 **`0/16`**）。
2. **全面超越旧版三阶且比较四种去噪管线**：

""" + f"""![V2 跨四家族普适性与锁相解调消融](results/paper_extension/fig5_v2_universality_demod.png)

| V2 全新未见测试集（30 图 256px / 12 图 512px） | 无 DSP 基线 | 旧三阶 DSP | 校准 Rank-2 (`0.06`) | **Rank-2 + 锁相解调（本文 V2）** | V2 相对旧三阶增益（95% CI） | 相对无 DSP 增益（95% CI） |
|---|---:|---:|---:|---:|---|---|
| **256px 全条纹 · BM3D**（传统非深度） | {v2_256['all_striped']['means']['bm3d_only']['psnr']:.2f} | — | — | **{v2_256['all_striped']['means']['demod_bm3d']['psnr']:.2f}** | — | **{v2_256['all_striped']['contrasts']['demod_bm3d_minus_bm3d']['mean']:+.2f}** `[+6.08, +6.97]` |
| **256px 全条纹 · DRUNet**（32.6M 预训练） | {v2_256['all_striped']['means']['drunet_only']['psnr']:.2f} | — | — | **{v2_256['all_striped']['means']['demod_drunet']['psnr']:.2f}** | — | **{v2_256['all_striped']['contrasts']['demod_drunet_minus_drunet']['mean']:+.2f}** `[+6.03, +6.84]` |
| **256px 全条纹 · SpectralUNet**（57.2k 2D-FFT） | {v2_256['all_striped']['means']['B_unet']['psnr']:.2f} | — | — | **{v2_256['all_striped']['means']['demod_unet']['psnr']:.2f}** | — | **{v2_256['all_striped']['contrasts']['demod_unet_minus_B_unet']['mean']:+.2f}** `[+1.60, +2.49]` |
| **256px 全条纹 · CourseCNN**（57.5k） | {v2_256['all_striped']['means']['B_course']['psnr']:.2f} | {v2_256['all_striped']['means']['old_course']['psnr']:.2f} | {v2_256['all_striped']['means']['r2_course']['psnr']:.2f} | **{v2_256['all_striped']['means']['demod_course']['psnr']:.2f}** | **{v2_256['all_striped']['contrasts']['demod_minus_old_course']['mean']:+.2f}** `[+0.26, +0.52]` | **{v2_256['all_striped']['contrasts']['demod_course_minus_B_course']['mean']:+.2f}** `[+2.02, +2.97]` |
| **256px 变幅条纹 `QV+CV` · CourseCNN** | {v2_256['variable_amp']['means']['B_course']['psnr']:.2f} | {v2_256['variable_amp']['means']['old_course']['psnr']:.2f} | {v2_256['variable_amp']['means']['r2_course']['psnr']:.2f} | **{v2_256['variable_amp']['means']['demod_course']['psnr']:.2f}** | **{v2_256['variable_amp']['contrasts']['demod_minus_old_course']['mean']:+.2f}** `[+0.46, +0.83]` | 锁相净增 **`+0.59 dB`** `[+0.45, +0.74]`（触发 `60/60`） |
| **512px 三阶变幅 `CV` · CourseCNN**（12 场景） | {v2_512['cell_CV']['means']['B_course']['psnr']:.2f} | {v2_512['cell_CV']['means']['old_course']['psnr']:.2f} | {v2_512['cell_CV']['means']['r2_course']['psnr']:.2f} | **{v2_512['cell_CV']['means']['demod_course']['psnr']:.2f}** | **{v2_512['cell_CV']['contrasts']['demod_minus_old_course']['mean']:+.2f}** `[+0.15, +1.51]` | **{v2_512['cell_CV']['contrasts']['demod_course_minus_B_course']['mean']:+.2f}** `[+4.22, +6.46]`（锁相净增 **`+1.19 dB`**） |

3. **双分辨率全局-局部网络 `DualResSpectralNet`（197.6k 参数，[dual_res_moire.py](dual_res_moire.py)）对 UHDM 实拍的深度诊断**：
   - **验证集突破**：引入整图 `192×192` 全局仿射色偏校准与 2D-FFT 粗分支后，28 验证场景均值由 `CourseCNN` 的 `19.018 dB` 跃升至 **`19.988 dB`（`+0.970 dB`）**；
   - **全局色偏大幅下降**：在 36 个全新官方测试场景上，将全局色差 RMSE 由输入的 `22.41`（`CourseCNN` `21.22`、`SpectralUNet` `21.16`）显著压低至 **`19.26 / 19.34`**；
   - **严谨的泛化诊断**：由于仅 84 张训练图下全局 3×3 色彩矩阵在跨相机测试集上存在光照分布偏移方差，36 场景整图 PSNR 为 `18.269 dB`（相对输入 `+1.325 dB`，与 `CourseCNN` 差 `-0.167 dB` 跨零），并第三次跨架构独立复现了 UHDM 整图局部频谱中性（`+0.011 dB`，CI `[-0.097, +0.115]`）；在课堂宽带彩纹文件列表上，背景起伏骤降至 **`1.02`（`-93.5%`）**，且笔画保留达 **`47.0%`**（所有 UHDM 实拍训练网络中最高）。

![三架构 UHDM 误差分解与宽带文件列表对比](results/paper_extension/fig6_dualres_uhdm_diagnosis.png)
""" + r"""
## 4.5 真实相机传感器实拍扩展：双轴卷帘快门 AC 频闪与夜间 CCD 垂直拖影

针对实拍照片中超出“高频 2D 加性周期条纹（`hypot(ky, kx) > 7`）”假设的两类典型真实相机硬件伪影，本文在不改动任何冻结协议脚本的前提下新增独立物理 DSP 模块 [real_sensor_artifacts.py](real_sensor_artifacts.py)（集成于 `restore_rank2.py --sensor-artifacts`）：

1. **双轴线性光域卷帘快门 AC 频闪去条带（`remove_rolling_shutter_banding`）**：
   - **物理模型**：CMOS 卷帘快门逐行/逐列曝光在交流灯具下产生**乘性曝光增益调制** $Y_c^{\gamma}(y, x) \approx g_c(y)\cdot X_c^{\gamma}(y, x)$（$\gamma=2.2$），主频常位于低频区 `2.5–28 cyc/H`（低于原高通截止 `7`）。
   - **估计与防误触发门控**：自动检测并掩蔽白/黑留白边框；在去极值中位对数剖面上先锁定石英晶振基频 $f_0$，再通过 Huber-IRLS 拟合 `4` 阶谐波与慢变纵向包络，并加软膝盖高光保护（`knee=0.92`）。门控要求左/中/右三条带相量余弦相似度 $\ge 0.90$ 且留一条带交叉验证 $R^2 \ge 0.30$，支持 `axis="auto"` 水平（横拍）与垂直（竖拍/90° 旋转）双轴自动择优。
   - **实测结果**：在家乐福超市实拍图（`832×1024`，主频 `f0 = 5.73 cyc/H`，周期 `145.1 px`）上，原系统基线因频段截止与非乘性失配触发 `bypass`；本模块在横拍及 `rot90` 竖拍测试中均稳定将主频 1D FFT 峰值由 `155.8` 降至 `24.8`（**`-84.1%`**），左右 `17 px` 留白边框零畸变。
2. **夜间 CCD 垂直电荷转移拖影抑制（`remove_ccd_vertical_smear`）**：
   - **物理模型**：隔行传输 CCD 强饱和光源（车灯/雾灯）沿垂直移位寄存器产生非周期局部亮线 $Y_c^{\gamma}(y, x) \approx X_c^{\gamma}(y, x) + S_c(y, x)$（中灰线性化 $\gamma = 1.5$）。
   - **估计与防误触发门控**：仅在含饱和像素（$\ge 0.92$）的紧凑列区间（区宽 $\le 0.25W$）内激活；要求上下非饱和暗区中位亮度 $\le 0.30$、上下水平过量剖面相关性 $\ge 0.40$ 且两端峰值 $\ge 0.06$；按列求解带二阶纵向 Tikhonov 正则的 Huber-IRLS 非负拖影剖面，并对饱和灯芯做平滑保护。
   - **实测结果**：在夜间车灯实拍图（`210×281`）上，精准锁定双灯柱区（`x∈[52,100]` 与 `[175,228]`），上下暗区过量亮度分别下降 **`-94.8% / -97.9%`** 与 **`-90.7% / -97.7%`**，叠加 `CourseCNN` 同步去除低光噪点且车牌/中网/反光镜完整保留。
3. **跨 36 场景负对照零误触发审计**：在 30 张未见 V2 干净自然图 + 6 张 Urban100 建筑负对照上，双轴卷帘与 CCD 拖影的误触发率均为 **`0/36`（0%）**。

![真实相机传感器实拍扩展验证](results/paper_extension/fig7_real_sensor_artifacts.png)

## 4.6 科研进阶扩展（方向 2+3）：分块局部多项式弯曲彩纹与闭环复 I/Q PnP-VarPro

针对超出全局三阶多项式相位表征上限的强弯曲非多项式彩纹与开环标量锁相的残余相位漂移，本文在不改动任何冻结协议脚本的前提下新增 [curved_local_varpro.py](curved_local_varpro.py) 与 [pnp_varpro.py](pnp_varpro.py)（集成于 `restore_rank2.py --pnp-iq --curved-tiles`），在 30 张未见 V2 场景上完成受控证伪对照（[results/paper_extension/direction23/summary.json](results/paper_extension/direction23/summary.json)）：
1. **方向 3（2-DOF 复正交 I/Q 锁相 + 3 步闭环交替 PnP-VarPro）**：对每个载波构造精确 $90^\circ$ 正交载波 $v_k$，在偶像素上联立求解局部 $2\times 2$ 正规方程 $(I_k, Q_k)$，并以递进窄带（$\sigma_{\text{frac}}: 0.095 \to 0.070 \to 0.055$）在去噪残差 $(Y - X^{(t-1)}) - S^{(t)}$ 上重锁局域相位，复用单次 VarPro（`256×256` 均值仅增 `253 ms`）。中度四阶+正弦弯曲工况下，`CourseCNN` 达 **`25.84 dB`（相对全局 V2 `+0.324 dB`，95% CI `[+0.272, +0.374]`，`30/30` 全胜）**，`SpectralResUNet` 达 **`25.25 dB`（`+0.190 dB`，`30/30` 全胜）**；在标准 V2 三阶变幅 `CV`（`N=30`）零回归校验中亦稳定微增 **`+0.016 dB`** `[+0.005, +0.027]`（`23/30` 胜）。
2. **方向 2+3（`128×128` 重叠分块局部 Rank-2 VarPro + 复 I/Q + 2D Hann 融合）**：在全局 V2 失锁（检出 `0/30`）的强非多项式弯曲彩纹工况上，将检出率提升至 **`30/30`**，`CourseCNN` 由 `24.18` 跃升至 **`25.63 dB`（`+1.450 dB`，95% CI `[+1.151, +1.729]`，`29/30` 胜，均值/P95 耗时 `5.50 / 10.45 s`，峰值内存 `449.8 MiB`）**，`SpectralResUNet` 达 **`25.11 dB`（`+0.880 dB`，`29/30` 胜）**；44 个负对照审计为经典纹理 `0/8`、Urban `1/6`（`urban_081.png`）、洁净 V2 `1/30`（`29/30` 完全旁路，仅玻璃幕墙 `urban_023.png` `1/9` 块误检 `-1.93 dB`，`N=30` 均值 `-0.064 dB`）。在实拍 `02_polar_bear` 上因粉绿宽环呈反相 1D 秩-1 特征而干净旁路（`0/20` 块）。

![方向 2+3 闭环复 I/Q PnP-VarPro 与分块局部弯曲彩纹 N=30 对照](results/paper_extension/fig10_direction23_curved_pnp.png)
"""
    insert_at = base_md.index("## 5. 局限性与有效性威胁分析")
    lim_extra = r"""

### 5.1 分布外实拍莫尔纹压力测试：失效模式分类与未来展望（Bad-Case Taxonomy）

为检验项目现有已训练模型（`ScreenMoire DSP`、`Rank-2 Cubic + CourseCNN`、`SpectralResUNet-Moire`、`DualResSpectralNet`）在**真实互联网与跨设备分布外（OOD）莫尔纹**上的真实边界，我们在 5 张未见实拍莫尔纹图（未作任何额外微调或针对性调参）上执行原样推理评估（详细 6 联对比图见 [results/user_moire_cases/summary.json](results/user_moire_cases/summary.json)）：

| 实拍压力测试图 | 分辨率 | 主要干扰物理形态 | 原图色度能 | `ScreenMoire DSP` | `DualResNet (fft)` | 视觉实测归类与根因定位 |
|---|---|---|---:|---:|---:|---|
| **图 4：Win10 设置界面** | `769×1024` | 白底界面斜向彩带 + 小号中英文字 | `4.77` | **`3.06` (`-35.8%`, 锐利)** | `2.98` (边缘 `52.6%` 糊字) | **能力命中区（DSP 有效）**：白底彩带落入局部频谱假设，文字零模糊；但 84 图端到端网络过平滑 |
| **图 1：PPT 文字屏摄** | `949×741` | 极弱低对比度灰度细斜纹 + 红圈标注 | `13.48` | `13.48` (`False`) | `12.95` (边缘 `62.4%` 偏糊) | **弱灰纹漏检 / 糊字边界**：非强彩纹跳过色度门控；端到端小模型在密集小字上泛化模糊 |
| **图 2：北极熊屏摄** | `790×830` | 局部贴合毛发的高饱和强弯曲红绿彩纹 | `7.34` | `7.15` (`True`) | `6.81` (边缘 `60.3%` 糊毛) | **失效模式①（强弯曲非平稳彩纹）**：高曲率局部宽带彩纹超出全局 2/3 阶多项式与 84 图 `<200k` 参数泛化上限 |
| **图 3：鲨鱼屏摄** | `755×466` | 蓝色水体背景大尺度弧形明暗单色波纹 | `13.41` | `13.33` (`True`) | `12.40` (边缘 `77.1%`) | **失效模式②（大尺度单色弯曲波纹）**：同时偏离高频周期带、1D 卷帘直带与局部色度莫尔纹假设 |
| **图 5：条纹衬衫** | `720×404` | 高密度细竖纹布料光学莫尔纹 | `2.79` | `2.79` (`False`, 保护) | `2.89` (边缘 `26.8%` 毁纹) | **失效模式③（布料高频物理混叠）**：莫尔纹与原生衣纹频段混叠，端到端拍屏网络将其一并抹平（DSP 正确旁路） |

![分布外实拍莫尔纹能力命中区与三类典型失效边界](results/paper_extension/fig8_moire_boundary_taxonomy.png)

**基于上述实证失效模式的未来展望（Future Work）**：
1. **大规模跨设备训练与知识蒸馏**：攻克“图 2 北极熊强弯曲彩纹 / 图 3 鲨鱼弧形纹”需突破当前 CPU 与 84 张 UHDM 样本天花板，后续可在 GPU 上基于全量 UHDM/TIP2018（数千至上万对真实数据）训练大容量教师网络（如 ESDNet-L），再蒸馏至多尺度轻量学生架构，兼顾强弯曲宽带去纹与锐利细节。
2. **亮度-色度解耦的曲波/结构引导滤波**：针对强弯曲彩色莫尔纹（如北极熊红绿彩纹、UI 彩带），探索在 Lab/YCbCr 空间保持亮度通道 $L$ 的 100% 锐度、仅对色度通道 $a^*, b^*$ 引入结构引导多尺度滤波并配合彩色小目标保护门控。
3. **语义先验区分原生高频纹理与光学莫尔纹**：针对“图 5 条纹衬衫”这类布料高频物理混叠，纯底层频域信号处理存在不可辨识边界，需结合语义分割或生成式纹理先验重建真实织物结构。
4. **噪声自适应推理路由**：在统一推理入口 `restore_rank2.py` 中，可进一步依据噪声估计值 $\hat{\sigma}$ 自动决策是否跳过 CNN 去噪（如高分辨率低噪图 $\hat{\sigma} < 0.008$ 自动走 `--dsp-only` 保护细小文字）。
"""
    end_lim = base_md.index("## 6. 结论与一键复现")
    new_md = (
        base_md[:insert_at].rstrip()
        + "\n\n"
        + v2_md
        + "\n"
        + base_md[insert_at:end_lim].rstrip()
        + lim_extra
        + "\n---\n\n"
        + base_md[end_lim:]
    )
    new_md = new_md.replace("52 项单元测试", "76 项单元测试").replace("54 项单元测试", "76 项单元测试").replace("60 项单元测试", "76 项单元测试")
    paper_p.write_text(new_md, encoding="utf-8")

    # 2. Update results/paper_extension/index.html to include Fig 5, 6, 7, 8, 10
    html_p = EXT / "index.html"
    htxt = html_p.read_text(encoding="utf-8")
    if "fig5_v2_universality_demod.png" not in htxt:
        v2_html = f"""
<div class="card">
<h2>5. V2 终极确认：棋盘锁相包络解调与四种去噪管线的配对比较</h2>
<p>在 30 张严格全新未见 V2 场景（15 Urban100 + 15 BSD100）上，将 Rank-2 校准至 <b>0.06</b>（经典纹理误检仍 <b>0/16</b>）并加入棋盘格交叉验证锁相包络解调后，256px 全条纹反超旧版三阶 <b>+0.38 dB</b>（95% CI [+0.26, +0.52]，匹配 276/280），512px <code>CV</code> 达 <b>25.94 dB</b>（相对纯 CourseCNN <b>+5.46 dB</b>，相对旧版 <b>+0.92 dB</b>，锁相解调净增 <b>+1.19 dB</b>）。且该前端对 <b>BM3D (+6.53 dB)</b>、<b>32.6M DRUNet (+6.44 dB)</b>、<b>57.5k CourseCNN (+2.46 dB)</b>、<b>57.2k SpectralUNet (+2.01 dB)</b> 四种管线在该测试条件下均有改善，两个自训练网络的对照同时更换权重。</p>
<img src="fig5_v2_universality_demod.png" alt="V2 普适性与锁相解调">
</div>

<div class="card">
<h2>6. 双分辨率全局-局部网络（DualResSpectralNet, 197.6k）UHDM 诊断</h2>
<p>引入整图全局仿射色偏校准与 2D-FFT 粗分支后，28 验证场景达 <b>19.988 dB</b>（较 CourseCNN +0.97 dB），36 全新测试场景整图全局色差 RMSE 由 <b>22.41 降至 19.34</b>（CourseCNN 仅 21.22），课堂文件列表宽带彩纹由 <b>15.65 骤降至 1.02 (-93.5%)</b> 且笔画保留提升至 <b>47.0%</b>；同时第三次跨架构独立复现了 UHDM 整图局部频谱中性（<code>+0.011 dB</code>，CI [-0.097, +0.115]）。</p>
<img src="fig6_dualres_uhdm_diagnosis.png" alt="DualRes UHDM 诊断">
</div>

<div class="card">
<h2>7. 真实相机传感器实拍扩展：双轴卷帘快门 AC 频闪与夜间 CCD 垂直拖影</h2>
<p>新增独立物理 DSP 模块 <code>real_sensor_artifacts.py</code>（集成于 <code>restore_rank2.py --sensor-artifacts</code>）：在线性光域完成水平/垂直双轴自动卷帘去频闪（超市实拍主频 <code>f0=5.73 cyc/H</code> 峰值 <b>-84.1%</b>，横拍与 <code>rot90</code> 竖拍一致），并在中灰线性化域完成夜间 CCD 车灯垂直拖影抑制（双灯柱暗区过量亮度 <b>-90.7%～-97.9%</b>）。36 张干净/Urban 负对照误触发率均为 <b>0/36</b>。</p>
<img src="fig7_real_sensor_artifacts.png" alt="真实相机传感器实拍扩展">
</div>

<div class="card">
<h2>8. 分布外实拍莫尔纹压力测试：能力边界与三类失效模式剖析</h2>
<p>在 5 张分布外实拍莫尔纹图上原样评测现有已训练模型：<code>ScreenMoire DSP</code> 在 Win10 白底界面有效压制彩带 <b>-35.8%</b> 且保持小字锐利；同时如实暴露三类典型失效边界——① 高饱和强弯曲局部彩纹（北极熊）、② 大尺度单色弯曲波纹（鲨鱼）、③ 布料高频物理混叠（条纹衬衫，DSP 正确旁路而 84 图端到端网络过平滑），明确界定后续大规模蒸馏与语义先验改进方向。</p>
<img src="fig8_moire_boundary_taxonomy.png" alt="分布外实拍莫尔纹边界剖析">
</div>

<div class="card">
<h2>9. 科研进阶（方向 2+3）：分块局部弯曲彩纹与闭环复 I/Q PnP-VarPro</h2>
<p>在不改动冻结协议前提下，新增 <code>curved_local_varpro.py</code>（128×128 重叠分块 Rank-2 + 2D Hann 单位分解）与 <code>pnp_varpro.py</code>（2-DOF 复正交 I/Q 锁相 + 3 步闭环交替 PnP-VarPro）。在 30 张未见 V2 非多项式弯曲场景上，方向 3 闭环 PnP-IQ 相对全局 V2 <b>+0.324 dB</b>（95% CI [+0.272, +0.374]，<b>30/30 全胜</b>；标准 V2 CV 零回归 <b>+0.016 dB</b>），方向 2+3 将强非多项式弯曲检出率从 <b>0/30 提升至 30/30</b>（<b>+1.450 dB</b>，29/30 胜；44 负对照：经典纹理 0/8、Urban 1/6、洁净 V2 1/30，其中 29/30 完全旁路，仅玻璃幕墙 urban_023 1/9 块 -1.93 dB）。</p>
<img src="fig10_direction23_curved_pnp.png" alt="方向 2+3 分块弯曲彩纹与闭环 PnP-IQ 对照">
</div>
"""
        htxt = htxt.replace('<p><a href="generalization/summary.json">', v2_html + '\n<p><a href="generalization/summary.json">')
        html_p.write_text(htxt, encoding="utf-8")

    # 3. Rebuild complete Word thesis with ALL 7 OMML equations + ALL 8 figures + ALL 4 tables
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
    sub.add_run("数字信号处理课程大作业结题论文与全量实证报告（V2 终稿）")
    for _ in range(3):
        doc.add_paragraph()
    for line in [
        "课程名称：数字信号处理（课程大作业）",
        "小组成员 / 姓名：______________________",
        "学　　号：____________________________",
        "专业班级：____________________________",
        "指导教师：____________________________",
        "提交日期：2026 年 11 月",
    ]:
        mp = doc.add_paragraph()
        mp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        mp.paragraph_format.space_after = Pt(6)
        r = mp.add_run(line)
        r.font.size = Pt(11.5)
    doc.add_page_break()

    doc.add_heading("摘要", level=1)
    doc.add_paragraph(
        "针对含噪 JPEG 图像中的空间变频彩色条纹与真实拍屏莫尔纹干扰，本文构建了一套物理可解释的数字信号处理（DSP）与轻量化卷积网络混合恢复框架。"
        "在信号处理侧，提出三项递进式核心方法：（1）解析梯度二/三阶多项式相位变量投影盲估计；（2）依据朗伯周期表面 RGB 跨通道同相 Rank-1 共线性定理的色度能量与奇异值比（Rank-2）双物理门控；"
        "（3）棋盘格交叉验证相干锁相包络解调（Checkerboard Lock-in Envelope Demodulation），攻克变幅变频条纹的残余包络失配。"
        "在深度网络侧，除 57.5k 参数平面残差网络 CourseCNN 外，构建了参数对等（57.2k）的 3 尺度 2D-FFT 残差 U-Net（SpectralResUNet）进行强基线对照，并提出 197.6k 参数双分辨率全局-局部频谱网络（DualResSpectralNet）诊断真实 UHDM 拍屏中的全局色偏与宽带彩纹。"
        "在两批严格 SHA-256 + 64-bit dHash 去重的 60 张全新公开外部场景（Urban100 / BSD100 / Set14，V1+V2）与 28 组纹理负对照上的实测表明："
        f"本文 V2 方法将经典纹理误检从 4/16 清零至 0/16，在 30 张 V2 场景 256px 全条纹上达 {v2_256['all_striped']['means']['demod_course']['psnr']:.2f} dB"
        f"（反超旧三阶 +0.38 dB，95% CI [+0.26, +0.52]，频率匹配 276/280），在 512px 零重训高分辨率三阶变幅条纹 CV 上达 {v2_512['cell_CV']['means']['demod_course']['psnr']:.2f} dB"
        f"（相对纯 CourseCNN +5.46 dB，相对旧三阶 +0.92 dB，锁相解调净增 +1.19 dB）；并对 BM3D（+6.53 dB）、32.6M DRUNet（+6.44 dB）、CourseCNN（+2.46 dB）和 SpectralResUNet（+2.01 dB）四条管线均有改善，其中两种自训练网络同时更换了权重。"
        "在公开 UHDM 实拍库与课堂文字界面上，通过逐图等误差（≤0.0477 dB）匹配与三架构跨模型复现，厘清了退化强度混杂（+0.548 dB）、全局色差校准（22.41 → 19.34）与保字界面去彩纹（-90.3%～-93.5%）的完整边界。"
    )

    doc.add_heading("1. 研究背景、观测建模与核心贡献", level=1)
    doc.add_paragraph(
        "真实相机拍摄与有损 JPEG 传输中常见的周期性条纹（传感器频闪、屏幕子像素莫尔纹）同时包含空间变频相位、跨通道相移、空间变幅包络、随机噪声与 4:2:0 色度子采样。"
        "设干净自然图像为 X ∈ [0, 1]^(H×W×3)，加性高斯噪声为 N ~ N(0, σ²I)，多分量空间变频变幅干扰为 S(x, y)，观测模型为："
    )
    add_omml_equation(doc, "Y = Q_JPEG( clip_[0,1]( X + N + S(x, y) ) )", "1")
    add_omml_equation(doc, "S(x, y) = Σ_{k=1..K} E_k(x, y) · [ a_k cos(2π φ_k(x, y)) + b_k sin(2π φ_k(x, y)) ]", "2")

    doc.add_heading("2. 核心方法：变量投影、Rank-2 物理门控、锁相解调与多尺度频谱网络", level=1)
    doc.add_heading("2.1 解析梯度三阶变量投影与朗伯 Rank-1/Rank-2 物理门控", level=2)
    doc.add_paragraph(
        "在居中归一化坐标 (y, x) ∈ [-0.5, 0.5]² 上构造 9 维近似正交三阶相位基，并对线性幅值矩阵 C*(Θ) 施加岭正则加权最小二乘闭式求解（由包络定理直接导出解析梯度，check_grad < 1e-6）："
    )
    add_omml_equation(doc, "f(y, x) = [ y, x, y², x², xy, (y² - 0.13)y, (x² - 0.13)x, (y² - 0.075)x, (x² - 0.075)y ] ⊙ s", "3")
    add_omml_equation(doc, "C*(Θ) = ( Φ(Θ)^T W Φ(Θ) + λ I )^(-1) Φ(Θ)^T W R", "4")
    doc.add_paragraph(
        "依据朗伯周期表面共线性定理，自然消色差或彩色重复纹理（砖墙、印刷页、建筑立面）的 RGB 通道同相振荡，其 2×3 系数矩阵 C_k 呈 Rank-1（σ₂/σ₁ ≈ 0），而跨通道异相彩色条纹呈 Rank-2（σ₂/σ₁ ∈ [0.26, 0.82]）。"
        "在二阶与三阶全部分量上统一施加经开发集校准的色度能量与相位秩双门控（τ_rank = 0.06）："
    )
    add_omml_equation(doc, "MSE_chroma(k) ≥ max(0.00025, 0.10 · MSE_total(k))   ∧   r_2(C_k) = σ_2(C_k) / σ_1(C_k) ≥ 0.06", "5")

    doc.add_heading("2.2 棋盘格交叉验证相干锁相包络解调（V2 新增核心创新）", level=2)
    doc.add_paragraph(
        "常幅变量投影扣减后，变幅条纹（QV/CV）在高频细节残差 R 中的剩余调制为 δE_k(y, x) · u_k(y, x)。"
        "本文利用已辨识波形 u_k(y, x) 执行标量相干锁相基带解调：在偶像素集合 M_even 上通过归一化高斯低通滤波估计平滑包络增量 δE_k，在奇像素 M_odd 上检查残差能量下降后再应用全网格精修。载波估计和高通滤波使用全图，奇像素评分只用于筛选候选更新："
    )
    add_omml_equation(doc, "δE_k(y, x) = ( G_σ * (⟨R, u_k⟩ · M_even) ) / ( G_σ * (||u_k||² · M_even) + ε )", "6")

    doc.add_heading("2.3 多尺度 2D-FFT 残差网络（SpectralResUNet）与双分辨率全局网络（DualResSpectralNet）", level=2)
    doc.add_paragraph(
        "构建参数精确对等（57,227 vs 57,539）的 3 尺度 2D-FFT 瓶颈残差 U-Net（SpectralResUNet-Matched）用于排除弱基线质疑；"
        "并针对 UHDM 实拍中占比 33.5% 的整图全局色偏设计 DualResSpectralNet（197,578 参数，仅为 ESDNet 5.93M 的 1/30.0），结合整图 192×192 全局仿射色彩校准与原生局部细化分支，采用空间 Charbonnier + 2D-FFT 频谱幅值复合损失："
    )
    add_omml_equation(doc, "L = Charb(Y_hi, X_hi) + 0.08 · || |F(Y_hi)| - |F(X_hi)| ||_1 + 0.5 · Charb(Y_coarse, X_coarse)", "7")

    doc.add_heading("3. 递进因果消融、多域高分辨率泛化与四家族普适性实测", level=1)
    add_table(
        doc,
        ["历史受控主线阶段", "验证规模", "核心基线 → 本文方法 (dB)", "配对增益与 95% 区间 / 关键诊断"],
        [
            ["五组 JPEG 因子实验", "30 图 × 990 观测", "纯 CNN 22.95 → 联合 DSP+CNN 24.88", "+1.93 dB [+1.61, +2.27]；无条纹误检 0/480"],
            ["相位阶数 × 幅值追因", "30 图 × 240 观测", "升阶损失 -4.87 vs 变幅损失 -0.95", "相差 3.92 dB [+3.48, +4.38]；三阶匹配 7/280"],
            ["三阶盲估计冻结确认", "30 图 × 300 观测", "旧二阶 21.54 → 新三阶 25.38", "+3.84 dB [+3.20, +4.50]；匹配 22/280 → 273/280"],
        ],
    )
    add_figure(doc, ROOT / "results/factorial/paired_summary.png", "图 1  五组等预算 JPEG 因子实验逐场景配对增益（30 场景 × 990 观测）")
    add_figure(doc, EXT / "fig1_generalization_scale.png", "图 2  V1 多域两档长边上限的恢复结果（256 和 512 像素）")
    add_figure(doc, EXT / "fig2_texture_pareto.png", "图 3  纹理负对照的误触发次数：经典纹理 0/16，Urban100 建筑立面 2/12")

    add_table(
        doc,
        ["V2 30 场景全新独立确认（256px / 512px）", "无 DSP 基线", "旧三阶 DSP", "Rank-2(0.06)", "Rank-2+锁相(V2)", "相对无 DSP / 旧版增益 (95% CI)"],
        [
            ["256px 全条纹 · BM3D (非深度)", f"{v2_256['all_striped']['means']['bm3d_only']['psnr']:.2f}", "—", "—", f"{v2_256['all_striped']['means']['demod_bm3d']['psnr']:.2f}", "+6.53 dB [+6.08, +6.97]"],
            ["256px 全条纹 · DRUNet (32.6M)", f"{v2_256['all_striped']['means']['drunet_only']['psnr']:.2f}", "—", "—", f"{v2_256['all_striped']['means']['demod_drunet']['psnr']:.2f}", "+6.44 dB [+6.03, +6.84]"],
            ["256px 全条纹 · SpectralUNet (57.2k)", f"{v2_256['all_striped']['means']['B_unet']['psnr']:.2f}", "—", "—", f"{v2_256['all_striped']['means']['demod_unet']['psnr']:.2f}", "+2.01 dB [+1.60, +2.49]"],
            ["256px 全条纹 · CourseCNN (57.5k)", f"{v2_256['all_striped']['means']['B_course']['psnr']:.2f}", f"{v2_256['all_striped']['means']['old_course']['psnr']:.2f}", f"{v2_256['all_striped']['means']['r2_course']['psnr']:.2f}", f"{v2_256['all_striped']['means']['demod_course']['psnr']:.2f}", "+2.46 dB / 较旧版 +0.38 [+0.26, +0.52]"],
            ["256px 变幅 QV+CV · CourseCNN", f"{v2_256['variable_amp']['means']['B_course']['psnr']:.2f}", f"{v2_256['variable_amp']['means']['old_course']['psnr']:.2f}", f"{v2_256['variable_amp']['means']['r2_course']['psnr']:.2f}", f"{v2_256['variable_amp']['means']['demod_course']['psnr']:.2f}", "较旧版 +0.64 / 锁相净增 +0.59 dB"],
            ["512px 三阶变幅 CV · CourseCNN (12图)", f"{v2_512['cell_CV']['means']['B_course']['psnr']:.2f}", f"{v2_512['cell_CV']['means']['old_course']['psnr']:.2f}", f"{v2_512['cell_CV']['means']['r2_course']['psnr']:.2f}", f"{v2_512['cell_CV']['means']['demod_course']['psnr']:.2f}", "+5.46 dB / 较旧版 +0.92 / 锁相 +1.19"],
        ],
    )
    add_figure(doc, EXT / "fig5_v2_universality_demod.png", "图 4  四条恢复管线与锁相解调消融。256 档固定 B、D 权重重算，DSP 分别使 CourseCNN 提升 1.21、4.11 dB，使 SpectralUNet 提升 1.07、3.61 dB。")
    add_figure(doc, EXT / "fig3_multidomain_visuals.png", "图 5  512px 高分辨率未见多域三阶变幅条纹（CV）视觉恢复对照")

    doc.add_heading("4. 真实 UHDM 拍屏莫尔纹：强度解耦、三架构复现与课堂小字保真", level=1)
    add_figure(doc, ROOT / "results/moire_strength/paired_effects.png", "图 6  逐图误差匹配（≤0.0477 dB）后的 36 场景 UHDM 2×2×2 配对效应分解")
    add_table(
        doc,
        ["拍屏恢复方法", "参数量", "28 验证 PSNR", "36 新测试 PSNR", "全局色差 RMSE", "文件列表彩纹 / 笔画"],
        [
            ["未处理输入", "—", "—", f"{um['test']['means']['input']['psnr']:.3f}", "22.41", "15.65 / 100.0%"],
            ["原界面保字分支 (DSP)", "57,539", "—", "—", "—", "6.22 / 100.0% (SQL 99.9%)"],
            ["CourseCNN 强实拍+频谱", "57,539", "19.018", f"{um['test']['means']['course_real_fft']['psnr']:.3f}", "21.22", "4.48 / 27.7%"],
            ["SpectralUNet 强实拍+频谱", "150,915", "18.806", f"{um['test']['means']['unet_real_fft']['psnr']:.3f}", "21.16", "5.63 / 39.9%"],
            ["DualResNet 强实拍+频谱", "197,578", "19.988", f"{dual['test']['means']['dualres_real_fft']['psnr']:.3f}", "19.34", "1.02 (-93.5%) / 47.0%"],
            ["官方 ESDNet (30对参照)", "5,934,156", "—", "22.519", "—", "—"],
        ],
    )
    add_figure(doc, EXT / "fig4_uhdm_text_pareto.png", "图 7  课堂实拍 SQL 去彩纹与保小字帕累托前沿及 UHDM 跨架构复现")
    add_figure(doc, EXT / "fig6_dualres_uhdm_diagnosis.png", "图 8  三架构 UHDM 误差分解（全局色差 vs 空间误差）与文件列表宽带彩纹压制效果")

    doc.add_heading("5. 真实相机传感器实拍扩展：双轴卷帘快门频闪与夜间 CCD 垂直拖影", level=1)
    doc.add_paragraph(
        "针对实拍照片中超出“高频 2D 加性周期条纹（hypot(ky, kx) > 7）”假设的两类典型相机硬件退化，本文在不改动任何冻结协议脚本的前提下新增独立物理 DSP 模块 real_sensor_artifacts.py（集成于 restore_rank2.py --sensor-artifacts）："
        "（1）CMOS 卷帘快门 AC 频闪表现为线性光域的 1D 乘性行/列曝光增益调制，采用自动留白边框掩蔽、定频多谐波 Huber-IRLS 拟合与三条带硬件相位锁定门控（最小相量余弦 ≥ 0.90 且留一条带交叉验证 R² ≥ 0.30），支持水平/垂直双轴自动择优；"
        "（2）夜间隔行 CCD 饱和车灯引发的垂直拖影为局部非周期加性电荷泄漏，采用饱和列区间检测、上下暗区相关性门控（相关性 ≥ 0.40、暗区中位亮度 ≤ 0.30）与中灰线性化（γ=1.5）纵向 Tikhonov 平滑 Huber-IRLS 估计并平滑保护饱和灯芯。"
    )
    add_omml_equation(doc, "Y_c^γ(y, x) ≈ g_c(y) · X_c^γ(y, x),   log g_c(y) = Σ_{m=1..4} [ a_{c,m} cos(2π m f_0 y/H) + b_{c,m} sin(2π m f_0 y/H) ]", "8")
    add_omml_equation(doc, "Y_c^γ(y, x) ≈ X_c^γ(y, x) + S_c(y, x),   S_c(·, x) = argmin_{s≥0} || W^(1/2)(e_x - s) ||_2^2 + λ_2 || D_2 s ||_2^2 + λ_1 || D_1 s ||_2^2", "9")
    add_table(
        doc,
        ["真实传感器实拍案例", "退化机理", "原系统基线", "本文升级模块输出指标", "36 图负对照误触发"],
        [
            ["家乐福超市实拍 (832×1024)", "CMOS 卷帘 AC 频闪 (f0=5.73 cyc/H)", "bypass (ky≤7 截止+非乘性)", "主频 1D FFT 峰 155.8 → 24.8 (-84.1%)，横/竖双轴一致", "V2 0/30 · Urban 0/6"],
            ["夜间车灯实拍 (210×281)", "CCD 饱和车灯垂直拖影 + 低光噪点", "bypass (仅轻度去噪，拖影残留)", "左灯柱暗区 -94.8%/-97.9%，右灯柱 -90.7%/-97.7% + 去噪", "V2 0/30 · Urban 0/6"],
        ],
    )
    add_figure(doc, EXT / "fig7_real_sensor_artifacts.png", "图 9  真实相机传感器实拍验证：夜间车灯 CCD 垂直拖影抑制与超市双轴卷帘快门去频闪")

    supp_p = EXT / "supplements/summary.json"
    if supp_p.is_file():
        supp = json.loads(supp_p.read_text(encoding="utf-8"))
        s2a = supp["s2a_rolling_shutter"]
        s2b = supp["s2b_ccd_smear"]
        m256 = supp["s3_profiling"]["entries"][0]["modules"]
        m512 = supp["s3_profiling"]["entries"][1]["modules"]
        doc.add_heading("5.1 受控定量基准（N=30）、参数敏感性与计算开销剖析", level=2)
        doc.add_paragraph(
            "为弥补实拍无真值短板，在 30 张未见 V2 场景上开展受控定量基准与参数敏感性、耗时剖析："
            f"（1）Rank-2 门槛 τ_rank 在 [0.00, 0.12] 区间保持 0/8 经典误检与 25.31 dB 稳定平台（τ ≥ 0.16 召回下滑）；"
            f"（2）双轴卷帘去频闪（N=60）相对输入提升 +{s2a['contrasts']['ours_minus_input']['mean']:.2f} dB"
            f"（SSIM {s2a['means']['ours_lin']['ssim']:.4f} 优于已知 f0 加性基线 {s2a['means']['add_srgb']['ssim']:.4f}，{s2a['total_cases']} 例中接受 {s2a['accepted']} 例，其中方向正确 {s2a['axis_correct']} 例）；"
            f"（3）夜间 CCD 拖影（N=30）全图提升 +{s2b['contrasts']['ours_minus_input_full']['mean']:.2f} dB"
            f"（灯柱区 +{s2b['contrasts']['ours_minus_input_zone']['mean']:.2f} dB，按列区间 IoU≥0.5 匹配 {s2b['localization']['tp']}/{s2b['expected_zones']}，误检 {s2b['localization']['fp']}、漏检 {s2b['localization']['fn']}），γ=1.5 较 γ=1.0 使亮部保险杠过扣 RMSE 从 {s2b['means']['srgb_g10']['bumper_rmse_8bit']:.2f} 降至 {s2b['means']['ours_g15']['bumper_rmse_8bit']:.2f}（-49.5%）。"
        )
        doc.add_paragraph(f"每种分辨率、每个模块使用独立进程。预热 1 次后计时 {supp['s3_profiling']['runs']} 次。峰值为进程生命周期内的最高驻留内存，包含初始化与预热。")
        add_table(
            doc,
            ["模块名称", "参数量", "256×256 Mean/P95 (ms)", "512×512 Mean/P95 (ms)", "512px 进程峰值 (MiB)"],
            [
                ["CCD 垂直拖影 DSP", "0", f"{m256['ccd_smear_dsp']['mean_ms']:.1f} / {m256['ccd_smear_dsp']['p95_ms']:.1f}", f"{m512['ccd_smear_dsp']['mean_ms']:.1f} / {m512['ccd_smear_dsp']['p95_ms']:.1f}", f"{m512['ccd_smear_dsp']['peak_rss_mb']:.1f}"],
                ["双轴卷帘去频闪 DSP", "0", f"{m256['rolling_shutter_dsp']['mean_ms']:.1f} / {m256['rolling_shutter_dsp']['p95_ms']:.1f}", f"{m512['rolling_shutter_dsp']['mean_ms']:.1f} / {m512['rolling_shutter_dsp']['p95_ms']:.1f}", f"{m512['rolling_shutter_dsp']['peak_rss_mb']:.1f}"],
                ["CourseCNN", "57,539", f"{m256['course_cnn']['mean_ms']:.1f} / {m256['course_cnn']['p95_ms']:.1f}", f"{m512['course_cnn']['mean_ms']:.1f} / {m512['course_cnn']['p95_ms']:.1f}", f"{m512['course_cnn']['peak_rss_mb']:.1f}"],
                ["SpectralResUNet-Matched", "57,227", f"{m256['spectral_res_unet']['mean_ms']:.1f} / {m256['spectral_res_unet']['p95_ms']:.1f}", f"{m512['spectral_res_unet']['mean_ms']:.1f} / {m512['spectral_res_unet']['p95_ms']:.1f}", f"{m512['spectral_res_unet']['peak_rss_mb']:.1f}"],
                ["DualResSpectralNet", "197,578", f"{m256['dual_res_spectral_net']['mean_ms']:.1f} / {m256['dual_res_spectral_net']['p95_ms']:.1f}", f"{m512['dual_res_spectral_net']['mean_ms']:.1f} / {m512['dual_res_spectral_net']['p95_ms']:.1f}", f"{m512['dual_res_spectral_net']['peak_rss_mb']:.1f}"],
                ["Rank-2 + 锁相解调 DSP", "0", f"{m256['rank2_demod_dsp']['mean_ms']:.1f} / {m256['rank2_demod_dsp']['p95_ms']:.1f}", f"{m512['rank2_demod_dsp']['mean_ms']:.1f} / {m512['rank2_demod_dsp']['p95_ms']:.1f}", f"{m512['rank2_demod_dsp']['peak_rss_mb']:.1f}"],
            ],
        )
        add_figure(doc, EXT / "fig9_paper_supplements.png", "图 10  论文补充实验：(a) τ_rank 敏感性平台；(b) N=30 传感器定量基准；(c) 4 个 PyTorch 线程下的单图耗时")

    d23_p = EXT / "direction23/summary.json"
    if d23_p.is_file():
        d23 = json.loads(d23_p.read_text(encoding="utf-8"))
        r1 = d23["regime1_pnp_iq"]
        r2 = d23["regime2_tiled_curved"]
        r3 = d23["regime3_controls"]
        r4 = d23["regime4_v2_cv_regression"]
        doc.add_heading("5.2 科研进阶扩展（方向 2+3）：分块局部弯曲彩纹与闭环复 I/Q PnP-VarPro", level=2)
        doc.add_paragraph(
            "为突破全局三阶多项式在强弯曲非多项式彩纹上的表征上限及开环标量锁相的相位漂移局限，本文新增两项正交信号处理模块（curved_local_varpro.py 与 pnp_varpro.py，集成于 restore_rank2.py --pnp-iq --curved-tiles，经 audit_direction23.py SHA-256 锁定）："
            "（1）方向 3 构造载波的精确 90° 正交分量 v_k，在偶像素联立求解局部 2×2 基带正规方程 (I_k, Q_k)，并以递进窄带与轻量 CNN 在残差 (Y - X^(t-1)) - S^(t) 上交替重锁局域相位，所有更新由原始 Y 的奇像素门控，零额外 L-BFGS-B 开销（256px 均值仅增 253 ms）；"
            "（2）方向 2 采用 128×128（stride=64）重叠分块局部 Rank-2 VarPro（τ_rank=0.10）+ 复 I/Q 精修 + 2D Hann 单位分解融合（均值/P95 耗时 5.50 / 10.45 s，峰值内存 449.8 MiB），支持可选亮度完全锁定（preserve_luma=True）。"
        )
        add_omml_equation(doc, "[ I_k, Q_k ]^T = ( G_σ * (M_even · [u_k, v_k]^T [u_k, v_k]) + εI )^(-1) G_σ * (M_even · [u_k, v_k]^T R^(t))", "10")
        add_omml_equation(doc, "φ_k^(t+1) = φ_k^(t) + G_σ * atan2( -Q_k, max(0.25, 1 + I_k) ),   S_tiled = ( Σ_m W_Hann,m · S_m ) / ( Σ_m W_Hann,m )", "11")
        add_table(
            doc,
            ["非多项式与零回归基准（N=30 未见 V2 / N=44 负对照）", "全局 V2 (标量)", "中间消融", "方向 2+3 完整方法", "相对 V2 增益 (95% CI) / 胜率"],
            [
                ["工况 1（方向 3）· CourseCNN", f"{r1['means']['v2_course']['psnr']:.2f}", f"{r1['means']['iq1_course']['psnr']:.2f} (1步I/Q)", f"{r1['means']['pnp3_course']['psnr']:.2f} (SSIM {r1['means']['pnp3_course']['ssim']:.4f})", f"+{r1['contrasts']['pnp3_minus_v2_course']['mean']:.3f} dB [{r1['contrasts']['pnp3_minus_v2_course']['ci95'][0]:.3f}, {r1['contrasts']['pnp3_minus_v2_course']['ci95'][1]:.3f}] · {r1['wins_pnp_over_v2']['course']}/30"],
                ["工况 1（方向 3）· SpectralUNet", f"{r1['means']['v2_unet']['psnr']:.2f}", "—", f"{r1['means']['pnp3_unet']['psnr']:.2f} (SSIM {r1['means']['pnp3_unet']['ssim']:.4f})", f"+{r1['contrasts']['pnp3_minus_v2_unet']['mean']:.3f} dB [{r1['contrasts']['pnp3_minus_v2_unet']['ci95'][0]:.3f}, {r1['contrasts']['pnp3_minus_v2_unet']['ci95'][1]:.3f}] · {r1['wins_pnp_over_v2']['unet']}/30"],
                ["工况 2（方向 2+3）· CourseCNN", f"{r2['means']['v2_course']['psnr']:.2f} (检出0/30)", f"{r2['means']['tiled_const_course']['psnr']:.2f} (常幅块)", f"{r2['means']['tiled_iq_course']['psnr']:.2f} (检出{r2['tiled_detected']}/30)", f"+{r2['contrasts']['tiled_iq_minus_v2_course']['mean']:.3f} dB [{r2['contrasts']['tiled_iq_minus_v2_course']['ci95'][0]:.3f}, {r2['contrasts']['tiled_iq_minus_v2_course']['ci95'][1]:.3f}] · {r2['wins_tiled_over_v2']['course']}/30"],
                ["工况 2（方向 2+3）· SpectralUNet", f"{r2['means']['v2_unet']['psnr']:.2f}", "—", f"{r2['means']['tiled_iq_unet']['psnr']:.2f} (SSIM {r2['means']['tiled_iq_unet']['ssim']:.4f})", f"+{r2['contrasts']['tiled_iq_minus_v2_unet']['mean']:.3f} dB [{r2['contrasts']['tiled_iq_minus_v2_unet']['ci95'][0]:.3f}, {r2['contrasts']['tiled_iq_minus_v2_unet']['ci95'][1]:.3f}] · {r2['wins_tiled_over_v2']['unet']}/30"],
                ["工况 4（标准 V2 CV 零回归）", f"{r4['v2_course']['psnr']:.2f}", "—", f"{r4['unified_pnp_course']['psnr']:.2f} (SSIM {r4['unified_pnp_course']['ssim']:.4f})", f"+{r4['unified_minus_v2']['mean']:.3f} dB [{r4['unified_minus_v2']['ci95'][0]:.3f}, {r4['unified_minus_v2']['ci95'][1]:.3f}] · {r4['wins']}/30"],
                ["工况 3（44 负对照审计）", "—", "—", f"经典 {r3['classic_fp_unified']}/{r3['classic_n']} · Urban {r3['urban_fp_unified']}/{r3['urban_n']}", f"洁净 V2 {r3['clean_v2_fp_unified']}/{r3['clean_v2_n']}（29/30 旁路，仅 urban_023 1/9 块 -1.93 dB，均值 {r3['clean_v2_mean_delta_vs_v2']:+.3f} dB）"],
            ],
        )
        add_figure(doc, EXT / "fig10_direction23_curved_pnp.png", "图 11  方向 2+3 进阶对照：(a) 闭环复 I/Q PnP-VarPro 30/30 全胜；(b) 分块局部 Rank-2+I/Q 强弯曲彩纹 0→30/30 检出与视觉恢复")

    doc.add_heading("6. 局限性、分布外莫尔纹失效模式剖析与未来展望", level=1)
    doc.add_paragraph(
        "本文严格区分经验事实与外推边界，在 5 张未见分布外（OOD）实拍莫尔纹图（PPT 文字、北极熊强弯曲红绿彩纹、鲨鱼大尺度蓝水弧纹、Win10 设置界面、高密条纹衬衫）上直接运行现有已训练模型，形成如下失效模式剖析："
    )
    add_table(
        doc,
        ["实拍压力测试图", "干扰物理形态", "ScreenMoire DSP", "DualResNet (fft)", "真实结论与失效根因定位"],
        [
            ["Win10 设置界面 (769×1024)", "白底斜向彩带 + 小字", "色度能 4.77→3.06 (-35.8%) 锐利", "2.98 (边缘 52.6% 糊字)", "DSP 命中区有效保字；84 图网络过平滑"],
            ["PPT 文字屏摄 (949×741)", "极弱灰度细斜纹 + 红圈", "未触发 (False)", "12.95 (边缘 62.4% 偏糊)", "弱灰纹跳过色度门控；端到端小模型糊字"],
            ["北极熊屏摄 (790×830)", "高饱和强弯曲局部红绿彩纹", "7.34→7.15 (残留明显)", "6.81 (边缘 60.3% 糊毛)", "失效模式①：高曲率局部宽带纹超出多项式与 84 图容量"],
            ["鲨鱼屏摄 (755×466)", "蓝色水体大尺度弯曲暗带", "13.41→13.33 (几乎未变)", "12.40 (边缘 77.1%)", "失效模式②：大尺度单色弧纹偏离高频与 1D 直带假设"],
            ["条纹衬衫 (720×404)", "高密竖纹布料光学莫尔纹", "未触发 (正确保护)", "2.89 (边缘 26.8% 毁纹)", "失效模式③：布料高频物理混叠，拍屏网络抹平原生衣纹"],
        ],
    )
    add_figure(doc, EXT / "fig8_moire_boundary_taxonomy.png", "图 12  分布外实拍莫尔纹压力测试：能力命中区（左一）与三类典型失效边界（右三）")
    doc.add_paragraph(
        "基于上述实验证据，总结项目核心局限与后续研究展望："
        "（1）在极端含真实光学色散的建筑图（如 urban_081.png）与高密条纹布料上，物理色散/织物纹与莫尔纹在底层频域存在固有不可辨识边界，未来需引入语义分割或生成式纹理先验加以区分；"
        "（2）84 张 UHDM 样本与 <200k 参数 CPU 预算决定了轻量化模型难以泛化到高饱和强弯曲彩纹（北极熊）与大尺度弧纹（鲨鱼），后续需在 GPU 算力下结合全量 UHDM/TIP2018（数千至上万对数据）开展大容量教师网络训练与轻量化知识蒸馏；"
        "（3）针对强弯曲色度主导莫尔纹，可探索 Lab/YCbCr 亮度-色度解耦的结构引导滤波（锁定亮度 L 100% 锐利）并结合噪声阈值自适应路由 --dsp-only；"
        "（4）在 7 个华为 P9 展示样本中，部署种子 511 的拍屏模型比输入平均低 2.57 dB。按整图色彩均值变化设 8 灰阶上限后，2 图旁路，余下 5 图仍退步，整体比输入低 1.66 dB。"
    )

    doc.add_heading("参考文献", level=1)
    for r in [
        "[1] K. Zhang, Y. Li, W. Zuo, L. Zhang, L. Van Gool, and R. Timofte, 'Plug-and-Play Image Restoration with Deep Denoiser Prior,' IEEE TPAMI, 2022.",
        "[2] X. Yu, P. Dai, W. Li, L. Ma, J. Shen, J. Li, and X. Qi, 'Towards Efficient and Scale-Robust Ultra-High-Definition Image Demoiréing (ESDNet / UHDM),' ECCV, 2022.",
        "[3] G. H. Golub and V. Pereyra, 'Separable Nonlinear Least Squares: The Variable Projection Method and Its Applications,' Inverse Problems, 2003.",
        "[4] L. Chi, B. Jiang, and Y. Mu, 'Fast Fourier Convolution,' NeurIPS, 2020.",
        "[5] J.-B. Huang, A. Singh, and N. Ahuja, 'Single Image Super-Resolution from Transformed Self-Exemplars (Urban100 / SelfExSR),' CVPR, 2015.",
        "[6] K. Dabov, A. Foi, V. Katkovnik, and K. Egiazarian, 'Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering (BM3D),' IEEE TIP, 2007.",
        "[7] X. Bouthillier et al., 'Accounting for Variance in Machine Learning Benchmarks,' MLSys, 2021.",
    ]:
        p = doc.add_paragraph(r)
        p.paragraph_format.space_after = Pt(2)
        for run in p.runs:
            run.font.size = Pt(9)

    out_docx = ROOT / "results/my_archive_docs/legacy.docx"
    out_docx.parent.mkdir(exist_ok=True, parents=True)
    doc.save(out_docx)
    return out_docx


def main():
    setup_matplotlib()
    data = load_v2_data()
    build_fig1_scale_domain(data)
    build_fig2_texture_controls(data)
    build_fig3_512_visuals(data)
    build_fig4_uhdm_and_captures(data)
    f5 = build_fig5_v2_universality(data)
    f6 = build_fig6_dualres_diagnosis(data)
    out_docx = update_html_and_paper_and_word(data)
    print("Built V2:", f5.name, f6.name, "PAPER_FINAL_REPORT.md", "index.html", out_docx.name, flush=True)


if __name__ == "__main__":
    main()
