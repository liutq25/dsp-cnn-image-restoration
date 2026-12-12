"""Build a 17-slide 16:9 widescreen academic defense PPTX from verified figures and summary JSONs."""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
EXT = ROOT / "results/paper_extension"

NAVY = RGBColor(0x0F, 0x2A, 0x3D)
TEAL = RGBColor(0x1B, 0x6B, 0x56)
ACCENT = RGBColor(0x2A, 0x52, 0x8A)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_TEAL = RGBColor(0xE6, 0xF4, 0xEF)

FONT = "Microsoft YaHei"


def set_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, tag: str, page_num: int):
    set_bg(slide, LIGHT_BG)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.88))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(9.8), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.color.rgb = WHITE

    tb_tag = slide.shapes.add_textbox(Inches(10.3), Inches(0.24), Inches(2.5), Inches(0.4))
    p_t = tb_tag.text_frame.paragraphs[0]
    p_t.alignment = PP_ALIGN.RIGHT
    rt = p_t.add_run()
    rt.text = tag
    rt.font.name = FONT
    rt.font.size = Pt(12)
    rt.font.color.rgb = RGBColor(0xA7, 0xF3, 0xD0)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.3))
    pf = ft.text_frame.paragraphs[0]
    pf.alignment = PP_ALIGN.RIGHT
    rf = pf.add_run()
    rf.text = f"数字信号处理 + CNN 课程大作业答辩  |  {page_num} / 17"
    rf.font.name = FONT
    rf.font.size = Pt(10)
    rf.font.color.rgb = MUTED


def add_bullets(slide, left, top, width, height, items, font_size=14.5):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (head, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        p.line_spacing = 1.25
        r1 = p.add_run()
        r1.text = f"▪ {head}：" if head else "▪ "
        r1.font.name = FONT
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = TEAL if head else DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = DARK


def add_kpi_card(slide, left, top, width, height, value: str, label: str, accent=TEAL):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = accent
    box.line.width = Pt(1.5)
    tf = box.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.space_before = Pt(6)
    r1 = p1.add_run()
    r1.text = value
    r1.font.name = FONT
    r1.font.size = Pt(24)
    r1.font.bold = True
    r1.font.color.rgb = accent
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = FONT
    r2.font.size = Pt(11.5)
    r2.font.color.rgb = MUTED


def add_picture_fit(slide, img_path: Path, left, top, max_w, max_h):
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_simple_table(slide, left, top, width, height, headers, rows):
    tbl_shape = slide.shapes.add_table(1 + len(rows), len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.color.rgb = WHITE
    for i, row in enumerate(rows, 1):
        bg = SOFT_TEAL if i == len(rows) else (WHITE if i % 2 == 1 else RGBColor(0xF1, 0xF5, 0xF9))
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(11)
            r.font.bold = (i == len(rows) and j in (0, len(row) - 1))
            r.font.color.rgb = DARK


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.35), Inches(13.333), Inches(0.08))
    band.fill.solid()
    band.fill.fore_color.rgb = TEAL
    band.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.35), Inches(11.5), Inches(2.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "基于自适应高阶频谱估计与轻量卷积网络的\n图像变频条纹与拍屏莫尔纹去除"
    r.font.name = FONT
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(22)
    r2 = p2.add_run()
    r2.text = "数字信号处理课程大作业结题答辩  ·  全链路消融、多域泛化与真实拍屏实证"
    r2.font.name = FONT
    r2.font.size = Pt(17)
    r2.font.color.rgb = RGBColor(0xA7, 0xF3, 0xD0)

    tb_m = s1.shapes.add_textbox(Inches(0.9), Inches(5.65), Inches(11.5), Inches(1.2))
    pm = tb_m.text_frame.paragraphs[0]
    rm = pm.add_run()
    rm.text = "汇报人 / 小组：________________    学号：______________    指导教师：______________    2026 年 11 月"
    rm.font.name = FONT
    rm.font.size = Pt(14)
    rm.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Slide 2: Problem & Highlights
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "研究动机、观测模型与核心实测成果", "01 / 背景与总览", 2)
    add_kpi_card(s2, 0.55, 1.15, 2.85, 1.35, "+5.46 dB", "512px 未见多域 CV\n相对纯 CourseCNN 增益", TEAL)
    add_kpi_card(s2, 3.65, 1.15, 2.85, 1.35, "+6.53 dB", "跨四家族去噪器普适性\nBM3D / DRUNet 增益", ACCENT)
    add_kpi_card(s2, 6.75, 1.15, 2.85, 1.35, "0 / 16", "经典自然纹理负对照\n误删数（旧版 4/16）", TEAL)
    add_kpi_card(s2, 9.85, 1.15, 2.93, 1.35, "-90.3% / 99.9%", "SQL 课堂拍屏彩纹降幅\n与小字笔画梯度保留", ACCENT)
    add_bullets(s2, 0.65, 2.85, 12.0, 4.0, [
        ("物理观测模型", "Y = Q_JPEG(clip(X + N + Σ E_k(x,y)·[a_k cos(2πφ_k) + b_k sin(2πφ_k)]))，同时包含空间变频相位、跨通道相移、变幅包络与 4:2:0 色度压缩。"),
        ("两类现有方法局限", "传统固定频点陷波无法跟踪弯曲变频条纹（仅 +0.04 dB）；纯 CNN（含 2D-FFT UNet）受限于固定像素感受野，512px 分辨率下性能暴跌 ~2 dB。"),
        ("本文双主线架构", "① 受控含噪 JPEG 变频彩色条纹：解析梯度三阶变量投影 + Rank-2 双物理门控 + 棋盘锁相包络解调 + 轻量 CNN；② 真实拍屏莫尔纹：强度匹配解耦 + 保字局部 DSP + 多尺度/双分辨率网络诊断。"),
        ("工程与科学严谨性", "全部实验采用 SHA-256 协议锁 + 64-bit 感知哈希防泄漏 + 场景聚类 95% Bootstrap CI + 13/13 自动化审计与 76/76 单元测试。"),
    ], font_size=14)

    # Slide 3: Innovation 1 - Variable Projection
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "核心创新一：三阶多项式相位解析梯度变量投影", "02 / 方法原理", 3)
    add_bullets(s3, 0.6, 1.15, 12.1, 5.7, [
        ("归一化居中坐标（尺度不变性根源）", "以 (y, x) ∈ [-0.5, 0.5]² 构造 9 维近似正交三阶基 [y, x, y², x², xy, (y²-0.13)y, (x²-0.13)x, (y²-0.075)x, (x²-0.075)y]，无论图像是 256px 还是 512px 均保持一致数值条件数。"),
        ("闭式线性投影 + 包络定理梯度", "固定相位参数 Θ 时，RGB 线性系数 C*(Θ) = (ΦᵀWΦ + λI)⁻¹ΦᵀWR 闭式求解；因 ∂J/∂C = 0，目标函数对 Θ 的解析梯度无需对矩阵求逆求导，经 check_grad 验证精度 < 1e-6。"),
        ("有界子采样与自动阶数决策", "在 5,000 点确定性随机子采样上以 L-BFGS-B 快速优化（256px 约 1.6s，512px 仅 2.4s，4 倍像素仅增 1.48 倍耗时）；通过 4 象限空间一致性与独立验证像素 MSE 增益在“旁路 / 二阶 / 三阶”间自动择优。"),
        ("实测跃升（30 场景 120 三阶观测）", "同 CNN 权重下，平均 PSNR 从原二阶前端 21.54 提升至 25.38 dB（+3.84 dB，95% CI [+3.20, +4.50]），中心频率匹配率从 22/280 跃升至 273/280（97.5%）。"),
    ], font_size=15)

    # Slide 4: Innovation 2 - Rank-1/Rank-2 Physics Gate
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "核心创新二：朗伯表面 Rank-1 定理与双物理门控", "02 / 方法原理", 4)
    add_bullets(s4, 0.6, 1.15, 6.2, 5.6, [
        ("失败案例追因", "旧版二阶回退分支误删砖墙与印刷页（4/16）；新增 Urban100 开发集又发现暖色建筑立面 urban_013.png 色度比达 0.161，穿透单纯色度门控。"),
        ("朗伯周期表面 Rank-1 定理", "自然周期表面满足 I(x,y) ≈ albedo · s(x,y)，RGB 三通道严格同相，2×3 系数矩阵 C_k 秩为 1（σ₂/σ₁ ≈ 0，实测 urban_013 为 0.0225）。"),
        ("彩色干扰 Rank-2 特性", "子像素拍频与跨通道异相彩色条纹在 RGB 张成二维子空间，σ₂/σ₁ ∈ [0.26, 0.82]，高出 10–35 倍。"),
        ("统一双物理门控（τ_rank = 0.06）", "对二阶与三阶全部分量统一检验：色度占比 ≥ 0.10 且 σ₂/σ₁ ≥ 0.06，实现经典纹理 0/16 误检且 256px 召回保持 276/280。"),
    ], font_size=14)
    add_picture_fit(s4, EXT / "fig2_texture_pareto.png", 6.95, 1.15, 5.95, 5.65)

    # Slide 5: Innovation 3 - Lock-in Envelope Demodulation
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "核心创新三：棋盘格交叉验证相干锁相包络解调", "02 / 方法原理", 5)
    add_bullets(s5, 0.6, 1.15, 12.1, 5.6, [
        ("问题诊断（stripe_ablation 追因）", "在解决三阶相位失配后，空间变幅包络 E_k(x,y) 仍带来约 -0.95 至 -1.20 dB 的残余误差（512px QF 25.98 vs CV 24.78 dB）。"),
        ("单通道标量相干解调（6 倍降维）", "复用已估计的彩色载波波形 u_k(y,x)，对高频残差 R 执行内积解调 z_k = ⟨R, u_k⟩ 与归一化高斯基带低通 δE_k = (G_σ * z_k) / (G_σ * ||u_k||² + ε)，物理包络钳位在 [0, 2.5]。"),
        ("棋盘格互斥交叉验证防过拟合", "严格在偶像素 (y+x)%2==0 拟合平滑包络 δE_k，仅当互斥奇像素 (y+x)%2==1 的残差 MSE 显著下降（≥ max(1.5e-4, 0.8%)）时才启用全网格精修——噪声与常幅图像零过拟合（none 组触发 0/30，差值 0.00 dB）。"),
        ("30 张全新 V2 独立确认收益", "256px 变幅组（QV+CV）触发 60/60，较无解调净增 +0.59 dB（CI [+0.45, +0.74]）；512px CV 触发 12/12，净增 +1.19 dB（CI [+0.83, +1.54]），反超旧三阶 +0.92 dB！"),
    ], font_size=15)

    # Slide 6: Historical Causal Ablation Chain
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "受控递进消融链：五组因子 → 失效追因 → 三阶确认", "03 / 因果消融", 6)
    add_simple_table(
        s6, 0.55, 1.08, 12.2, 1.85,
        ["阶段", "独立验证规模", "核心对比 (PSNR dB)", "95% 场景配对区间与结论"],
        [
            ["五组 JPEG 因子", "30 图 × 990 观测", "纯 CNN 22.95 → 整数陷波 22.99 → 联合 DSP+CNN 24.88", "D − B = +1.93 dB [+1.61, +2.27]；无条纹误检 0/480"],
            ["相位×幅值追因", "30 图 × 240 观测", "升阶至三阶损失 -4.87 vs 改为变幅损失 -0.95", "相差 3.92 dB [+3.48, +4.38]，锁定主因在相位阶数"],
            ["三阶盲估计确认", "30 图 × 300 观测", "纯 CNN 22.90 → 旧二阶 21.54 → 新三阶 25.38", "同权重 +3.84 dB [+3.20, +4.50]，匹配 22 → 273/280"],
        ],
    )
    add_picture_fit(s6, ROOT / "results/factorial/paired_summary.png", 0.9, 3.1, 11.5, 3.95)

    # Slide 7: Multi-domain & 512px Scale-Invariance (V1)
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "多域泛化与强基线排疑：57.2k 2D-FFT UNet 与 512px 尺度不变性", "04 / 泛化验证", 7)
    add_picture_fit(s7, EXT / "fig1_generalization_scale.png", 0.5, 1.05, 12.3, 4.45)
    add_bullets(s7, 0.6, 5.6, 12.1, 1.45, [
        ("强基线对照", "自研 3 尺度 2D-FFT 瓶颈残差 U-Net（57,227 参数，略少于 CourseCNN 57,539，512px 推理快 27%），证实 DSP 增益非源于弱基线。"),
        ("尺度不变优势倍增", "分辨率由 256px 升至 512px 时，纯 CNN 暴跌约 2 dB（22.8→21.0），而归一化坐标 DSP+CNN 稳定在 25.38 dB（+4.42 / +3.85 dB）。"),
    ], font_size=13)

    # Slide 8: V2 Backbone-Agnostic Universality & Lock-in Demodulation
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "V2 终极确认：四大家族去噪器普适性与锁相解调净收益", "04 / 泛化验证", 8)
    add_picture_fit(s8, EXT / "fig5_v2_universality_demod.png", 0.45, 1.05, 12.4, 4.55)
    add_bullets(s8, 0.6, 5.7, 12.1, 1.35, [
        ("四类异构去噪器全面增益（30 张全新 V2 图）", "BM3D +6.53 dB、32.6M DRUNet +6.44 dB、57.5k CourseCNN +2.46 dB、57.2k SpectralResUNet +2.01 dB，95% CI 全部严格大于 0。"),
        ("零回归高收益", "经典纹理 0/16 误检，256px 匹配 276/280，512px 最难 CV 条件达 25.94 dB（较旧版 +0.92 dB，锁相解调单独贡献 +1.19 dB）。"),
    ], font_size=13)

    # Slide 9: 512px Visual Recovery Panel
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "512px 高分辨率未见多域三阶变幅条纹（CV）视觉恢复效果", "04 / 视觉展示", 9)
    add_picture_fit(s9, EXT / "fig3_multidomain_visuals.png", 0.45, 1.02, 12.4, 5.95)

    # Slide 10: Real UHDM Moire - Strength Matching Decoupling
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "真实拍屏莫尔纹（一）：全图误差匹配解耦强度混杂", "05 / 真实拍屏", 10)
    add_picture_fit(s10, ROOT / "results/moire_strength/paired_effects.png", 0.5, 1.05, 12.3, 4.35)
    add_bullets(s10, 0.6, 5.5, 12.1, 1.55, [
        ("严谨解耦混杂因素", "首轮实拍与合成训练输入相差 11.64 dB（17.12 vs 28.76 dB）；本轮逐图对齐 84 训练对 RGB 误差至 ≤0.0477 dB，在 36 个全新 UHDM 场景完成 2×2×2 消融。"),
        ("科学发现", "原未匹配实拍优势 +0.894 dB [+0.343, +1.493] 在强度匹配后收敛为 +0.346 dB [-0.349, +1.003]（跨零），分离出 +0.548 dB 来自退化强度差异。"),
    ], font_size=13)

    # Slide 11: Real UHDM & Classroom SQL Text Pareto
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "真实拍屏莫尔纹（二）：课堂界面去彩纹与保小字帕累托前沿", "05 / 真实拍屏", 11)
    add_picture_fit(s11, EXT / "fig4_uhdm_text_pareto.png", 0.45, 1.05, 12.4, 4.5)
    add_bullets(s11, 0.6, 5.65, 12.1, 1.4, [
        ("功能清晰分化", "局部频谱在整图复杂 UHDM 场景 PSNR 跨零（CourseCNN +0.041 / SpectralUNet +0.005 / DualRes +0.011 dB），但在课堂 SQL 界面使彩纹起伏骤降 89.7%–90.3%。"),
        ("保字部署建议", "UHDM 实拍训练对固有光学模糊会损伤锐利小字；高保字文字界面应优先选用零训练局部频谱保字分支（SQL 彩纹 1.10，笔画保留 99.9%，干净界面改动仅 0.7%）。"),
    ], font_size=13)

    # Slide 12: DualResSpectralNet Global Color-Cast Diagnosis
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "真实拍屏莫尔纹（三）：双分辨率全局网络误差分解与泛化诊断", "05 / 真实拍屏", 12)
    add_picture_fit(s12, EXT / "fig6_dualres_uhdm_diagnosis.png", 0.45, 1.05, 12.4, 4.5)
    add_bullets(s12, 0.6, 5.65, 12.1, 1.4, [
        ("全局色偏根因证实", "DualResSpectralNet（197.6k，1/30.0 ESDNet）在 28 验证集达 19.99 dB（+0.97 dB），将 36 新测试集整图全局色差由 22.41 降至 19.34（CourseCNN 21.22）。"),
        ("宽带彩纹压制与样本边界", "课堂文件列表宽带彩纹由 15.65 骤降至 1.02（-93.5%）且笔画保留 47.0%（实拍模型最高）；84 对训练样本限制了跨相机全局色阵泛化，明确指向大规模数据扩展方向。"),
    ], font_size=13)

    # Slide 13: Real Camera Sensor Artifacts (Rolling-Shutter + CCD Smear)
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "真实相机实拍扩展：双轴卷帘快门频闪与夜间 CCD 垂直拖影", "06 / 实拍扩展", 13)
    add_picture_fit(s13, EXT / "fig7_real_sensor_artifacts.png", 0.45, 1.02, 12.4, 4.55)
    add_bullets(s13, 0.6, 5.65, 12.1, 1.45, [
        ("补齐两类非高频加性真实硬件伪影（real_sensor_artifacts.py）", "① 超市卷帘 AC 频闪（f0=5.73 cyc/H，线性光乘性增益）：双轴自动检测，横拍与 rot90 竖拍主频峰值均降 84.1% 且留白边框零畸变；② 夜间车灯 CCD 垂直拖影：双灯柱暗区过量亮度降 90.7%–97.9% + CourseCNN 低光去噪。"),
        ("严格防误触发门控（0/36 误触发）", "卷帘依赖三条带硬件相量余弦 ≥ 0.90 与留一条带 R² ≥ 0.30；CCD 依赖饱和列 + 上下暗区相关性 ≥ 0.40；30 张 V2 干净图 + 6 张 Urban 建筑负对照全部 0 误触发。"),
    ], font_size=13)

    # Slide 14: Direction 2+3 Research Upgrade (Curved Local VarPro + Closed-Loop PnP-IQ)
    s14_d23 = prs.slides.add_slide(blank)
    add_header(s14_d23, "科研进阶（方向 2+3）：分块弯曲彩纹 VarPro 与闭环复 I/Q PnP", "06 / 科研进阶", 14)
    add_picture_fit(s14_d23, EXT / "fig10_direction23_curved_pnp.png", 0.45, 1.02, 12.4, 4.55)
    add_bullets(s14_d23, 0.6, 5.62, 12.1, 1.48, [
        ("方向 3 · 2-DOF 复正交 I/Q 闭环交替 PnP-VarPro（pnp_varpro.py）", "构造精确 90° 正交载波 v_k，在去噪残差 (Y−X^(t-1))−S^(t) 上递进窄带重锁相位且严格奇像素门控（零额外 L-BFGS-B，均值仅增 253 ms）；N=30 中度弯曲 +0.324 dB / +0.190 dB（双骨干均 30/30 全胜），标准 V2 CV 零回归 +0.016 dB。"),
        ("方向 2 · 128×128 重叠分块局部 Rank-2 VarPro + 2D Hann 融合（curved_local_varpro.py）", "强弯曲非多项式彩纹检出率 0→30/30（+1.450 dB，29/30 胜）；44 负对照为经典 0/8、Urban 1/6、洁净 V2 1/30（29/30 完全旁路，仅玻璃幕墙 urban_023 1/9 块 -1.93 dB），并如实标定北极熊属 1D 反相秩-1 边界。"),
    ], font_size=12.5)

    # Slide 15: OOD Real Moire Stress-Test & Future Work (Bad-Case Taxonomy)
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "分布外实拍莫尔纹压力测试：失效模式归档与未来展望", "07 / 不足与展望", 15)
    add_picture_fit(s14, EXT / "fig8_moire_boundary_taxonomy.png", 0.45, 1.02, 12.4, 4.45)
    add_bullets(s14, 0.6, 5.55, 12.1, 1.55, [
        ("诚实揭示三类真实失效边界（5 张分布外莫尔纹原样实测）", "Win10 白底界面由 ScreenMoire DSP 有效去彩带 -35.8% 且小字锐利；但①高饱和强弯曲局部彩纹（北极熊，实测属 1D 反相秩-1 宽环）、②大尺度单色弧纹（鲨鱼）、③高密布料物理混叠（条纹衬衫）超出全局多项式与 84 图/<200k 网络泛化上限。"),
        ("未来展望（Future Work）", "① GPU 大规模跨设备 UHDM/TIP2018 教师网络训练与轻量化蒸馏；② Lab/YCbCr 亮度锁定（100% 锐度）+ 色度结构引导滤波；③ 语义分割先验区分原生高频织物纹与光学莫尔纹；④ 按估计噪声自适应切换 --dsp-only。"),
    ], font_size=13)

    # Slide 16: Rigor, Limitations & Live Demo
    s15 = prs.slides.add_slide(blank)
    add_header(s15, "严谨性审计、全栈能力边界与一键复现演示", "07 / 验收与演示", 16)
    add_bullets(s15, 0.6, 1.15, 12.1, 5.7, [
        ("零回归自动化工程闭环", "13/13 份 SHA-256 协议与交付审计脚本全部退出码 0；76/76 项单元测试全过（覆盖变量投影梯度、Rank-1/2 门控、复 I/Q 闭环 PnP、分块弯曲彩纹、双轴卷帘去频闪、CCD 拖影抑制与 EXIF/16-bit I/O）；全部图表与文档零断链。"),
        ("清晰界定六类可解域 vs 三类待攻克前沿", "可靠解决：2/3 阶变频条纹、强非多项式弯曲彩纹、残余相位漂移闭环精修、双轴卷帘频闪、夜间 CCD 拖影与浅底 UI 彩纹；明确列明边界：1D 反相宽环彩纹（北极熊）、大尺度单色弧纹、布料高频混叠与真实光学色散（urban_081.png）。"),
        ("推荐现场演示命令（支持任意 JPEG/PNG，自动处理 EXIF 与 16-bit）", "python restore_rank2.py --noisy <含条纹/弯曲/频闪图> --pnp-iq --curved-tiles --sensor-artifacts --backbone course --out results/demo_rank2"),
        ("完整交互式离线展页与终稿文档", "总入口 README.md · 完整论文 ACADEMIC_PAPER_FULL.md / paper_manuscript.tex · Word 论文（11 原生公式 / 12 图 / 7 表）· 全量展厅 EXPERIMENT_COMPENDIUM.html"),
    ], font_size=14.5)

    # Slide 17: Conclusion & Q&A
    s16 = prs.slides.add_slide(blank)
    set_bg(s16, NAVY)
    tb = s16.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.3), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = "总结与致谢"
    r1.font.name = FONT
    r1.font.size = Pt(36)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(24)
    r2 = p2.add_run()
    r2.text = "物理先验（高阶变频变量投影 + Rank-2 门控 + 锁相解调）赋予系统跨分辨率尺度不变性与四家族普适增益，\n数据驱动网络补齐宽带随机去噪与复杂莫尔纹恢复，二者经严格消融与诚实边界审计形成完整科学闭环。"
    r2.font.name = FONT
    r2.font.size = Pt(16)
    r2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    p3.space_before = Pt(40)
    r3 = p3.add_run()
    r3.text = "敬请各位老师批评指正 · Q & A"
    r3.font.name = FONT
    r3.font.size = Pt(22)
    r3.font.bold = True
    r3.font.color.rgb = RGBColor(0xA7, 0xF3, 0xD0)

    out_pptx = ROOT / "results/my_archive_docs/defense.pptx"
    out_pptx.parent.mkdir(exist_ok=True, parents=True)
    prs.save(out_pptx)
    print(f"Saved PPTX: {out_pptx.name} ({len(prs.slides)} slides, {out_pptx.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
