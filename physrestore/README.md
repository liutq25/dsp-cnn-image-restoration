# PhysRestore 使用与实验记录

## 单图处理

从[仓库根目录](../README.md)进入 PowerShell。先按首页建立环境。以下命令不需要原始训练数据。输入为普通三通道照片，输出为 8 位 RGB PNG。脚本会核验权重，创建父目录并打印所用模式。指定已经存在的输出文件会覆盖该输出，请为每次实验选独立文件名。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
& $python -m physrestore physrestore/results/example.png results/my_demo/output.png --mode flicker --fit-periodic --device cpu
& $python -m physrestore.verify -v
```

该仿真样例来自 BSDS 测试图 223004。运行时应检测到一个通过检查的周期分量。归档输出来自 GPU，CPU 浮点和 PNG 量化可能有微小差异。

| 参数 | 适用情况 |
|---|---|
| `--backend phys-restormer` | 默认后端。另有 `restormer`、`nafnet` 和 `phys-nafnet`，四组[权重](weights)都支持 CPU 和 CUDA。 |
| `--backend screen-guarded` | 先检查亮度和色差的起伏。证据不足时保留输入，终端返回 `"abstained": true`。局部彩纹容易漏掉。 |
| `--backend screen-native` 或 `screen-rgb` | 直接使用原尺寸拍屏模型。前者加入先验，后者只看 RGB。都可能削弱文字和织纹。 |
| `--mode screen` | 默认。拍屏、文字或布料图优先用这个模式。先限制全局颜色变化，再减小微弱修正。 |
| `--mode flicker` | 频闪暗带和整体曝光偏低。允许改变全局亮度和颜色，可能过度提亮。 |
| `--mode auto` | 探索性场景分类。输出选择分数，不代表校准后的概率。会把部分正常图片误判为频闪。 |
| `--fit-periodic` | 先拟合弯曲周期彩条，再走选定的分支。两边都须在 64 至 1024 像素之间，大图请先取局部。`--mode periodic` 等价于拍屏模式加此开关。 |

原有四种后端对长边超过 256 的照片使用 256 像素重叠分块，步长 192。局部余弦窗融合后，与 128 像素整图的修正各占一半。拍屏分支再减去整体的通道均值。亮度截断、分块和量化都可能影响颜色保真。

三个 `screen-` 后端仅支持 `--mode screen`，不支持 `--fit-periodic`，使用原尺寸分块且不混入缩图修正。[拍屏专项说明](screen/README.md)包含三个种子、原尺寸训练、保护模式及单独的 Windows 复现命令。离线检查使用 `python -m physrestore.screen.verify -v`。

## 先看可核对的证据

- [训练和测试划分](results/split.json)给出哈希、原始清单摘要、隔离计数及母图或序列标识。[文件索引](results/sources.csv)提供来源和文件名提示，路径后缀对应项目整理后的文件。
- [逐图分数](results/scores.csv)含 261 个输入的 2,871 条记录，即原图与 10 种方法。[分组结果](results/benchmark.json)列出参数量、指标和权重哈希。四个训练日志与对应权重同名。
- [消融与决策](results/diagnostics.json)列出逐图分支选择、复合仿真前端开关、弱改动保护和自动模式成绩。[原尺寸复测](results/native.json)使用 159 对拍屏中央裁剪。用 `python -m physrestore.figures` 可从归档数字重绘[区间图](results/gain.png)。
- [团队样例清单](team.json)固定来源哈希、模式和裁剪位置。[实拍记录](results/team.json)中的 `change_mae255` 是相对输入的平均像素改动量，不能当成恢复质量。完整对比图收在[论文](../课程论文_数字信号处理与CNN图像条纹与莫尔纹去除.docx)和[答辩](../答辩汇报_数字信号处理与CNN图像去条纹与去莫尔纹.pptx)中。

## 训练与评估协议

1. 782 对候选中，按 4K 母图排除 6 对 RIFLE，按留出的内容类型排除 114 对 Bricker，按视频编号排除 1 对 VDMoiré。另检查输入及目标与验证、测试文件之间的 SHA-256 重合。留下 RIFLE 158、Bricker 155、UHDM 171、VDMoiré 147、Enrico 合成配对 30，合计 661 对，另有 156 张干净训练图。部分来源使用公开测试目录内的内部重划分，不能作为官方榜单分数。文件哈希也无法排除所有视觉近似场景。
2. 每组都用相同的数据顺序、翻转、随机种子 12122026、AdamW、800 步和批量 6。每批包含 1 个频闪配对、2 个拍屏或图案配对、1 张干净图、2 张带合成干扰的图。后两者包括弯曲彩纹、局部彩斑、泊松与高斯噪声及 JPEG，其中一个还模拟非均匀频闪。所有网络只训练了一个种子。
3. 两种紧凑架构分别借鉴 [NAFNet](https://github.com/megvii-research/NAFNet) 和 [Restormer](https://github.com/swz30/Restormer)，从头训练。每组 RGB 对照的额外输入置零，与先验组共享初始化方式、参数量和双输出头。七通道含 RGB、本地亮度的行列起伏、色差能量、噪声与截断合并图。Phys-NAFNet 还将红绿差的两个频带并入能量图。跨架构比较时请注意这项区别。
4. 主表把输入和参考用 OpenCV INTER_AREA 缩放到 128 × 128。RIFLE、Bricker 与复合仿真指定频闪模式，其余指定拍屏模式，不启用显式拟合。辅助实验独立比较开关。48 张干净对照含 28 张自然图、16 张规则纹理或文字图、4 张模拟百叶窗。复合仿真复用了 28 张自然图。视频帧、设备和场景存在相关性。区间仅按 28 张仿真底图重采样 10,000 次，不包含跨训练种子的变异。
5. PSNR 按归一化 RGB 均方误差计算，最高计 100 dB。SSIM 按 RGB 通道计算。`grad` 为亮度 Sobel 两方向绝对误差之和的均值。`wave` 为残差在已知仿真彩纹方向的绝对投影系数，仅在仿真组定义。没有配对参考的团队照片不进入主表。
6. 小波 + FFT 与 VSNR 使用仓库的[传统方法复现](../paper_v3/src/classical_baselines.py)及默认参数。[ARPENOS](https://members.loria.fr/FSur/software/ARPENOS/) 校验作者原文件后关闭绘图和显示，逐 RGB 通道运行，窗口 64，关闭约束 TV。运行时 MATLAB 曾给出稳健拟合达到迭代上限的警告，所有输出均为有限数，保留全部案例。[ESDNet](https://github.com/CVMI-Lab/UHDM) 使用作者的 UHDM 权重。其他外部方法的来源和预算与四个紧凑网络不同。

## 按原图重跑

首页的离线验证覆盖归档和单图，不会下载第三方原片。重新训练、完整打分和实拍重绘需要本地素材。请在独立的仓库副本实验，训练会写入 `physrestore/weights` 及训练日志，全部方法重测会更新 `physrestore/results`。重训后旧的测试摘要和实拍记录不再匹配，需用同批新权重重算。

**依赖。** 完整评测安装仓库根目录的 `requirements.txt`，使用 Git LFS 获取 DRUNet。全方法表另需要 MATLAB、Statistics and Machine Learning Toolbox 和作者的 `ARPENOS.m`、`sym_conv2.m`。本次训练环境为 Windows、Python 3.11.15、RTX 3050 4 GB、PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121、OpenCV 5.0.0.93、NumPy 2.4.6、SciPy 1.17.1、scikit-image 0.26.0。另用 Python 3.13、PyTorch 2.12 CPU 测试了单图和离线校验。跨环境重训不承诺逐位相同。

**原图。** [RIFLE](https://huggingface.co/datasets/Laborrrrrrrr/RIFLE)、[Bricker](https://huggingface.co/datasets/ZZH-qwq/Bricker)、[UHDM](https://huggingface.co/datasets/leegwang/uhdm)、[VDMoiré](https://daipengwa.github.io/VDmoire_ProjectPage/)、[DCID](https://huggingface.co/datasets/Mrduckk/DCID) 分别遵循其上游条款。另用 [Enrico 图案清单](../data/paired_moire/enrico_patterns)、Kodak、BSDS、Urban100 与 scikit-image 样例。[早期频闪图库](../paper_v3/results/stripe_gallery/README.md)可生成部分配对。部分图像是预先整理的裁剪或转码，直接下载上游整包不保证得到相同哈希。仓库不分发所有数据，也不包含个人照片原文件。

在项目根目录继续用同一 PowerShell 会话操作。`Read-Host` 要求输入真实路径，不需要修改脚本。图片目录支持递归搜索和多个位置，缺失时列出 `results/my_physrestore/missing.json`。

```powershell
& $python -m pip install -r requirements.txt
$images = Read-Host '已整理的原图与参考图目录'
& $python -m physrestore.prepare --test-only --from-images "$images"
```

仅复测需要 229 条留出记录。另 28 张由程序生成复合干扰，再生成 4 张百叶窗。训练须去掉 `--test-only` 并凑齐全部 1,046 条记录。单独的测试缓存优先用于评测，若划分不一致会拒绝运行。

```powershell
& $python -m physrestore.prepare --from-images "$images"
& $python -m physrestore.train
& $python -m physrestore.router
```

使用随库权重时跳过上述训练块。完整比较按以下顺序执行。

```powershell
git lfs pull --include="results/checkpoints/drunet_color.pth"
$author = Read-Host '存放两个 ARPENOS 原文件的目录'
& $python -m physrestore.benchmark_data --author "$author"
& $python -m physrestore.evaluate
& $python -m physrestore.diagnose probe --device cpu
& $python -m physrestore.diagnose analyze
& $python -m physrestore.native "$images"
& $python -m physrestore.figures --extremes
```

没有 MATLAB 或外部权重时，可在备齐测试图后仅运行 `& $python -m physrestore.evaluate --methods wavelet vsnr nafnet phys-nafnet restormer phys-restormer`。这会将局部结果写到 `results/my_physrestore`，避免覆盖全表。只复核原尺寸拍屏时，`native` 可直接指定拍屏原图目录。

有十张匹配输入时，可将它们放在同一层目录，执行 `& $python -m physrestore.gallery (Read-Host '样例目录') --render`。生成的 `results/my_physrestore/gallery/index.html` 包含 20 幅四联图和 60 个全尺寸输入或输出链接。第 10 组沿用处理过的超市图。大图分块推理比单图示例耗时更长。
