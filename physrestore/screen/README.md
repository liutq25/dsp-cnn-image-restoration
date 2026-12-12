# 拍屏彩纹与真实纹理，什么时候应该处理？

**缩小整张照片会把一部分训练信号也缩掉。** 保持紧凑 NAFNet 和训练步数相同，换用原尺寸裁片训练后，新增 32 张 UHDM 照片的中心区域全部提高了 PSNR。代价是网络也会抹掉它应该保留的织纹。

[逐图分数](results/scores.csv) · [配对统计](results/summary.json) · [独立的 40 对复核](results/audit_results.json) · [9 份权重和训练日志](weights) · [返回首页](../../README.md)

## 先看同一位置

![北极熊肩部的红绿彩环变淡，但没有消失。](results/02.png)

![衬衫的细线和纽扣边缘也会被削弱。](results/05.png)

左起依次为手机输入、缩小整图训练、原尺寸 RGB、原尺寸加先验。两幅图都用第一组随机种子 41，按整张照片推理后在固定位置裁剪。后三列共用相同的分块方式。这里未开额外的整图保护，便于观察模型会改动什么。照片没有干净参考，不能把变平滑当成恢复成功。

另有[投影文字](results/01.png)、[鲨鱼](results/03.png)、[系统设置](results/04.png)、[SQL 代码](results/06.png)、[文件管理器](results/07.png)和[笔记本屏幕](results/08.png)。[取景记录](results/team.json)包含改动量、色差通道的标准差和相邻亮度差。后两项也会随原图内容变化。

## 对照一　把采样方式和先验通道分开检验

从 [UHDM](https://huggingface.co/datasets/leegwang/uhdm) 和 [VDMoiré](https://daipengwa.github.io/VDmoire_ProjectPage/) 的官方训练目录取回 [229 对原图](results/training.json)。140 对为 4032 × 3024 照片，89 对为 1280 × 720 视频帧。视频来自 82 个编号，部分场景由两台设备拍摄。每对抽取 24 组同位置的 128 × 128 裁片，共 5,496 组。对照组将整张图缩至 128 × 128。

[实验约定](results/protocol.json)记录了样本选择、指标、模型和训练设置。各组都用 2,066,630 个参数，每步取两张照片、两张视频帧和一块相同的干净参考，共 800 步。每组独立训练三次，种子为 41、73、107。同一随机种子下初始权重、图像顺序、翻转和裁片编号一致。RGB 组把四个辅助通道置零，先验组输入行列曝光、色差频带和噪声与截断信息。全部关闭显式周期拟合。缩图与裁片的视野和内容多样性同时改变，不能只归因于分辨率。

从 500 个 UHDM 测试编号排除项目原有清单中出现过的 127 个编号，按带固定前缀的 SHA-256 排序选[新增 32 对](results/confirmation.json)。所有方法都只看中心 256 × 256 像素。以下为图像和随机种子的等权均值，未做模型集成。ESDNet 用作者权重，训练数据和预算不同。

| 方法 | PSNR ↑ | SSIM ↑ | 梯度误差 ↓ | ΔE00 ↓ |
|---|---:|---:|---:|---:|
| 输入 | 17.041 | 0.4143 | 0.0641 | 12.58 |
| 缩小整图训练，带先验 | 17.074 | 0.4164 | 0.0636 | 12.37 |
| 原尺寸裁片，带先验 | 18.590 | 0.6166 | 0.0310 | 10.77 |
| 原尺寸裁片，纯 RGB | 18.639 | 0.6263 | 0.0305 | 10.70 |
| ESDNet 官方权重 | 22.853 | 0.7606 | 0.0222 | 6.58 |

![左图比较原尺寸训练和缩图训练，右图比较原尺寸训练中使用先验与只用 RGB 的差值。](results/paired.png)

- **改变采样方式**后，三个种子分别提高 1.518、1.505、1.527 dB。逐图先取三个种子的均值，再比较同一张图，32 张均改善。平均 +1.517 dB，中位数 +0.907 dB，95% 自举区间为 +0.999 至 +2.136 dB。
- **固定原尺寸裁片，加入先验**后，9 张提高，23 张下降。平均 −0.048 dB，95% 区间为 −0.079 至 −0.019 dB。这个结果不支持先验通道稳定优于纯 RGB。首页的显式周期拟合另有独立实验。
- **旧测试集复测**沿用 159 个原尺寸中心区域。下表为 PSNR，单位 dB。新模型只使用官方训练对，结果与此前在混合任务上训练的网络分开报告。

| 数据 | 输入 | 缩图训练 | 原尺寸加先验 | 原尺寸 RGB | ESDNet |
|---|---:|---:|---:|---:|---:|
| UHDM 20 张 | 17.32 | 17.40 | 19.14 | 19.12 | 20.51 |
| VDMoiré 20 帧 | 19.97 | 20.01 | 20.36 | 20.35 | 20.56 |
| DCID 119 张 | 19.08 | 19.18 | 21.34 | 21.50 | 19.14 |

DCID 上 ESDNet 的 SSIM 为 0.782，高于原尺寸 RGB 的 0.751。同一方法在不同指标上的排名会改变。自举按 UHDM 图片、VDMoiré 的 10 个视频编号、DCID 的 9 个设备与采集设置分组，抽取一万次。分组只是对相关性的近似，区间不覆盖重新训练的不确定性。文件哈希排除了完全相同的图，无法排除不同编码的相似内容。

## 对照二　允许算法放弃处理

原尺寸先验组直接处理原有 48 张干净对照时，三个种子都只有 0 张超过 48 dB，平均 27.22 dB。我们据此增加了一次整图判断。原有 48 张图均为 128 × 128，不能直接代表原尺寸照片。

1. 对原像素块分开测量亮度与红绿、蓝绿色差在三个尺度上的波动和相关性。用 190 对训练样本拟合逻辑回归，另 39 对只用于校准判断规则。同一视频编号不会分到两边。校准图曾用于训练恢复网络。
2. 对最多 25 个位置的特征取均值。得分超过 507 个校准参考图块的第 99 百分位，才调用原尺寸先验模型。分数不代表识别出物体的概率。边长不足 128 时保留输入。
3. 固定判别器、阈值与种子 41 后，再从未选过的 UHDM 编号中取 [40 对照片](results/audit_protocol.json)。每对的带纹照片和参考图都分别作为输入。区域成绩采用原尺寸中心 256 × 256 像素，整图仅统计触发次数。

| 模式 | 40 个带纹区域的平均 PSNR | 改善 / 下降 / 保留 | 40 个干净区域超过 48 dB |
|---|---:|---:|---:|
| 输入 | 15.87 | 0 / 0 / 40 | 40 |
| 直接恢复 | 17.69 | 38 / 2 / 0 | 17 |
| 先判断再恢复 | 17.11 | 16 / 0 / 24 | 40 |

保护模式处理的 16 个区域都有改善。计入另外 24 个跳过的区域，总体平均 +1.236 dB，95% 配对自举区间为 +0.515 至 +2.145 dB。40 个干净区域全部原样返回。对完整照片判断时，40 张带纹图只触发 9 张，干净图触发 0 张。局部干扰容易在整图平均时被稀释。

[探索性补测](results/safety.json)中，保护模式跳过原有 48 张干净图和全部 8 张团队样例，包括确有彩环的北极熊。119 个 DCID 参考区域仍有 4 个触发。该文件还列出第 90、95 百分位阈值的取舍。干净图原样返回计为 100 dB 上限，跳过带纹图计为零增益。不能据此声称算法已经能识别真实物体。

## Windows 复现

按[首页](../../README.md)在仓库根目录建立环境。下列命令只需随库文件。单图示例用于检查运行环境，输入为已有仿真图。使用自己的照片时换成对应路径。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
& $python -m physrestore.screen.verify -v
& $python -m physrestore.screen.analyze
& $python -m physrestore.screen.figures
& $python -m physrestore physrestore/results/example.png results/my_demo/guarded.png --backend screen-guarded --mode screen --device cpu
```

`screen-guarded` 保护模式可能原样返回，终端会显示 `"abstained": true`。明确要处理拍屏图时可试 `screen-native` 或 `screen-rgb`，注意对照细节。三者均固定种子 41，只支持 `--mode screen` 且不能与 `--fit-periodic` 同用。大图用 256 像素分块、192 像素步长和余弦窗融合，不混入缩图预测。原有默认后端不变。

### 重跑新增两组测试

继续使用同一 PowerShell 会话。下载程序按需读取官方归档，核对目录哈希、文件长度、CRC 和 SHA-256。网络中断可重复上一条命令。需要上游仍支持 HTTP 范围请求。第三方原图不随仓库分发。完整评分依赖见[实验环境](../README.md#按原图重跑)。

```powershell
& $python -m pip install -r requirements.txt
& $python -m physrestore.screen.fetch --confirmation
& $python -m physrestore.screen.data
& $python -m physrestore.screen.score
& $python -m physrestore.screen.analyze --run results/my_pixelstudy/primary --save
& $python -m physrestore.screen.figures --run results/my_pixelstudy/primary --gallery
& $python -m physrestore.screen.fetch --audit
& $python -m physrestore.screen.audit
```

打开 `results/my_pixelstudy/primary/inspection/index.html` 查看 32 组原图、四种输出和参考图。40 对保护复核写入 `results/my_pixelstudy/audit_results.json`。两组均可使用随库权重，重跑无需先训练。

### 从原图训练九组模型

```powershell
& $python -m physrestore.screen.fetch
& $python -m physrestore.screen.crops
& $python -m physrestore.screen.train
& $python -m physrestore.screen.guard
& $python -m physrestore.screen.score --folder results/my_pixelstudy/models
```

默认检测 CUDA，每次仅训练一组，权重写入 `results/my_pixelstudy/models`。已有完整检查点会核验后跳过。重训的判别器写入 `results/my_pixelstudy/guard.json`。不同环境的训练结果可能有细微差别。评测或绘图仅写本地工作目录，随库权重与归档分数保持不变。

### 复测原有样例

须先按[原有实验说明](../README.md#按原图重跑)建好测试缓存。下列第一条需要 159 对拍屏原图目录，可指定多个。最后两条的 `--team` 和图库重绘依赖已在本地生成的团队输入。没有团队照片时去掉 `--team` 并跳过最后一条。

```powershell
$images = Read-Host '原有拍屏测试原片及参考图目录'
& $python -m physrestore.screen.data --transfer "$images"
& $python -m physrestore.screen.score --full
& $python -m physrestore.screen.analyze --run results/my_pixelstudy/full --save
& $python -m physrestore.screen.safety --full --team
& $python -m physrestore.screen.gallery
```

`safety` 按新判定在随库逐图分数中选择保持输入或原尺寸模型的结果。`gallery` 在 `results/my_pixelstudy/team/index.html` 生成整图与同位置裁剪。所有训练日志、测试输入清单和分数均可在 [weights](weights) 与 [results](results) 查阅。
