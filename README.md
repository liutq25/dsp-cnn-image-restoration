# PhysRestore · 单幅照片中的条纹与频闪恢复

同一张照片里，衬衫的细线应该保留，拍屏产生的彩条却应该尽量去掉。我们先检查周期起伏能否跨区域延续，再让网络修正剩余误差。**最有证据支持的改进是先拟合条纹。** 在 28 张复合仿真图上，打开这一步使四个固定后端的平均 PSNR 提高 0.16 至 0.23 dB。直接给网络增加物理特征的收益随架构变化。

[下载课程论文](课程论文_数字信号处理与CNN图像条纹与莫尔纹去除.docx?raw=1) · [下载答辩稿](答辩汇报_数字信号处理与CNN图像去条纹与去莫尔纹.pptx?raw=1) · [模型和复现实验](physrestore/README.md) · [逐图成绩](physrestore/results/scores.csv)

## 拍屏恢复的代价是什么？

![团队实拍。北极熊肩部的彩环变淡，毛发也变软。](physrestore/screen/results/02.png)

![团队实拍。衬衫原有的细线也被削弱。](physrestore/screen/results/05.png)

两幅图都在同一位置比较。缩小整图训练时，一些细纹已经消失。改用原尺寸裁片后，网络对细纹更敏感，能压低一部分彩环，也会抹掉织物细节。上述样例没有干净参考。

- **训练方式。** 在新增的 32 对 UHDM 实拍中心区域上，保持网络和先验不变，原尺寸训练比缩图训练平均提高 1.517 dB。三个随机种子都显示这一趋势。固定原尺寸后，加入先验比只用 RGB 平均低 0.048 dB。ESDNet 在这组图片上仍然领先。
- **纹理保护。** 另取 40 对 UHDM 照片，固定判断规则再测试。40 个干净区域都原样保留。带纹的 40 个区域只处理了 16 个，其余 24 个跳过，全部带纹区域平均提高 1.236 dB。换成整张照片后只触发 9 张，局部干扰容易漏掉。

[查看八组实拍、配对统计与运行方法](physrestore/screen/README.md) · [逐张增益图](physrestore/screen/results/paired.png) · [40 对独立复核](physrestore/screen/results/audit_results.json)

## 哪些图会赢，哪些图会输

![复合仿真效果。上排优势最大，下排反而落后。输入、传统最高分、紧凑 Restormer、拟合后接 Phys-Restormer、干净参考。](physrestore/results/extremes.png)

这里是**仿真**。每张图从小波 + FFT、VSNR、ARPENOS 中取最高 PSNR，再与显式拟合加 Phys-Restormer 比较。28 张中有 25 张领先，平均差 +3.99 dB。上图按差值展示两端，分别为 +7.58 和 −3.05 dB。逐图挑选最高分需要干净参考，只用于评估。[完整排序](physrestore/results/ranking.json)

![四组固定后端的显式拟合开关实验，点表示均值，横线表示按底图自举的 95% 区间。](physrestore/results/gain.png)

在这 28 张图上，显式拟合改善了 14 张，其余 14 张没有触发。**给网络增加先验通道**是另一项实验。关闭拟合后，Phys-NAFNet 相对同预算 RGB 组下降 0.393 dB，Phys-Restormer 提高 0.042 dB，后者的 95% 区间包含零。[逐项消融](physrestore/results/diagnostics.json)

## 实拍能做到什么

| 场景 | 实测结果 |
|---|---|
| 真实频闪 | 已知场景、整图缩至 128 × 128 时，Bricker 的 14 张图平均从 15.67 提高到 23.89 dB。RIFLE 的 12 张图由纯 Restormer 领先。 |
| 屏幕彩纹 | 对 159 张照片另取原尺寸中央裁剪。UHDM 上 ESDNet 为 20.51 dB，Phys-Restormer 为 17.33 dB。北极熊肩部等彩环仍清晰可见。[原尺寸结果](physrestore/results/native.json) |
| 干净纹理 | 拍屏模式下，Phys-Restormer 有 46/48 张超过 48 dB。自动选择模式只有 39/48 张达标。整面规则纹样仍可能误删。 |
| 团队样例 | 论文第 12 至 16 页、答辩第 10 至 19 页展示原有两组四联图。9 张照片和 1 张经过旧模型处理的超市图均无配对真值，未计入评分。[取景和输出记录](physrestore/results/team.json) |

## Windows 上跑第一张

下载 [main 源码 ZIP](https://github.com/liutq25/dsp-cnn-image-restoration/archive/refs/heads/main.zip) 并解压，或克隆本仓库。在含 `README.md` 的项目根目录打开 PowerShell，使用 64 位 Python 3.11 至 3.13。四份混合任务权重、九份拍屏实验权重和样例随源码提供。安装依赖后，下面的示例不需要另下数据、MATLAB、Git LFS 或显卡。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r physrestore/requirements.txt
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
.\.venv\Scripts\python.exe -m physrestore physrestore/results/example.png results/my_demo/output.png --mode flicker --fit-periodic --device cpu
.\.venv\Scripts\python.exe -m physrestore.verify -v
.\.venv\Scripts\python.exe -m physrestore.screen.verify -v
```

打开 `results/my_demo/output.png`，对照[示例输入](physrestore/results/example.png)和[预期输出](physrestore/results/restored.png)。示例是上图第一排。运行自己的图片时替换输入和输出路径，输出须为不同的 PNG 文件。模式与尺寸限制见[命令说明](physrestore/README.md#单图处理)。

## 文件导航

| 位置 | 用途 |
|---|---|
| [physrestore/](physrestore) | 统一入口、物理特征、模型、训练、场景选择、实拍图库和测试 |
| [physrestore/weights/](physrestore/weights) | 四份固定权重，可通过 `--backend` 切换 |
| [physrestore/screen/](physrestore/screen) | 原尺寸拍屏、[九次训练](physrestore/screen/weights)、[逐图成绩](physrestore/screen/results/scores.csv)、整图保护和实拍对比 |
| [physrestore/results/](physrestore/results) | 数据划分、训练日志、测试分数、前端开关对比和图表 |
| [data/](data) 和 [third_party/](third_party) | 数据来源、外部模型与许可。完整实拍和第三方数据请从各自来源获取 |
| [频域算法与受控实验](paper_v3/PROJECT_OVERVIEW.md) | 局部印花实验、显式条纹拟合和误删分析 |
| [原有 120 组图库](paper_v3/results/stripe_gallery/README.md) | 早期流程下的公开频闪与仿真样例，含 Windows 复现说明和[统计图](paper_v3/results/stripe_gallery/metrics/README.md) |
| [results/](results)、[课程实验索引](COURSE_ARCHIVE.md) | 早期模型、对照和记录，使用与本文不同的样本与协议 |

仓库公开。登录 GitHub 后可[编辑首页](https://github.com/liutq25/dsp-cnn-image-restoration/edit/main/README.md)，或 [Fork](https://github.com/liutq25/dsp-cnn-image-restoration/fork) 后向 `main` 提交 Pull Request。
