# MultiFusion 实验手册与复核记录

## 结论

建议保留 A7 作为参考结构，A8、A9 作为待验证方案。现有证据不足以断言焦点质量门控和边界注意力叠加有稳定收益。旧的两次训练同时改变瓶颈和边界模块，不能据此单独评价 FCGCA。

新实验只比较瓶颈结构和边界模块。使用 256 × 256、8 轮、3 个种子进行筛选。当前数据划分按原样使用，训练与测试有 5 对、验证与测试有 13 对内容重复，训练与验证还存在疑似跨场景配对。**这些数值只适合工程筛选，不能用于声称独立测试集上的泛化优势。** 之前的 512 × 512、30 轮训练没有在这里复现。原始数据、根目录旧权重与历史记录均保留。

### 两种选模方式

主分析固定使用第 8 轮，避免看测试结果挑选轮次。辅助分析使用每次训练中验证总损失最低的检查点。每个种子分别计算 28 对图像的均值，再对种子 42、43、44 等权平均。± 为种子间样本标准差。

| 组别 | 瓶颈 | BGDA | 第 8 轮 Qabf ↑ | 验证最优 Qabf ↑ | 第 8 轮 Nabf ↓ | 验证最优 Nabf ↓ |
|---|---|---|---:|---:|---:|---:|
| A4 | True Cross | 关 | 0.777966 ± 0.002188 | 0.781719 ± 0.002221 | 0.000318 | 0.000251 |
| A7 | True Cross | 开 | 0.779545 ± 0.002724 | 0.782509 ± 0.000454 | 0.000271 | 0.000229 |
| A8 | FCGCA | 关 | 0.779280 ± 0.000283 | 0.782455 ± 0.000908 | 0.000288 | 0.000223 |
| A9 | FCGCA | 开 | 0.779353 ± 0.001264 | 0.782920 ± 0.001407 | 0.000287 | 0.000226 |

| 组别 | 第 8 轮 MI ↑ | 第 8 轮 VIF ↑ | 验证最优 MI ↑ | 验证最优 VIF ↑ | 可训练参数 |
|---|---:|---:|---:|---:|---:|
| A4 | 9.48554 | 1.39863 | 9.38519 | 1.41149 | 4,237,275 |
| A7 | 9.47095 | 1.40463 | 9.35723 | 1.41724 | 4,261,230 |
| A8 | 9.46413 | 1.40294 | 9.35193 | 1.41606 | 4,332,173 |
| A9 | 9.44499 | 1.40208 | 9.34155 | 1.41889 | 4,356,128 |

### 怎样解读

- **固定 BGDA 关闭**，A8 − A4 的 Qabf 在两套规则下分别为 +0.001314、+0.000736。第 8 轮的三个种子中两次为正、一次为负。
- **固定 BGDA 开启**，A9 − A7 分别为 −0.000192、+0.000411。两套规则的排序发生反转。第 8 轮的三个差值为 +0.001587、−0.000965、−0.001198。无法稳定地区分两者。
- **交互效应**定义为 (A9 − A8) − (A7 − A4)。Qabf 的结果为 −0.001506、−0.000325。Nabf 为 +0.000047、+0.000025，越低越好。两者均未呈现平均正协同。三次种子不足以得出显著性结论，这也不能证明门控机制无效。
- **输入顺序值得排查**。第 8 轮 A7 的融合图交换 MAE 为 0.00492，Mask 互补误差为 0.40914。源图相似区域可能使图像误差较小而 Mask 偏差较大。后续建议单独检查有明显源图差异的区域。不能直接将此值解释为错误像素比例。
- FCGCA 同时改变了质量评分、V 门控及残差投影。若要进一步归因到门控，下一项对照应保留残差结构并将 Q 固定为 1。正式主表前，先冻结独立划分、训练预算和选模规则，再进行 512 分辨率复核。

## 修复与验证

1. `src/models/hybrid_fusion_net.py` 现在从全局初始化中排除语义先验子树，并在通用初始化完成后将 FCGCA 评分调制末层重新置零。部分解码层关闭时不再向 Identity 传入两个张量。官方及自定义权重路径都做了回归测试。
2. 根目录历史模型与旧 `20260528-123909-fc_a2_learned` 中各有 63 个四维卷积权重与官方 DeepLabV3-ResNet50 不同。该发现与旧初始化路径一致，单凭检查点无法还原当时完整训练过程。直接加载历史整网检查点仍会读出其原有参数，旧权重不会被自动修复。新实验 12 份最终、12 份最佳权重的 370 个 DeepLab 状态项全部逐项等于官方值。
3. `--paired-init` 用层名与种子确定共享层的初始化。四组的共享权重哈希逐个比对。除了两项实验因素、名称和输出位置，其余配置、训练验证文件与顺序、源码哈希一致。分阶段特征增强保持 eca_spatial / multiscale / spatial / eca，先验为 lap、edge、sum_log。FCGCA 为 learned、pure，BGDA 开启时覆盖全部三级解码器。
4. 每次 115 个训练组合、30 个验证组合，AdamW，学习率和权重衰减均 0.0001，batch 2，BF16 自动混合精度，损失以 FP32 计算，梯度裁剪阈值 3。每次 464 次参数更新，合计 5,568 次，未跳步。训练期间跳过自动测试。训练峰值约 2412–2539 MiB，指 PyTorch 分配量，不含桌面或驱动占用。除去首轮后平均每轮约 9.0 秒，包含验证，不含保存检查点。
5. 恢复验证包括带随机失活的小模型、真实 HybridFusionNet 的 CPU 小样本实验。后者关闭 DeepLab，使用 128 分辨率，连续两轮与中断后恢复最终 473 个状态项完全相等。CUDA 训练已验证 BF16，未承诺 GPU 跨版本逐位重现。FP16 和自动选择分支可用，未作相同规模验证。

## VS Code 快速操作

用「文件 → 打开文件夹」打开 `D:\图像融合\Multi-fusion_cnn-swinv2`。按 **Ctrl+Shift+D**，选择启动项后按 **Ctrl+F5**。需要断点调试时按 **F5**。已通过命令行验证两套新推理参数，各生成五对结果，未直接操作 VS Code 窗口。

| 需要做的事 | 在下拉菜单里选择 |
|---|---|
| 看修复后的模型 | 修复后 A7 推理，或修复后 A9 推理。使用种子 42 的验证最优模型，结果在 `out/vscode_A7`、`out/vscode_A9` |
| 查历史结果 | GPU 批量推理 · 历史 512 权重 |
| 只看图表 | 重画三种子论文图。会刷新默认报告中的同名图，不启动训练 |
| 做一次独立训练 | 训练 A7 · 256 · BF16 · 8 轮。保存到 `experiments/runs` |
| 恢复一次中断训练 | 从 last.pt 续训。输入检查点路径和目标总轮数 |
| 按同一种子跑四组 | 四组消融 · 新建或接续。选择新的目录名，或输入原实验目录名和同一种子 |
| 重新评测已有四组 | 重新评测三种子。填写未使用过的报告目录名 |

终端下拉菜单选择 **MultiFusion (Conda)**。也可以在项目根目录用 PowerShell 调用 `D:\Miniconda3\envs\MultiFusion\python.exe`。如果编辑器显示错误解释器，用 Ctrl+Shift+P 搜索 `Python: Select Interpreter`。

## 训练、恢复和记录

- `--amp off|auto|bf16|fp16` 控制精度。直接运行原入口默认 off。CUDA 下 auto 优先用 BF16，无法使用时切到 FP16，FP16 启用梯度缩放。`--accum-steps` 默认 1。累积按微批均值计，含 BatchNorm 的模型仍使用微批统计。
- 每个完整轮次写入 `checkpoints/last.pt`。保存模型、AdamW、缩放器、完整轮次、步数、最佳损失、历史记录、配置、数据摘要、Python / NumPy / PyTorch / CUDA 随机状态及 shuffle 生成器。中断轮次会重跑。第一次保存前中断需从头训练。`best.pth` 和 `swin_fusion_final.pth` 是推理用权重，不含可恢复的优化器。
- `logs/epochs.csv` 记录训练与验证各损失项、耗时、吞吐、峰值显存、学习率与跳步。`logs/status.json` 记录当前完成状态。`logs/manifest.json` 保存路径、配对和内容哈希。开启配对初始化时另存 `logs/init_hashes.json`。损坏图像会明确报错，不再递归替换样本。原数据文件和划分未修改。
- `--tensorboard` 开启事件日志。若在独立训练第 3 轮中断，目标共 8 轮，恢复时仍填 8。建议用未完成的独立训练做接续测试，避免延长已归档四组中的单个模型而破坏实验协议。

```powershell
python start.py --resume "实验目录/checkpoints/last.pt" --epochs 8
python -m tensorboard.main --logdir experiments/fc_bg_256_s42 --host 127.0.0.1
python -m unittest discover -s tests -v
```

### 复跑四组

```powershell
python scripts/factorial.py --root experiments/fc_bg_repeat42 --seed 42 --epochs 8 --size 256 --batch 2 --amp bf16
```

中断时，在相同命令后追加 `--continue-runs`。已完成的组将跳过，未完成的组使用最近一个完整轮次的检查点。每个新种子使用独立的根目录。

### 评测与出图

```powershell
python scripts/paper_eval.py --study experiments/fc_bg_256_s42 experiments/fc_bg_256_s43 experiments/fc_bg_256_s44 --expected 28 --out experiments/reports/new_final
python scripts/paper_eval.py --study experiments/fc_bg_256_s42 experiments/fc_bg_256_s43 experiments/fc_bg_256_s44 --expected 28 --checkpoint best.pth --out experiments/reports/new_best
python scripts/paper_figures.py --report experiments/reports/new_final --compare-best experiments/reports/new_best --pairs pair1 pair10 pair21 --crop 50 86 78 --formats png svg pdf --dpi 400
```

第三方方法使用相同尺寸的源图与结果图。下面是接口示例，替换为真实目录后再运行。每个输入组应有 `pair1/A.jpg` 和 `pair1/B.jpg` 等文件。输出可用 `pair1/fused.png` 或 `fuse-1.png`。每个方法重复一次 `--method`。默认不偷偷调整外部结果尺寸。已用两组现有输出验证外部接口，未运行其他论文模型。

```powershell
python scripts/paper_eval.py --input input --method Ours=out/ours --method SwinFusion=out/SwinFusion --out experiments/reports/comparison
python scripts/paper_figures.py --report experiments/reports/comparison --pairs pair1 --formats png svg pdf
```

## 评价口径与文件导航

- 四组均在 FP32 下评测，源图按训练入口的双线性方式统一至 256 × 256。转换为 8 位亮度图，全图评价，不裁去边界。运行时间仅作诊断，不应和其他机器的速度直接比较。
- Qabf 用 Sobel 梯度强度与方向保留，反射边界。Nabf 用改进的伪影计算，参照 [RFN-Nest 的 MATLAB 公式](https://github.com/hli1221/imagefusion-rfn-nest/blob/master/analysis_matlab/analysis_nabf.m)。不同实现的填充和方向约定可能不同，未同外部 MATLAB 程序逐图比对，不直接混用文献数值。
- MI 为两路 256 灰度级互信息之和，单位 bit。VIF 为两路多尺度 VIF 之和。SSIM_src、MS_SSIM_src 对两张源图分别计算再取均值。其余指标为 EN、SF、AG、SCD。没有全聚焦真值，因此主表不报告全参考 PSNR。旧 `.metric-work/eval_multi_method.py` 另保留 16 项接口，旧 SSIM 为两源求和，旧 PSNR 为归一化输入相对源图的数值，两者不能与主表直接比较。已修正旧 PSNR 动态范围、移除重复递归函数，并补齐 Qabf、Nabf、SSIM、MS-SSIM 的依赖。
- `swap_mae` 为交换 A/B 后融合图的平均绝对差。`mask_swap_mae` 为两次 Mask 之和与 1 的平均绝对差。均使用量化前的输出。`mask_ambiguity` 为 M(1−M) 的均值，`mask_tv` 为两个轴平均绝对差之和。
- 项目下 `experiments/reports/fc_bg_256_3seeds` 是主分析，后缀 `_best` 是辅助分析。`summary.csv` 和 `std_across_seeds.csv` 分别是跨种子均值和标准差。`by_seed.csv` 是各自均值，`per_pair.csv` 为每套 336 行原始记录。`effects.csv`、`effects_by_seed.csv` 和 `paired_effects.csv` 分别是效应均值、按种子和配对的差值。`runs.csv` 含参数量、显存、权重哈希及 DeepLab 核验。`protocol.json` 为评测配置。
- `figures` 下 01 为训练曲线，阴影代表种子间样本标准差。02 为交互图，误差棒代表种子间样本标准差。03 显示逐场景差异，04 和 05 为种子 42 的固定裁剪与中间图。06 为指标对照。主分析另有 07，比较两套选模方式，空心圆为各个种子，菱形为均值。PNG 为 400 dpi，SVG、PDF 保留矢量文字和曲线，图像本身保持栅格。
- 本地 `images` 保留每个种子、每对图的输出和诊断图。分享包省略完整图像目录、训练数据和大体积权重。模型文件保存在项目下 `experiments/fc_bg_256_s42`、`fc_bg_256_s43`、`fc_bg_256_s44` 中，目录内的 `runs.json` 可查每组具体路径。

