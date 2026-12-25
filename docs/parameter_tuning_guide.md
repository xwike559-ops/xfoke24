# 模型参数整理与调参指导

日期：2026-05-22

本文档整理当前 `src/main.py` 中已经暴露的所有主要参数、默认值、对应模块，以及后续进行微调和组合搜索时建议采用的实验顺序。

需要区分两个概念：

- **代码默认值**：命令行不写该参数时实际使用的值。
- **推荐实验基线**：结合前面实验结果，更适合作为后续消融对照的起点。它不一定等于代码默认值。

## 1. 运行、数据与训练参数

| 参数 | 默认值 | 作用 | 调参建议 |
|---|---:|---|---|
| `--experiment-name` | `swin_fusion` | 实验名称，决定输出目录名 | 每次消融都写清楚变化点 |
| `--output-root` | `experiments/runs` | 实验输出根目录 | 一般不改 |
| `--train-dir` | `dataset/train` | 训练集路径 | 同一组对比必须固定 |
| `--val-dir` | `dataset/val` | 验证集路径 | 同一组对比必须固定 |
| `--test-dir` | `dataset/test` | 测试集路径 | 建议作为 locked test，不频繁更换 |
| `--img-size` | `512` | 输入尺寸，影响数据 resize 和 Swin token 网格 | 当前主实验建议固定 512 |
| `--batch-size` | `2` | batch 大小 | 显存允许可增大，但对比实验中必须一致 |
| `--num-workers` | `0` | DataLoader worker 数 | Windows 下 `0` 最稳 |
| `--epochs` | `10` | 训练轮数 | 10 轮筛选，20/30 轮确认 |
| `--seed` | `42` | 随机种子 | 控制变量实验必须固定 |
| `--lr` | `1e-4` | AdamW 学习率 | 优先固定，模型组合稳定后再微调 |
| `--weight-decay` | `1e-4` | AdamW 权重衰减 | 一般固定 |
| `--device` | `cuda` | 训练设备 | 如果无 CUDA，需要手动写 `--device cpu` |

注意：`MultiFocusDataset` 内部已有 `training=True` 时的数据增强逻辑，但当前 `main.py` 创建训练集时没有传入 `training=True`，因此训练增强实际上没有启用。后续如果要研究数据增强，需要先改这一点，否则不要把增强当成已开启因素。

## 2. 语义/低级结构先验 M 参数

| 参数 | 默认值 | 可选值 | 作用 |
|---|---:|---|---|
| `--use-semantic-prior` / `--no-semantic-prior` | 开启 | 布尔 | 是否生成 `M_full` 并注入 Swin attention |
| `--prior-diff-mode` | `lap` | `lap`, `grad`, `sobel`, `local_contrast`, `multiscale_focus` | 低级聚焦差异先验 |
| `--prior-semantic-mode` | `edge` | `edge`, `gate`, `weighted_sum`, `adaptive` | 语义先验与低级先验的组合方式 |
| `--prior-lam` | `2.0` | float | `edge/adaptive` 中语义边缘增强强度 |
| `--prior-gamma` | `1.5` | float | 对归一化后的 M 做幂次锐化 |
| `--prior-semantic-alpha` | `0.7` | 0 到 1 | `weighted_sum` 中低级先验权重 |
| `--prior-semantic-mu` | `0.5` | float | `adaptive` 中 `D*S_conf` 项强度 |
| `--prior-beta` | `1.0` | float | M 注入 Swin attention bias 的强度 |
| `--prior-bias-mode` | `sum_log` | `sum_log`, `sum`, `product`, `diff`, `hybrid` | attention bias 计算方式 |
| `--learnable-prior` | 关闭 | flag | 是否让 prior beta 可学习 |
| `--use-deeplab` / `--no-deeplab` | 开启 | 布尔 | 是否使用 DeepLabv3 语义置信度 |
| `--deeplab-ckpt-path` | `None` | path | 自定义 DeepLabv3 权重 |

当前实现细节：

- `grad` 和 `sobel` 在代码里基本等价。
- `edge`：`M = Normalize(D * (1 + lam * S_edge)) ^ gamma`。
- `gate`：`M = Normalize(D * S_conf) ^ gamma`。
- `weighted_sum`：`M = Normalize(alpha * D + (1-alpha) * S_edge) ^ gamma`。
- `adaptive`：`M = Normalize(D * (1 + lam*S_edge) + mu*D*S_conf) ^ gamma`。

已有实验结论：

- 语义先验整体是有帮助的，应继续保留。
- `prior_bias_mode` 中 `hybrid` 和 `sum_log` 表现最好。
- `prior_beta` 在 0 到 1 范围内比较稳定，继续增大可能带来噪声或过度关注。
- 暂时不优先尝试 `--learnable-prior`，先把固定 beta 的最佳组合找出来。

## 3. Bottleneck 注意力参数

| 参数 | 默认值 | 可选值 | 作用 |
|---|---:|---|---|
| `--bottleneck-attn-mode` | `pseudo` | `pseudo`, `true_cross`, `focus_competition` | bottleneck token 交互方式 |
| `--focus-competition-mode` | `learned` | `energy`, `learned`, `hybrid` | focus competition 的源质量估计方式 |
| `--focus-competition-alpha` | `1.0` | float | 源质量门控强度 |
| `--focus-competition-residual` | `pure` | `pure`, `direct` | 残差形式 |

模式解释：

- `pseudo`：旧版伪交叉注意力，两路 token 不是来自独立图像分支。
- `true_cross`：使用 `s4_f1` 和 `s4_f2` 分别构造 token，是真正双图像交叉注意力。
- `focus_competition`：在真实双图像 token 基础上加入源质量竞争，抑制散焦源污染。

调参建议：

- `true_cross` 已经验证有效，建议作为后续对照基线。
- `focus_competition` 属于较大的结构变化，应单独消融，不要和 loss、boundary attention 同时改。
- 若 `focus_competition` 有收益，再微调 `alpha=0.5/1.0/1.5` 和 `residual=pure/direct`。

## 4. 编码阶段特征注意力参数

| 参数 | 默认值 | 可选值 | 作用 |
|---|---:|---|---|
| `--feature-attn-mode` | `baseline` | `baseline`, `eca`, `spatial`, `eca_spatial`, `multiscale`, `eca_multiscale` | 所选 stage 统一使用的 attention |
| `--feature-attn-stages` | `all` | `all`, `none`, `stage1`, `stage2`, `stage3`, `stage4`, `stage23`，或逗号组合 | 哪些 stage 使用该 attention |
| `--feature-attn-config` | `None` | 如 `stage1:eca_spatial,stage2:multiscale` | 分 stage 指定 attention，会覆盖上面两个参数 |

模式解释：

- `baseline`：原始 `SpatialEnhanceModule`。
- `eca`：通道注意力。
- `spatial`：空间注意力。
- `eca_spatial`：通道 + 空间。
- `multiscale`：多尺度空间注意力。
- `eca_multiscale`：通道 + 多尺度空间注意力。

当前候选配置：

```bash
--feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca
```

已有结论：10 epoch 下有一点提升迹象但不明显。建议把它作为候选，而不是已经完全确认的最终结构。若 20 epoch 对比仍不明显，可以考虑简化。

## 5. Mask prior / mask refine 参数

| 参数 | 默认值 | 可选值 | 作用 |
|---|---:|---|---|
| `--mask-prior-mode` | `none` | `none`, `concat`, `gate`, `concat_gate` | 是否将 `M_full` 直接注入 mask head 前 |
| `--mask-prior-alpha` | `1.0` | float | prior gate 强度 |
| `--mask-refine-mode` | `none` | `none`, `residual`, `edge` | mask head 前的额外 refinement |
| `--mask-refine-alpha` | `1.0` | float | edge refinement 强度 |

已有实验结论：

- `M_full` 不适合和 mask head 建立直接关系。
- `mask_refine_mode=residual/edge` 没有带来有效提升。
- 后续默认保持：

```bash
--mask-prior-mode none
--mask-refine-mode none
```

这两条路线只建议用于复现实验，不建议继续作为主优化方向。

## 6. 边界感知 decoder attention 参数

| 参数 | 默认值 | 可选值 | 作用 |
|---|---:|---|---|
| `--boundary-attn-mode` | `none` | `none`, `spatial_only`, `channel_only`, `full` | decoder 边界感知注意力 |
| `--boundary-attn-alpha` | `1.0` | float | 边界 gate 调制强度 |
| `--boundary-attn-beta` | `0.5` | float | 边界增强卷积分支强度 |
| `--boundary-attn-stages` | `dec1,dec2,dec3` | `all`, `none`, `dec1`, `dec2`, `dec3`，或逗号组合 | 应用到哪些 decoder 层 |

实现特点：

- 边界图来自 `|grad(img1) - grad(img2)|`。
- 不依赖 `M_full`。
- 不强迫 mask 与 prior 对齐。
- 目标是改善 decoder 特征质量，从而间接减少聚散焦边界伪影。

调参建议：

1. 先测 `none` vs `spatial_only` vs `full`。
2. 第一轮建议只加 `dec1`，因为它最接近最终 mask 分辨率，改动最小。
3. 如果 `dec1` 有效，再扩展到 `dec1,dec2` 或 `dec1,dec2,dec3`。
4. 如果出现 halo 或过锐，降低 `beta`。
5. 如果 mask 噪声变多，降低 `alpha` 或只保留 `dec1`。

## 7. Loss 参数

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--loss` | `improved` | 选择 loss 类型 |
| `--w-detail` | `2.0` | LoG 细节保持 |
| `--w-ssim` | `0.5` | 与 LoG soft target 的 SSIM |
| `--w-struct` | `0.0` | 图像焦点权重引导的结构梯度损失 |
| `--w-ms-grad` | `0.0` | 多尺度 Sobel 梯度损失 |
| `--w-mask-bin` | `0.05` | mask 二值化约束 |
| `--w-tv-edge` | `0.0` | 边界感知 TV |
| `--tv-edge-sigma` | `0.15` | edge-aware TV 的边缘敏感度 |
| `--w-mask-tv` | `0.02` | 普通 mask TV 平滑 |
| `--w-grad` | `10.0` | stable loss 梯度项 |
| `--w-intensity` | `1.0` | stable loss 强度项 |
| `--w-mask` | `0.1` | stable loss mask 项 |

当前注意点：

- `trainer.py` 当前期望 loss 返回 8 个值。
- `ImprovedFusionLoss` 返回 8 个值。
- `StableFusionLoss` 返回 4 个值。
- 因此 `--loss stable` 目前不是即插即用，除非同步修改 trainer 的解包逻辑。

当前 `ImprovedFusionLoss` 包含：

- `L_detail`：LoG 细节保持。
- `L_ssim`：与 LoG 权重构造的 soft target 做 SSIM。
- `L_struct`：已改为使用图像派生的 detached focus weight，不再使用 `mask.detach()`。
- `L_ms_grad`：多尺度一阶 Sobel 梯度保持。
- `L_tv_edge`：在聚散焦边界处减弱 TV 惩罚，使 mask 可以有更锐利过渡。
- `L_mask_bin`：鼓励 mask 接近 0/1。
- `L_mask_tv`：抑制 mask 碎片和噪声。

调参建议：

- 如果 mask 坍缩到全 0 或全 1：保留 `w_ssim=0.2~0.5`，开启 `w_struct`，并检查 `mask_mean`。
- 如果 mask 太灰：提高 `w_mask_bin` 到 `0.08` 或 `0.10`。
- 如果 mask 太碎：适当提高 `w_mask_tv`，或使用 `w_tv_edge` 替代强普通 TV。
- 如果边界太糊：不要盲目提高普通 TV，优先尝试 `w_tv_edge`。
- 如果 fused 图过锐或噪声增强：降低 `w_detail` 或 `w-ms-grad`。

## 8. 输出与评估参数

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--max-samples` | `5` | 保存多少组 fused/mask/prior 样本 |
| `--max-figures` | `3` | 保存多少组 overview 图 |
| `--show-figures` | 关闭 | 是否显示 matplotlib 图窗 |

评估时重点看：

- fused 是否清晰。
- 聚散焦边界是否有 halo、重影、模糊过渡。
- mask 是否坍缩、过灰、过碎。
- `mask_stats.csv` 中的 `mask_mean`、`mask_std`、`mask_binary_score`、`mask_tv`。

注意：`mask_binary_score` 越低不一定越好。全 0 / 全 1 mask 也会让它很低，所以必须结合 `mask_mean` 和可视化判断。

## 9. 当前固定结构参数

这些值目前不是 CLI 参数，不建议在常规调参阶段改：

| 模块 | 固定值 |
|---|---|
| 输入通道 | `3` |
| base channels | `64` |
| DenseConvBlock growth | `32` |
| DenseConvBlock layers | `3` |
| CNN stage 数量 | `4` |
| PatchTokenMixer patch size | `2` |
| Swin window size | `8` |
| stage1 embed/head | `96 / 4` |
| stage2 embed/head | `128 / 4` |
| stage3 embed/head | `160 / 5` |
| stage4 embed/head | `192 / 6` |
| 每个 stage Swin block 数 | `2` |
| bottleneck token dim | `192` |
| bottleneck heads | `6` |
| 最终融合公式 | `fused = mask * img1 + (1-mask) * img2` |

补充：`up0/dec0` 在模型里定义了，但当前 forward 没有使用。常规参数搜索阶段先不要动它。

## 10. 推荐控制基线

代码默认基线是：

```bash
python src/main.py \
  --experiment-name code_default \
  --train-dir dataset/train \
  --val-dir dataset/val \
  --test-dir dataset/test \
  --img-size 512 \
  --batch-size 2 \
  --epochs 10
```

但它使用的是 `bottleneck-attn-mode=pseudo`，并不是当前更推荐的实验起点。

后续建议使用这个控制基线：

```bash
python src/main.py \
  --experiment-name control_true_cross_attn \
  --train-dir dataset/train \
  --val-dir dataset/val \
  --test-dir dataset/test \
  --img-size 512 \
  --batch-size 2 \
  --epochs 10 \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --mask-prior-mode none \
  --mask-refine-mode none \
  --boundary-attn-mode none \
  --w-detail 2.0 \
  --w-ssim 0.5 \
  --w-struct 0.0 \
  --w-ms-grad 0.0 \
  --w-mask-bin 0.05 \
  --w-mask-tv 0.02 \
  --w-tv-edge 0.0
```

## 11. 推荐调参顺序

### 第一阶段：先稳定 loss

目标：避免 mask 坍缩，同时保持 fused 细节。

建议对比：

```bash
# 当前 loss 基线
python src/main.py --experiment-name loss_base \
  --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test \
  --img-size 512 --batch-size 2 --epochs 10 \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --boundary-attn-mode none \
  --w-detail 2.0 --w-ssim 0.5 --w-struct 0.0 --w-ms-grad 0.0 \
  --w-mask-bin 0.05 --w-mask-tv 0.02 --w-tv-edge 0.0

# 开启修复后的 L_struct，保留小 SSIM
python src/main.py --experiment-name loss_struct_w03_ssim02 \
  --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test \
  --img-size 512 --batch-size 2 --epochs 10 \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --boundary-attn-mode none \
  --w-detail 2.0 --w-ssim 0.2 --w-struct 0.3 --w-ms-grad 0.0 \
  --w-mask-bin 0.05 --w-mask-tv 0.02 --w-tv-edge 0.0

# 轻量加入多尺度梯度
python src/main.py --experiment-name loss_struct_msgrad \
  --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test \
  --img-size 512 --batch-size 2 --epochs 10 \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --boundary-attn-mode none \
  --w-detail 2.0 --w-ssim 0.2 --w-struct 0.3 --w-ms-grad 0.1 \
  --w-mask-bin 0.05 --w-mask-tv 0.02 --w-tv-edge 0.0

# 尝试边界感知 TV
python src/main.py --experiment-name loss_edge_tv \
  --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test \
  --img-size 512 --batch-size 2 --epochs 10 \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --boundary-attn-mode none \
  --w-detail 2.0 --w-ssim 0.2 --w-struct 0.3 --w-ms-grad 0.0 \
  --w-mask-bin 0.05 --w-mask-tv 0.02 --w-tv-edge 0.02 --tv-edge-sigma 0.15
```

### 第二阶段：比较 bottleneck 结构

目标：判断 `true_cross` 是否需要升级到 `focus_competition`。

```bash
python src/main.py --experiment-name bottleneck_true_cross \
  --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test \
  --img-size 512 --batch-size 2 --epochs 10 \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --boundary-attn-mode none

python src/main.py --experiment-name bottleneck_fc_energy \
  --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test \
  --img-size 512 --batch-size 2 --epochs 10 \
  --bottleneck-attn-mode focus_competition \
  --focus-competition-mode energy \
  --focus-competition-alpha 1.0 \
  --focus-competition-residual pure \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --boundary-attn-mode none

python src/main.py --experiment-name bottleneck_fc_learned \
  --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test \
  --img-size 512 --batch-size 2 --epochs 10 \
  --bottleneck-attn-mode focus_competition \
  --focus-competition-mode learned \
  --focus-competition-alpha 1.0 \
  --focus-competition-residual pure \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --boundary-attn-mode none
```

### 第三阶段：测试边界感知 decoder attention

目标：减少聚散焦边界伪影。

```bash
python src/main.py --experiment-name bgda_none \
  --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test \
  --img-size 512 --batch-size 2 --epochs 10 \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --boundary-attn-mode none

python src/main.py --experiment-name bgda_dec1_spatial \
  --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test \
  --img-size 512 --batch-size 2 --epochs 10 \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --boundary-attn-mode spatial_only \
  --boundary-attn-stages dec1 \
  --boundary-attn-alpha 1.0 \
  --boundary-attn-beta 0.5

python src/main.py --experiment-name bgda_dec1_full \
  --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test \
  --img-size 512 --batch-size 2 --epochs 10 \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --boundary-attn-mode full \
  --boundary-attn-stages dec1 \
  --boundary-attn-alpha 1.0 \
  --boundary-attn-beta 0.5
```

如果 `dec1` 有效，再扩展：

- `--boundary-attn-stages dec1,dec2`
- `--boundary-attn-stages dec1,dec2,dec3`
- `--boundary-attn-alpha 0.5 / 1.0 / 1.5`
- `--boundary-attn-beta 0.25 / 0.5 / 0.75`

### 第四阶段：微调先验 M

建议顺序：

```bash
--prior-diff-mode lap
--prior-diff-mode local_contrast
--prior-diff-mode multiscale_focus
```

然后比较：

```bash
--prior-bias-mode sum_log
--prior-bias-mode hybrid
```

再微调：

```bash
--prior-beta 0.5
--prior-beta 1.0
--prior-gamma 1.0
--prior-gamma 1.5
--prior-gamma 2.0
```

原则：不要只看 M 是否更锐，要看 fused 是否更清晰、mask 是否更可靠。

### 第五阶段：确认 stage attention 是否保留

只做少量对比：

```bash
--feature-attn-mode baseline
```

对比：

```bash
--feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca
```

如果 20 epoch 后优势仍不明显，可以尝试简化：

```bash
--feature-attn-config stage1:eca_spatial,stage2:baseline,stage3:baseline,stage4:eca
```

## 12. 每次实验建议记录内容

每次 run 后记录：

- 完整命令。
- train loss / val loss 曲线趋势。
- fused 是否更清晰。
- 聚散焦边界是否有 halo、重影、模糊。
- mask 是否坍缩、过灰、过碎。
- `mask_stats.csv` 中的 `mask_mean`、`mask_std`、`mask_binary_score`、`mask_tv`。
- prior 图和 mask 是否有可解释关系。
- 失败样本截图或描述。

判断优先级：

1. fused 主观质量最高优先。
2. 边界伪影是否减少。
3. mask 是否合理。
4. loss 数值只作为参考，不能单独决定优劣。

## 13. 暂时不建议继续投入的参数

除非是复现实验，不建议继续优先尝试：

- `--mask-prior-mode concat/gate/concat_gate`
- `--mask-refine-mode residual/edge`
- `--prior-beta` 大于 1.0
- `--learnable-prior`
- `--loss stable`
- 一次同时改多个结构和多个 loss 权重

## 14. 推荐命名方式

建议实验名直接包含变化点：

```text
loss_struct_w03_ssim02
loss_msgrad_w01
bottleneck_fc_learned_a10
bgda_dec1_full_a10_b05
prior_multiscale_sumlog_beta10
prior_lc_hybrid_beta05
```

这样后续整理 `optimization_logger.md` 和实验结果会清楚很多。

## 15. 当前建议的下一轮起点

如果要继续系统摸索最优组合，建议从下面命令开始：

```bash
python src/main.py \
  --experiment-name next_control \
  --train-dir dataset/train \
  --val-dir dataset/val \
  --test-dir dataset/test \
  --img-size 512 \
  --batch-size 2 \
  --epochs 10 \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca \
  --prior-bias-mode sum_log \
  --prior-beta 1.0 \
  --mask-prior-mode none \
  --mask-refine-mode none \
  --boundary-attn-mode none \
  --w-detail 2.0 \
  --w-ssim 0.5 \
  --w-struct 0.0 \
  --w-ms-grad 0.0 \
  --w-mask-bin 0.05 \
  --w-mask-tv 0.02 \
  --w-tv-edge 0.0
```

之后按顺序：

1. 先开启修复后的结构损失：`--w-struct 0.3 --w-ssim 0.2`。
2. 再测试 `focus_competition`。
3. 再测试 `boundary-attn` 的 `dec1`。
4. 再微调 prior 组合。
5. 最后把候选组合拉到 20 或 30 epoch 做确认。

