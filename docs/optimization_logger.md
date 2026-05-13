模型优化日志

本文档记录每次模型优化步骤。每个条目都应保持变量变更清晰，以便后续的消融实验结果能回溯到代码、配置和视觉结论。

记录规则

1. 每个条目记录一个优化目标。
2. 除非条目中明确说明，否则保持基线不变。
3. 在进行实验之前，记录变更的文件和预期效果。
4. 测试后，记录确切的命令、运行目录和观察到的产物。
5. 将人工结论部分留给人类进行视觉评估。
6. 在检查完融合图像、掩码和先验M图之前，不要标记优化为已接受。

---

条目 001 - 底层先验模式扩展

日期：2026-05-09

状态：已实现，等待用户实验

设计对齐性：

• 遵循设计路线：先验M可靠性 -> 注意力引导 -> 掩码可靠性 -> 融合质量。

• 不改变融合公式。

• 此步骤不改变解码器、损失函数或瓶颈注意力。

• 保留现有的DeepLabv3语义先验路径，因为其语义可靠性已得到验证。

优化目标：

扩展SemanticPriorM使用的底层结构/焦点先验选项。这可以在保持相同语义增强分支的同时，对不同先验图进行受控的消融研究。

变更文件：

• src/models/hybrid_fusion_net.py

• src/main.py

• docs/optimization_logger.md

代码变更：

• 保留默认的prior_diff_mode=lap作为当前基线。

• 添加sobel作为现有梯度幅度先验的明确别名。

• 添加基于局部方差/对比度差异的local_contrast先验。

• 添加基于多个窗口大小下平均局部对比度和梯度响应的multiscale_focus先验。

• 扩展了--prior-diff-mode的CLI选项。

可用先验模式：
lap
grad
sobel
local_contrast
multiscale_focus


推荐的消融顺序：

1. lap：当前默认基线。
2. grad：现有的梯度差异基线。
3. sobel：为论文/实验清晰度而命名的显式Sobel。
4. local_contrast：更强的局部纹理和细胞结构对比度先验。
5. multiscale_focus：跨纹理尺度的更稳健的焦点测量先验。

建议命令：
python start.py --experiment-name prior_lap --prior-diff-mode lap
python start.py --experiment-name prior_grad --prior-diff-mode grad
python start.py --experiment-name prior_sobel --prior-diff-mode sobel
python start.py --experiment-name prior_local_contrast --prior-diff-mode local_contrast
python start.py --experiment-name prior_multiscale_focus --prior-diff-mode multiscale_focus


预期观察结果：

• lap：对尖锐的高频差异敏感；是物体边缘的良好基线。

• grad/sobel：应更直接地突出连续边缘过渡。

• local_contrast：可能有助于纹理或微观结构，但也可能放大噪声。

• multiscale_focus：可能在混合大小的焦点结构上更稳定，但存在先验边界更平滑的风险。

验证清单：

• 前向传播适用于每个先验模式。

• fused_image、mask和mask_logits保持与之前相同的形状。

• 训练元数据记录semantic_prior.prior_diff_mode。

• 每次运行在experiments/runs目录下产生可比较的融合/掩码输出。

手动测试结论：
运行目录：

视觉结论：

掩码结论：

先验M结论：

接受的模式：

观察到的问題：

下一步：

条目 002 - 低级先验与组合方式验证

日期：2026-05-09

状态：用户已验证，详细视觉结论待人工填写

设计对齐性：

- 本条目属于`plan_big.md`中的先验M优化阶段。
- 目的是对比不同低级先验如何影响`M`、`mask`和`fused_image`。
- 用户已验证语义模型对融合质量有帮助且可靠。
- 因此，下一步优化不应移除DeepLabv3，而应研究语义先验与低级结构先验的组合方式。

已验证项目：

- `lap`低级结构先验。
- `grad` / `sobel`边缘先验。
- `local_contrast`局部对比度先验。
- `multiscale_focus`多尺度焦点测度先验。
- 语义先验与低级结构先验的组合行为。

人工测试结论：

```text
运行目录：

最优低级先验：

最优语义/结构组合方式：

融合图像观察：

掩码观察：

先验M观察：

主要问题：

初步决策：

下一步讨论：
语义先验与低级结构先验的组合策略。
```


---

条目 003 - 语义与低级先验的组合模式

日期：2026-05-09

状态：用户已验证

设计对齐性：

- 本步骤遵循设计路线：在改变注意力、掩码解码器或损失前改进先验M。
- 默认行为保持`prior_semantic_mode=edge`，因此现有基线得以保留。
- 本步骤仅改变`SemanticPriorM`内部语义先验与低级结构先验的组合方式。
- 融合公式保持不变：`fused_image = mask * img1 + (1 - mask) * img2`。

优化目标：

添加四种语义/结构先验组合策略用于受控消融。

变更文件：

- `src/models/hybrid_fusion_net.py`
- `src/main.py`
- `docs/optimization_logger.md`

可用组合模式：

```text
edge
gate
weighted_sum
adaptive
```

组合公式：

```text
D = 归一化的低级焦点/结构差异
S_conf = 由avg(img1, img2)得出的DeepLabv3置信度
S_edge = S_conf梯度幅度的归一化值
```

```text
edge:
M = Normalize(D * (1 + lambda * S_edge)) ^ gamma
```

```text
gate:
M = Normalize(D * S_conf) ^ gamma
```

```text
weighted_sum:
M = Normalize(alpha * D + (1 - alpha) * S_edge) ^ gamma
```

```text
adaptive:
M = Normalize(D * (1 + lambda * S_edge) + mu * D * S_conf) ^ gamma
```

新CLI参数：

```text
--prior-semantic-mode edge|gate|weighted_sum|adaptive
--prior-semantic-alpha 0.7
--prior-semantic-mu 0.5
```

推荐消融顺序：

1. `edge`：当前默认基线。
2. `gate`：测试语义置信度是否能抑制低级响应中的噪声。
3. `weighted_sum`：测试语义边缘是否应独立贡献于M。
4. `adaptive`：测试语义边缘增强加语义置信度门控，同时保持D为核心。

建议命令：

```powershell
python src/main.py --experiment-name semantic_edge --prior-semantic-mode edge
python src/main.py --experiment-name semantic_gate --prior-semantic-mode gate
python src/main.py --experiment-name semantic_weighted_sum --prior-semantic-mode weighted_sum --prior-semantic-alpha 0.7
python src/main.py --experiment-name semantic_adaptive --prior-semantic-mode adaptive --prior-semantic-mu 0.5
```

人工测试结论：

```text
运行目录：

最优语义组合模式：

最优alpha：

最优mu：

融合图像观察：

掩码观察：

先验M观察：

主要问题：

初步决策：

下一步：
```

---

条目 004 - Swin注意力先验偏置模式

日期：2026-05-09

状态：用户已验证

设计对齐性：

- 本条目启动`plan_big.md`中的第二个优化方向：Swin注意力先验注入机制。
- 本步骤中先验图M生成保持不变。
- 解码器、损失、瓶颈交互和融合公式保持不变。
- 默认模式为`sum_log`，保留以前的实现作为基线。

优化目标：

使Swin窗口注意力中的logits级语义先验注入可配置。

变更文件：

- `src/models/swin2d_parts.py`
- `src/models/hybrid_fusion_net.py`
- `src/main.py`
- `docs/optimization_logger.md`

可用先验偏置模式：

```text
sum_log
sum
product
diff
hybrid
```

偏置公式：

```text
m_i, m_j = 同一窗口中两个token的先验值
sum_bias = 0.5 * (m_i + m_j)
```

```text
sum_log:
bias_ij = log(sum_bias + eps)
```

```text
sum:
bias_ij = sum_bias
```

```text
product:
bias_ij = m_i * m_j
```

```text
diff:
bias_ij = -abs(m_i - m_j)
```

```text
hybrid:
bias_ij = log(sum_bias + eps) + m_i * m_j - abs(m_i - m_j)
```

新CLI参数：

```text
--prior-bias-mode sum_log|sum|product|diff|hybrid
```

推荐消融顺序：

1. `sum_log`：当前基线。
2. `sum`：测试对数锐化是否必要。
3. `product`：强调两个token都具有高先验响应的对。
4. `diff`：鼓励对先验响应相似的token进行注意。
5. `hybrid`：结合当前对数锐化、高-高偏好和相似性偏好。

建议命令：

```powershell
python src/main.py --experiment-name bias_sum_log --prior-bias-mode sum_log
python src/main.py --experiment-name bias_sum --prior-bias-mode sum
python src/main.py --experiment-name bias_product --prior-bias-mode product
python src/main.py --experiment-name bias_diff --prior-bias-mode diff
python src/main.py --experiment-name bias_hybrid --prior-bias-mode hybrid
```

人工测试结论：

```text
运行目录：

最优prior_bias_mode：
hybrid和sum_log目前是最好的两个模式。

融合图像观察：

掩码观察：

先验M与掩码关系：

主要问题：

下一步：
在选择先验偏置模式后进行prior_beta消融。
```

---

条目 005 - Prior Beta消融计划

日期：2026-05-11

状态：用户已验证

设计对齐性：

- 本条目继续第二个优化方向：Swin注意力先验注入。
- 先验图M生成保持不变。
- 先验偏置形式在每次运行中固定。
- 仅`prior_beta`变化，因此消融变量受控。
- 解码器、损失、瓶颈交互和融合公式保持不变。

实验目标：

评估先验偏置应该以多强的强度影响Swin注意力logits。

当前候选偏置模式：

```text
sum_log
hybrid
```

待测试的Beta值：

```text
0
0.5
1.0
2.0
4.0
```

解释：

```text
prior_beta = 0:
M仍然生成，但不影响注意力logits。

prior_beta = 0.5:
弱先验注入。

prior_beta = 1.0:
当前默认基线。

prior_beta = 2.0:
更强的先验注入。

prior_beta = 4.0:
激进的先验注入；检查过度引导和伪影。
```

人工测试结论：

```text
运行目录：

最优prior_bias_mode：
sum_log和hybrid仍然是最强的候选。

最优prior_beta：
目前倾向使用0-1范围内的固定beta。

融合图像观察：

掩码观察：

先验M与掩码关系：

过度引导症状：
当beta增加超过1时，模型可能引入噪声或对先验突出区域的过度关注。

初步决策：
暂时使用固定的prior_beta。此阶段不启用可学习的beta。

下一步：
在Swin先验注入后讨论下一个优化方向。
```

---

条目 006 - 瓶颈真实交叉注意力基线

日期：2026-05-11

状态：用户已验证

设计对齐性：

- 本条目启动`plan_big.md`中的第三个优化方向：瓶颈交叉注意力结构升级。
- 默认模式仍为`pseudo`，保留以前的实现作为公平比较的对照。
- 新的`true_cross`模式从`s4_f1`和`s4_f2`显式构建token。
- 先验M生成、Swin先验偏置、解码器、损失和融合公式保持不变。

优化目标：

对比当前伪瓶颈交互与真实双分支交叉注意力。

变更文件：

- `src/models/hybrid_fusion_net.py`
- `src/main.py`
- `docs/optimization_logger.md`

可用模式：

```text
pseudo
true_cross
```

模式定义：

```text
pseudo:
cat4 = concat(s4_f1, s4_f2)
t1 = proj(cat4)
t2 = reverse(t1)
z = CrossAttentionFuse(t1, t2)
```

```text
true_cross:
t1 = proj1(s4_f1)
t2 = proj2(s4_f2)
z = CrossAttentionFuse(t1, t2)
```

新CLI参数：

```text
--bottleneck-attn-mode pseudo|true_cross
```

推荐测试：

保持所有先验设置固定为当前最优配置，然后对比：

```powershell
python src/main.py --experiment-name bottleneck_pseudo --bottleneck-attn-mode pseudo
python src/main.py --experiment-name bottleneck_true_cross --bottleneck-attn-mode true_cross
```

人工测试结论：

```text
运行目录：

最优bottleneck_attn_mode：
true_cross有效，应作为当前注意力交互基线。

融合图像观察：

掩码观察：

大区域一致性：

单源图像偏向：

伪影或不稳定性：

初步决策：

下一步：
在掩码决策图优化前插入注意力机制优化阶段。
```

---

条目 007 - 注意力机制优化计划

日期：2026-05-11

状态：已规划，条目008中开始首次实现

设计对齐性：

- 本条目插入在瓶颈真实交叉注意力验证之后，掩码决策图优化之前。
- 用户已验证真实交叉注意力有效。
- 下一步应在改变掩码损失、掩码解码器或最终融合规则之前，加强注意力模块和特征交互。
- 本阶段应保持先验M生成、先验偏置模式、prior_beta、损失和`fused_image = mask * img1 + (1 - mask) * img2`不变，除非后续消融明确针对它们。

优化目标：

改进注意力机制，使模型向掩码解码器发送更清晰、更具判别性的特征。

来自`plan_big.md`的待办项：

```text
1. 用ECA-Net风格的轻量级通道注意力替代过度简单的通道注意力。
2. 添加空间注意力。
3. 添加多尺度注意力以考虑不同感受野下的依赖关系。
4. 研究注意力模块的插入位置：
   - Stem / Stage1
   - Stage2-3
   - Stage4
   - Bottleneck
   - Decoder
5. 对比自注意力、交叉注意力和自到交叉混合注意力。
6. 将可变形注意力作为可选的后续工作，不是立即实现的第一步。
```

推荐步骤顺序：

```text
第A步：
使用已验证的true_cross瓶颈作为当前基线。

第B步：
仅添加ECA风格通道注意力。

第C步：
仅添加空间注意力。

第D步：
一起测试通道+空间注意力。

第E步：
仅在B-D清楚后再测试多尺度注意力/多窗口Swin。

第F步：
仅在选择了注意力基线后，才进入掩码决策图优化。
```

控制变量：

```text
prior_diff_mode：保持当前选定设置
prior_semantic_mode：保持当前选定设置
prior_bias_mode：保持当前选定设置，可能为sum_log或hybrid
prior_beta：保持在已验证的稳定范围内固定
bottleneck_attn_mode：true_cross
loss：不变
decoder：保持不变，除非当前步骤明确针对解码器注意力
融合公式：不变
```

人工测试结论：

```text
运行目录：

最优注意力升级：

最优插入位置：

融合图像观察：

掩码观察：

先验M与掩码关系：

计算/显存成本：

伪影或不稳定性：

初步决策：

下一步：
```

---

条目 008 - 阶段特征注意力消融模式

日期：2026-05-12

状态：已实现，等待用户实验

设计对齐性：

- 本条目执行第3.5阶段注意力机制优化的第一部分。
- 当前模型行为通过默认`feature_attn_mode=baseline`保留。
- 已验证的`true_cross`瓶颈可在测试这些模式时保持固定。
- 先验M生成、先验偏置模式、prior_beta、损失、解码器、掩码头和最终融合公式保持不变。
- 每个实验应仅改变特征注意力模式或插入阶段。

优化目标：

改进每个编码器阶段后的引导特征注意力，然后再进入掩码决策图优化。

变更文件：

- `src/models/hybrid_fusion_net.py`
- `src/main.py`
- `docs/optimization_logger.md`

新增模块：

```text
ECAChannelAttention：
ECA-Net风格的轻量级通道注意力。

SpatialAttentionModule：
CBAM风格的空间注意力，使用通道平均和最大值图。

MultiScaleSpatialAttention：
具有多个感受野的空间注意力：3x3、5x5和7x7。

StageAttentionEnhance：
保留原始SpatialEnhanceModule基线，然后可选地添加一个选定的注意力升级。
```

新CLI参数：

```text
--feature-attn-mode baseline|eca|spatial|eca_spatial|multiscale|eca_multiscale
--feature-attn-stages all|none|stage1|stage2|stage3|stage4|stage23
```

模式定义：

```text
baseline：
仅原始SpatialEnhanceModule。这是不变的控制版本。

eca：
原始SpatialEnhanceModule + ECA通道注意力。

spatial：
原始SpatialEnhanceModule + CBAM风格空间注意力。

eca_spatial：
原始SpatialEnhanceModule + ECA通道注意力 + CBAM风格空间注意力。

multiscale：
原始SpatialEnhanceModule + 多尺度空间注意力。

eca_multiscale：
原始SpatialEnhanceModule + ECA通道注意力 + 多尺度空间注意力。
```

推荐受控实验：

```powershell
python src/main.py --experiment-name attn_baseline_true_cross --bottleneck-attn-mode true_cross --feature-attn-mode baseline
python src/main.py --experiment-name attn_eca_all --bottleneck-attn-mode true_cross --feature-attn-mode eca --feature-attn-stages all
python src/main.py --experiment-name attn_spatial_all --bottleneck-attn-mode true_cross --feature-attn-mode spatial --feature-attn-stages all
python src/main.py --experiment-name attn_eca_spatial_all --bottleneck-attn-mode true_cross --feature-attn-mode eca_spatial --feature-attn-stages all
python src/main.py --experiment-name attn_multiscale_all --bottleneck-attn-mode true_cross --feature-attn-mode multiscale --feature-attn-stages all
python src/main.py --experiment-name attn_eca_multiscale_all --bottleneck-attn-mode true_cross --feature-attn-mode eca_multiscale --feature-attn-stages all
```

阶段位置消融：

在选择有前景的模式后，测试插入位置：

```powershell
python src/main.py --experiment-name attn_eca_stage1 --bottleneck-attn-mode true_cross --feature-attn-mode eca --feature-attn-stages stage1
python src/main.py --experiment-name attn_eca_stage23 --bottleneck-attn-mode true_cross --feature-attn-mode eca --feature-attn-stages stage23
python src/main.py --experiment-name attn_eca_stage4 --bottleneck-attn-mode true_cross --feature-attn-mode eca --feature-attn-stages stage4
```

人工测试结论：

```text
运行目录：

最优feature_attn_mode：

最优feature_attn_stages：

融合图像观察：

掩码观察：

先验M与掩码关系：

计算/显存成本：

伪影或不稳定性：

初步决策：

下一步：
```
---

Entry 009 - Per-Stage Feature Attention Config

Date: 2026-05-12

Status: user verified, 20-epoch comparison pending

Design Alignment:

- This entry continues Step 3.5 attention mechanism optimization.
- The previous `--feature-attn-mode` and `--feature-attn-stages` workflow remains valid for controlled single-mode ablations.
- The new `--feature-attn-config` parameter allows Stage1/2/3/4 to use different attention modules in one run.
- Prior M generation, Swin prior bias, bottleneck true_cross, loss, decoder, mask head, and final fusion formula remain unchanged.

New CLI Parameter:

```text
--feature-attn-config stage1:spatial,stage2:eca_spatial,stage3:eca_multiscale,stage4:eca
```

Rules:

```text
If --feature-attn-config is not set:
Use --feature-attn-mode + --feature-attn-stages.

If --feature-attn-config is set:
Use the per-stage config.
Unspecified stages default to baseline.

Available stages:
stage1, stage2, stage3, stage4

Available modes:
baseline, eca, spatial, eca_spatial, multiscale, eca_multiscale
```

Recommended First Mixed Experiment:

```powershell
python src/main.py --experiment-name attn_stage_mixed_v1 --bottleneck-attn-mode true_cross --feature-attn-config stage1:spatial,stage2:eca_spatial,stage3:eca_multiscale,stage4:eca
```

Accepted Candidate Experiment:

```powershell
python src/main.py --experiment-name attn_stage_optimal_v1 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca
```

Manual Test Conclusion:

```text
Run directories:
attn_stage_optimal_v1

feature_attn_config:
stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca

Fused-image observation:
There is a slight positive hint, but the improvement is not large under the 10-epoch setting.

Mask observation:

Comparison with single-mode attention:

Compute / memory cost:

Artifacts or instability:

Initial decision:
This mixed per-stage attention configuration is allowed as the current candidate version, but it is not yet accepted as a final improvement.

Next step:
Compare this configuration against the control version under 20 epochs.
```

---

Entry 010 - Per-Stage Attention 20-Epoch Comparison Plan

Date: 2026-05-13

Status: user tested, limited improvement

Design Alignment:

- This entry continues Step 3.5 attention mechanism optimization.
- The 10-epoch `attn_stage_optimal_v1` run shows a slight positive hint, but the gain is not strong enough to finalize.
- The next experiment compares the same attention configuration against the current control version at 20 epochs.
- Prior M generation, prior bias mode, prior_beta, bottleneck mode, loss, decoder, mask head, and fusion formula should remain fixed.

Comparison Target:

Check whether the per-stage mixed attention configuration becomes more clearly beneficial after longer training.

Candidate Configuration:

```text
bottleneck_attn_mode: true_cross
feature_attn_config: stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca
epochs: 20
```

Recommended Commands:

```powershell
python src/main.py --experiment-name attn_control_true_cross_e20 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 20 --bottleneck-attn-mode true_cross --feature-attn-mode baseline
python src/main.py --experiment-name attn_stage_optimal_v1_e20 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 20 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca
```

Manual Test Conclusion:

```text
Run directories:

Control result:

Mixed attention result:

Fused-image difference:

Mask difference:

Whether the slight 10-epoch hint becomes clearer:

Compute / memory cost:

Initial decision:

Next step:
```

---

Entry 011 - Mask Decision Prior Injection And Diagnostics

Date: 2026-05-13

Status: user tested, not accepted

Design Alignment:

- This entry starts Step 4: mask decision-map optimization.
- The default behavior remains unchanged with `mask_prior_mode=none`.
- This step does not change prior M generation, Swin prior bias, bottleneck attention, feature attention, loss, or the final fusion formula.
- The optimization only studies whether `M_full` should guide the mask decision head.
- The evaluator now saves mask/prior diagnostics so the next mask optimization can be based on visible and measurable mask behavior.

Optimization Target:

Improve mask decision quality by optionally injecting the prior map before `mask_head`.

Changed Files:

- `src/models/hybrid_fusion_net.py`
- `src/main.py`
- `src/engine/evaluator.py`
- `docs/optimization_logger.md`

New CLI Parameters:

```text
--mask-prior-mode none|concat|gate|concat_gate
--mask-prior-alpha 1.0
```

Mode Definitions:

```text
none:
Current baseline. M_full is not used by mask_head.

concat:
Concatenate M_full to the decoder feature before mask_head.
This lets mask_head learn how to use M_full without forcing a direction.

gate:
Use M_full to amplify decoder features before mask_head:
x = x * (1 + alpha * M_full)

concat_gate:
First gate decoder features with M_full, then concatenate M_full before mask_head.
This is the strongest prior-guided mask-decision mode in this entry.
```

New Diagnostic Outputs:

```text
samples/pair_xxx_mask_gray.png
samples/pair_xxx_prior.png
samples/mask_stats.csv
```

`mask_stats.csv` Fields:

```text
mask_mean
mask_std
mask_min
mask_max
mask_binary_score
mask_tv
prior_mean
prior_std
prior_mask_corr
```

Recommended Controlled Experiments:

Keep the current accepted attention/bottleneck settings fixed, then compare:

```powershell
python src/main.py --experiment-name mask_prior_none --bottleneck-attn-mode true_cross --mask-prior-mode none
python src/main.py --experiment-name mask_prior_concat --bottleneck-attn-mode true_cross --mask-prior-mode concat
python src/main.py --experiment-name mask_prior_gate --bottleneck-attn-mode true_cross --mask-prior-mode gate --mask-prior-alpha 1.0
python src/main.py --experiment-name mask_prior_concat_gate --bottleneck-attn-mode true_cross --mask-prior-mode concat_gate --mask-prior-alpha 1.0
```

Manual Test Conclusion:

```text
Run directories:

Best mask_prior_mode:
None. Directly linking M_full to the mask decision head is not suitable in the current model.

Best mask_prior_alpha:

Fused-image observation:

Mask boundary observation:

Mask gray / fragmentation observation:

Prior-mask correlation:
The current tests indicate that M should not be forced to build a direct relation with mask.

mask_stats.csv observation:

Artifacts or instability:

Initial decision:
Stop prioritizing mask_prior_mode and prior-mask alignment loss for now.
Keep M as an attention prior, but do not force final mask to align with M.

Next step:
Optimize mask decision quality from other plan directions:
first run mask bin / TV loss weight ablations, then consider decoder refinement or edge-aware mask loss if needed.
```

---

Entry 012 - Mask Bin And TV Weight Ablation Plan

Date: 2026-05-13

Status: planned, pending user experiments

Design Alignment:

- This entry continues Step 4: mask decision-map optimization.
- The previous mask-prior injection test indicates M_full is not suitable for direct mask-head guidance.
- This step follows `plan_big.md`: first tune existing mask bin and TV weights before adding decoder refinement or new edge-aware losses.
- No model structure is changed in this step.
- Prior M generation, Swin prior bias, bottleneck attention, feature attention, decoder, mask head, and fusion formula stay unchanged.

Optimization Target:

Find a better balance between mask decisiveness and mask spatial continuity.

Existing Loss Terms:

```text
L_mask_bin = mean(mask * (1 - mask))
L_mask_tv = mean(abs(mask_h_diff)) + mean(abs(mask_w_diff))
```

Interpretation:

```text
w_mask_bin higher:
Encourages mask to be closer to 0/1 and reduces gray average fusion.

w_mask_tv higher:
Encourages smoother mask and reduces fragments/noise.

w_mask_tv lower:
Allows sharper mask transitions, but may increase fragmentation.
```

Recommended Controlled Experiments:

Keep the current accepted structure fixed, then compare:

```powershell
python src/main.py --experiment-name mask_loss_base --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --mask-prior-mode none --w-mask-bin 0.05 --w-mask-tv 0.02
python src/main.py --experiment-name mask_loss_bin010_tv002 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --mask-prior-mode none --w-mask-bin 0.10 --w-mask-tv 0.02
python src/main.py --experiment-name mask_loss_bin005_tv001 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --mask-prior-mode none --w-mask-bin 0.05 --w-mask-tv 0.01
python src/main.py --experiment-name mask_loss_bin010_tv001 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --mask-prior-mode none --w-mask-bin 0.10 --w-mask-tv 0.01
python src/main.py --experiment-name mask_loss_bin005_tv005 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --mask-prior-mode none --w-mask-bin 0.05 --w-mask-tv 0.05
```

Manual Test Conclusion:

```text
Run directories:

Best w_mask_bin:

Best w_mask_tv:

Fused-image observation:

Mask gray / binary observation:

Mask fragmentation observation:

Mask boundary observation:

mask_stats.csv observation:

Initial decision:
Mask bin / TV weight tuning has limited improvement. It is not enough to solve the current mask decision-map problem.

Next step:
Implement mask_refine_mode without using M_full.
```

---

Entry 013 - Mask Refinement Before Mask Head

Date: 2026-05-13

Status: implemented, pending user experiments

Design Alignment:

- This entry continues Step 4: mask decision-map optimization.
- M_full direct mask guidance and mask bin / TV weight tuning both show limited usefulness.
- This step follows `plan_big.md`: if mask boundary remains weak, add decoder/mask-head refinement.
- This implementation does not use M_full and does not add prior-mask alignment.
- Prior M generation, Swin prior bias, bottleneck attention, feature attention, loss, and final fusion formula remain unchanged.

Optimization Target:

Improve mask boundary recovery and local decision stability by refining decoder features before `mask_head`.

Changed Files:

- `src/models/hybrid_fusion_net.py`
- `src/main.py`
- `docs/optimization_logger.md`

New CLI Parameters:

```text
--mask-refine-mode none|residual|edge
--mask-refine-alpha 1.0
```

Mode Definitions:

```text
none:
Current baseline. No extra refinement before mask_head.

residual:
Add a lightweight residual convolution refinement block before mask_head.
This tests whether mask_head needs stronger local feature processing.

edge:
Use a low-level focus-boundary hint from img1/img2 gradient-magnitude difference,
then apply residual refinement before mask_head.
This does not use M_full.
```

Recommended Controlled Experiments:

Keep current accepted structure fixed and keep `mask_prior_mode=none`:

```powershell
python src/main.py --experiment-name mask_refine_none --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --mask-prior-mode none --mask-refine-mode none
python src/main.py --experiment-name mask_refine_residual --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --mask-prior-mode none --mask-refine-mode residual
python src/main.py --experiment-name mask_refine_edge --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --mask-prior-mode none --mask-refine-mode edge --mask-refine-alpha 1.0
```

Alpha Ablation If Edge Is Promising:

```powershell
python src/main.py --experiment-name mask_refine_edge_a05 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --mask-prior-mode none --mask-refine-mode edge --mask-refine-alpha 0.5
python src/main.py --experiment-name mask_refine_edge_a15 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --mask-prior-mode none --mask-refine-mode edge --mask-refine-alpha 1.5
```

Manual Test Conclusion:

```text
Run directories:

Best mask_refine_mode:

Best mask_refine_alpha:

Fused-image observation:

Mask boundary observation:

Mask fragmentation observation:

mask_stats.csv observation:

Artifacts or instability:

Initial decision:

Next step:
```
