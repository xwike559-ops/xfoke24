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

Status: tested, not adopted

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
mask_refine_none / mask_refine_residual / mask_refine_edge

Best mask_refine_mode:
none

Best mask_refine_alpha:
N/A

Fused-image observation:
No useful improvement observed.

Mask boundary observation:
No useful improvement observed.

Mask fragmentation observation:
No useful improvement observed.

mask_stats.csv observation:

Artifacts or instability:

Initial decision:
This optimization strategy is not adopted. Lightweight residual mask refinement
and gradient-difference edge-guided mask refinement do not provide a meaningful
gain in the current model.

Next step:
Stop optimizing the mask decision map through direct pre-mask-head refinement.
Return to the remaining plan directions and prioritize changes that affect
feature interaction / decoder feature quality rather than forcing the mask head.
```

---

条目 014 - 聚焦边界感知解码器注意力 (BGDA)

日期：2026-05-18

状态：已实现，等待用户实验

设计对齐性：

- 本条目启动一个新的优化方向：聚焦/散焦边界伪影的边界感知注意力。
- 之前的掩膜头级别修复（条目 011 mask_prior_mode、条目 012 mask 损失调整、条目 013 mask_refine_mode）均显示改进有限。
- 本模块采用不同策略：在解码器内部进行多尺度边界感知特征精炼，而非在掩膜头处理。
- 边界先验 B = |∇img1 - ∇img2| 是纯低级梯度差异线索，独立于 M_full（已在条目 011 中证明对直接掩膜引导无效）。
- 先验 M 生成、Swin 先验偏置、瓶颈注意力、特征注意力、损失和融合公式保持不变。

优化目标：

通过在多个尺度上使解码器特征具有边界感知性，改进融合图像的聚焦/散焦边界质量。假设是：边界伪影产生是因为解码器特征缺乏显式的边界区域强调，在特征级（而非掩膜级）解决这个问题会更有效。

与失败条目的关键设计差异：

```
条目 013 (mask_refine edge):  在掩膜头前单点边界注入 -> 无效
条目 014 (BGDA):              在解码器内多尺度边界注意力 -> 待测试
```

变更文件：

- src/models/hybrid_fusion_net.py
- src/main.py
- docs/optimization_logger.md

新模块：BoundaryGuidedAttention

```
聚焦边界感知解码器注意力 (BGDA)

输入：  x (B,C,H,W) 解码器特征，boundary_map B (B,1,H,W)
输出：  x' (B,C,H,W) 边界增强特征

模式：
  spatial_only:
    1. gate = sigmoid(conv(x))           -- 可学习空间门
    2. b_gate = B * gate                 -- 边界先验 * 可学习门
    3. b_feat = dwconv(x) + pwconv(x)    -- 深度可分离边界增强
    4. x = x * (1 + alpha * b_gate) + beta * b_feat * b_gate

  channel_only:
    1. ch_attn = sigmoid(fc(pool(x)))    -- SE风格通道重标定
    2. x = x * ch_attn

  full:
    spatial_only + channel_only 组合
```

插入位置：

```
解码器流程（每个解码器块之后）：
  up3 -> dec3 -> [BGA @ 128x128]
  up2 -> dec2 -> [BGA @ 256x256]
  up1 -> dec1 -> [BGA @ 512x512]
  -> mask_refine -> mask_prior -> mask_head
```

新 CLI 参数：

```text
--boundary-attn-mode none|spatial_only|channel_only|full
--boundary-attn-alpha 1.0
--boundary-attn-beta 0.5
--boundary-attn-stages dec1,dec2,dec3|all|none|dec1,dec3 等
```

设计理由：

1. 多尺度：边界存在于不同尺度；在每个解码器级（128->256->512）处理可逐步捕捉边界线索。
2. 特征级（非掩膜级）：在掩膜头之前调制解码器特征，给掩膜头提供更好的边界感知输入，而非强制掩膜输出。
3. 门控调制（非加法）：x * (1 + alpha * gate) 保留原始特征同时增强边界区域，避免对非边界区域的破坏。
4. 独立于 M_full：使用纯梯度差异 |∇img1 - ∇img2|，直接突出聚焦边界，无需语义模型依赖。
5. 深度可分离增强卷积：轻量级局部边界特征提取，参数成本最少（每个解码器级约 5K）。

推荐的受控实验：

保持当前接受的结构固定（true_cross 瓶颈 + 阶段特征注意力），然后对比：

```powershell
# 基线（无边界注意力）
python src/main.py --experiment-name bga_none --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

# 在所有解码器级使用完整 BGDA
python src/main.py --experiment-name bga_full_all --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode full --boundary-attn-stages all

# 纯空间 BGDA
python src/main.py --experiment-name bga_spatial_all --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode spatial_only --boundary-attn-stages all

# 纯通道 BGDA
python src/main.py --experiment-name bga_channel_all --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode channel_only --boundary-attn-stages all
```

阶段位置消融（选择有前景模式后）：

```powershell
# 仅 dec1（全分辨率）
python src/main.py --experiment-name bga_full_dec1 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode full --boundary-attn-stages dec1

# dec2 + dec3（低分辨率）
python src/main.py --experiment-name bga_full_dec23 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode full --boundary-attn-stages dec2,dec3
```

Alpha/Beta 消融（选择模式+阶段后）：

```powershell
python src/main.py --experiment-name bga_full_a05 --boundary-attn-mode full --boundary-attn-alpha 0.5
python src/main.py --experiment-name bga_full_a20 --boundary-attn-mode full --boundary-attn-alpha 2.0
python src/main.py --experiment-name bga_full_b10 --boundary-attn-mode full --boundary-attn-beta 1.0
```

预期观察：

- spatial_only：应该锐化掩膜中的边界过渡，不影响非边界区域。门控机制确保边界先验仅在模型学到有用的地方起作用。
- channel_only：可能改进哪些特征通道最相关于边界，但空间精度较低。
- full：结合空间精度和通道级重标定；如果两个子模式都显示正向提示，是最佳候选。
- none：控制基线用于比较。

验证清单：

- 前向传播适用于每个 boundary_attn_mode。
- fused_image、mask、mask_logits 保持与之前相同的形状。
- 训练元数据记录 boundary_attn_mode、boundary_attn_alpha、boundary_attn_beta、boundary_attn_stages。
- 每次运行在 experiments/runs/ 下产生可比较的融合/掩码输出。
- 边界图 B 可与 M_full 一起可视化用于诊断对比。

人工测试结论：

```text
运行目录：

最优 boundary_attn_mode：
full

最优 boundary_attn_stages：

最优 boundary_attn_alpha：

最优 boundary_attn_beta：

融合图像观察：

掩膜边界观察：
full 模式能有效增加掩膜的边界精度。

掩膜碎片化/灰色区域观察：

边界图 B 与 M_full 对比：

伪影或不稳定性：

初步决策：
spatial_only 和 channel_only 两个模式效果不佳。
继续基于 full 模式进行阶段位置和参数消融。

下一步：
进行阶段位置消融（dec1 vs dec2,dec3 vs 组合）以及 alpha/beta 参数调优。
```


---

Entry 015 - Focus-Competition Guided Cross-Attention (FCGCA)

Date: 2026-05-18

Status: implemented, pending user experiments

Design Alignment:

- This entry upgrades the bottleneck cross-attention from blind summation (a12+a21) to focus-competition gated injection.
- The current true_cross mode does bidirectional cross-attention but simply sums a12 and a21 without considering which source image is more reliable at each spatial position.
- This module introduces focus-competition confidence that gates cross-complementary residuals: defocused-source contributions are suppressed, focused-source contributions are enhanced.
- Prior M generation, Swin prior bias, feature attention, boundary attention, loss, decoder, and fusion formula remain unchanged.

Optimization Target:

Prevent defocused-region features from contaminating the fused bottleneck representation through cross-attention. The key problem: in true_cross mode, a12 uses img2 features as V, but when img2 is defocused at position p, these features are unreliable - yet a12 is still added to the output. FCGCA suppresses a12 contribution at p by gating it with C2 (img2 focus confidence, which is low at p).

Core Mechanism (4-step pipeline):

Step 1 - Cross-Attention:
  a12 = MHA(q=t1, k=t2, v=t2)   # img1 queries img2
  a21 = MHA(q=t2, k=t1, v=t1)   # img2 queries img1

Step 2 - Cross-Complementary Residual:
  pure:   r12 = ResProj(a12 - t1)   # novel info img2 contributes
          r21 = ResProj(a21 - t2)   # novel info img1 contributes
  direct: r12 = ResProj(a12)        # full cross-attention output
          r21 = ResProj(a21)

Step 3 - Focus-Competition Confidence:
  energy:  C1 = ||t1|| / (||t1|| + ||t2||)
  learned: C1 = sigmoid(MLP(t1))           [DEFAULT]
  hybrid:  C1 = 0.5*energy + 0.5*learned
  C2 = 1 - C1

Step 4 - Selective Injection:
  z = (t1+t2)/2 + alpha * (C2 * r12 + C1 * r21)
  z = LN(z + FFN(z))

Interpretation: when img2 is defocused at position p, C2(p) ~ 0, so r12 (img2 contribution) is suppressed. When img1 is defocused, C1(p) ~ 0, so r21 (img1 contribution) is suppressed. The base (t1+t2)/2 keeps both branches self-features.

Changed Files:

- src/models/hybrid_fusion_net.py
- src/main.py
- docs/optimization_logger.md

New Module: FocusCompetitionCrossFuse

Located in bottleneck, replaces CrossAttentionFuse when bottleneck_attn_mode="focus_competition".

New CLI Parameters:

--bottleneck-attn-mode pseudo|true_cross|focus_competition
--focus-competition-mode energy|learned|hybrid  (default learned)
--focus-competition-alpha 1.0                     (gating strength)
--focus-competition-residual pure|direct          (default pure)

Design Rationale:

1. Why residual (r = a - t) instead of directly gating a?
   a12 includes t1 self-information (since q=t1). Gating a12 directly would scale both self and cross components together. The residual isolates the cross complement, making the gate semantics cleaner: "how much of img2 NOVEL information should we trust?"

2. Why learned scorer as default?
   Feature energy (||t||) is a reasonable focus proxy at stage4, but a learned scorer can adapt to dataset-specific focus patterns. hybrid mode provides a middle ground for ablation.

3. Why (t1+t2)/2 as base?
   Provides a stable self-feature baseline. The gated residuals are additive enhancements, not the primary representation.

Paper Narrative:

"The standard cross-attention fusion blindly aggregates bidirectional attention outputs without considering source reliability. In multi-focus fusion, when one image is defocused at a location, its feature tokens carry degraded information. We introduce a focus-competition confidence that is computed from the token features themselves via a lightweight learned scorer, and use it to gate the cross-complementary residuals. This ensures that only focused-source complementary information is injected into the fused bottleneck representation, preventing defocused contamination."

Bottleneck Mode Ablation Chain:

pseudo (flip-based, old baseline)
  -> true_cross (separate t1/t2, blind a12+a21)
    -> focus_competition (gated residual injection)

Recommended Controlled Experiments:

Keep all other settings fixed, compare the three bottleneck modes:

# Baseline A: pseudo cross-attention
python src/main.py --experiment-name bottleneck_pseudo --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode pseudo --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

# Baseline B: true_cross (current accepted baseline, blind a12+a21)
python src/main.py --experiment-name bottleneck_true_cross --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

# Experimental: focus_competition (learned scorer, pure residual)
python src/main.py --experiment-name bottleneck_fc_gca --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode learned --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

Focus Mode Ablation (after confirming focus_competition > true_cross):

python src/main.py --experiment-name fc_gca_energy --bottleneck-attn-mode focus_competition --focus-competition-mode energy --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none
python src/main.py --experiment-name fc_gca_learned --bottleneck-attn-mode focus_competition --focus-competition-mode learned --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none
python src/main.py --experiment-name fc_gca_hybrid --bottleneck-attn-mode focus_competition --focus-competition-mode hybrid --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

Residual Mode Ablation:

python src/main.py --experiment-name fc_gca_pure --bottleneck-attn-mode focus_competition --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none
python src/main.py --experiment-name fc_gca_direct --bottleneck-attn-mode focus_competition --focus-competition-residual direct --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

Alpha Ablation:

python src/main.py --experiment-name fc_gca_a05 --bottleneck-attn-mode focus_competition --focus-competition-alpha 0.5 --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none
python src/main.py --experiment-name fc_gca_a20 --bottleneck-attn-mode focus_competition --focus-competition-alpha 2.0 --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

Expected Observations:

- focus_competition vs true_cross: Should show reduced single-image bias in mask, more accurate region selection, and fewer defocused artifacts in fused images.
- learned vs energy: Learned scorer should adapt better to the specific dataset; energy provides a parameter-free baseline.
- pure vs direct: Pure residual should give cleaner gating semantics; direct may retain more information but with less interpretable gating.
- Alpha sweep: alpha=0 reduces to (t1+t2)/2 baseline; alpha too high may over-suppress valid cross-attention.

Validation Checklist:

- Forward pass works for all three bottleneck modes.
- FocusCompetitionCrossFuse maintains same input/output shapes as CrossAttentionFuse.
- Training metadata records focus_competition_mode, focus_competition_alpha, focus_competition_residual.
- Each run produces comparable fused/mask outputs.
- Focus confidence C1/C2 can be visualized for diagnostic purposes.

Manual Test Conclusion:

```text
Run directories:

Best bottleneck_attn_mode:

Best focus_competition_mode:

Best focus_competition_residual:

Best focus_competition_alpha:

Fused-image observation:

Mask observation (bias, fragmentation, boundary):

Focus confidence C1 visualization:

Comparison with true_cross baseline:

Artifacts or instability:

Initial decision:

Next step:
```


---
Entry 015-a — Learned Scorer Redesign (pairwise comparison fix)

Date: 2026-05-18

Status: implemented, pending re-test

Root Cause:

The original learned scorer only received t1 as input and derived C2 = 1 - C1,
without ever seeing t2. This made it a single-branch confidence estimator rather
than a two-branch focus-competition scorer. It learned to rate img1 feature
activity in isolation, not to compare which image is more focused at each position.

Fix:

Redesigned the scorer to take pairwise features as input:

  pairwise = [t1, t2, t1-t2, t1*t2]   (B, L, 4*dim)

  scorer architecture:
    Linear(4*dim -> dim/2) -> LN -> ReLU
    -> Linear(dim/2 -> dim/8) -> LN -> ReLU
    -> Linear(dim/8 -> 1)

This lets the scorer explicitly compare both branches at each spatial position.
The subtraction term (t1-t2) directly encodes per-position differences, and the
multiplication term (t1*t2) captures co-activation patterns.

The scorer is now shared between learned and hybrid modes. Energy mode remains
unchanged (parameter-free pairwise comparison via L2 norm ratio).

Also exposed self.last_focus_C1 at the model level for diagnostic visualisation
of the focus-competition confidence map.

Re-test commands (same as before, but with the fixed scorer):

python src/main.py --experiment-name bottleneck_fc_gca_v2 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode learned --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

python src/main.py --experiment-name fc_gca_hybrid_v2 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode hybrid --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none


---

Entry 015-b — FocusCompetitionCrossFuse v2: Source-Quality V-Gating Redesign

Date: 2026-05-19

Status: implemented, pending re-test

Iteration Summary (v1 → v2):

The v1 FocusCompetitionCrossFuse (Entry 015/015-a) used output-side zero-sum competition
gating (C1+C2=1, gate r12 by C2, gate r21 by C1).  User tests showed poor results.
Root-cause analysis identified three structural flaws:

Flaw 1 — Spatial misalignment between local gate and global attention:
  r12[p] = sum_q attn(p→q) * t2[q]   (aggregates ALL positions in t2)
  But gating used C2[p]               (only looks at position p)
  → A focused token at position q could contribute useful info to r12[p],
    yet C2[p] suppressed it because position p happened to be defocused.

Flaw 2 — Zero-sum competition constraint (C1+C2=1):
  Forces a "winner" at every position, which is physically incorrect for
  boundary zones (both partly focused) and textureless regions (neither).

Flaw 3 — Output-side gating (gate after attention aggregation):
  Defocused tokens' values already participated in the attention weighted sum
  before the gate tried to suppress them — "filtering after contamination."

v2 Redesign — Source-Quality V-Gating:

Core change: move gating from the OUTPUT side to the INPUT side of cross-attention,
and replace zero-sum pairwise competition with independent per-branch quality scoring.

Old pipeline (v1):
  1. a12 = MHA(q=t1, k=t2, v=t2)        ← unfiltered
  2. C1 = scorer(t1,t2), C2 = 1-C1      ← zero-sum competition
  3. z = (t1+t2)/2 + alpha*(C2*r12 + C1*r21)  ← output-side gate

New pipeline (v2):
  1. Q1 = quality(t1), Q2 = quality(t2)  ← independent, shared scorer
  2. V2' = t2 * Q2, V1' = t1 * Q1       ← INPUT-side gate on values
  3. a12 = MHA(q=t1, k=t2, v=V2')       ← attention on quality-filtered V
  4. z = (t1+t2)/2 + alpha*(r12 + r21)   ← no output gate needed

Key design changes:

| Aspect            | v1 (output-gate)              | v2 (source V-gate)               |
|-------------------|-------------------------------|----------------------------------|
| Gate location     | After attention (on r12/r21)  | Before attention (on V)          |
| Score type        | Pairwise competition (C1+C2=1)| Independent quality (Q1, Q2)     |
| Scorer input      | [t1,t2,t1-t2,t1*t2] (4*dim)  | t (single branch, dim)           |
| Scorer params     | ~100K (pairwise MLP)          | ~25K (per-branch MLP, shared)    |
| Gradient signal   | Through output gate only      | Through attention V directly      |
| Diagnostic output | last_focus_C1 (competition)   | last_quality_1, last_quality_2   |

Why V-gating solves the spatial alignment problem:

  In cross-attention, a source token at position q contributes to ALL query
  positions through its value v[q], weighted by attention scores.

  Output gate:  z[p] += C[p] * r[p]           ← local gate on globally-aggregated output
  Source V-gate: v'[q] = Q[q] * v[q]          ← quality-gate the source BEFORE aggregation

  If t2[q] is defocused (low quality), v'[q] ≈ 0 for ALL queries — globally consistent.
  If t2[q] is focused (high quality), v'[q] ≈ v[q] — full contribution to all queries.

Why independent quality beats zero-sum competition:

  Q1[p] and Q2[p] are computed independently by the SAME scorer.
  - Boundary zone:  Q1≈0.6, Q2≈0.5  → both contribute partially ✓
  - Background:     Q1≈0.1, Q2≈0.1  → both suppressed ✓
  - Clear img1 win: Q1≈0.9, Q2≈0.2  → natural asymmetry ✓

Changed Files:

- src/models/hybrid_fusion_net.py  (FocusCompetitionCrossFuse class rewritten)
- docs/optimization_logger.md       (this entry)

CLI Interface:

UNCHANGED — all existing commands work as before:
  --bottleneck-attn-mode focus_competition
  --focus-competition-mode energy|learned|hybrid
  --focus-competition-alpha 1.0
  --focus-competition-residual pure|direct

Re-test Commands:

# v2 energy (normalised L2 norm per sample, no learned params)
python src/main.py --experiment-name fc_v2_energy --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode energy --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

# v2 learned (MLP quality scorer, shared weights)
python src/main.py --experiment-name fc_v2_learned --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode learned --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

# v2 hybrid (energy + learned)
python src/main.py --experiment-name fc_v2_hybrid --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode hybrid --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

# Baseline comparison: true_cross (no gating)
python src/main.py --experiment-name bottleneck_true_cross --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none

Expected Improvements over v1:

- energy mode should provide a stable, parameter-free quality baseline (per-sample
  L2 norm normalisation gives consistent range across batches).
- learned mode's gradient now flows through attention V directly (stronger signal),
  and the single-branch scorer is lighter (25K vs 100K) with less overfitting risk.
- No more forced zero-sum → boundary zones should show smoother transitions.
- Q1/Q2 maps (via last_quality_1/2) can be visualised to verify that the scorer
  learns physically meaningful focus quality, not just feature activity.

Manual Test Conclusion:

```text
Run directories:

Best focus_mode (v2):

Q1/Q2 visualisation (does the scorer learn focus?):

Fused-image comparison (v2 vs true_cross):

Mask comparison (v2 vs true_cross):

Comparison with v1 (was v2 better than v1?):

Artifacts or instability:

Initial decision:

Next step:
```


---

Entry 016 — Phase A: Mask-Aligned Gradient Structural Fidelity Loss

Date: 2026-05-19

Status: implemented, pending user experiments

Design Alignment:

- This entry starts Step 5 (loss function optimisation) from plan_big.md.
- Previous loss-related work: Entry 012 (mask bin/TV weight tuning) showed limited improvement.
- This is Phase A of a three-phase loss optimisation plan.

Root-Cause Analysis:

The original ImprovedFusionLoss contained a logical contradiction:

  Model mechanism:   fused = M_model * img1 + (1-M_model) * img2
  SSIM supervision:  target = w_LoG * img1 + (1-w_LoG) * img2

When the learned mask M_model disagrees with the hand-crafted LoG-ratio weight
w_LoG, the SSIM loss pulls fused toward w_LoG's version, potentially overriding
the model's own decision.  The supervision source (LoG heuristic) and the fusion
mechanism (learned mask) are not logically aligned.

Phase A Fix — L_struct:

  L_struct = mean(M * |grad(fused) - grad(img1)| + (1-M) * |grad(fused) - grad(img2)|)

  where grad(.) is Sobel gradient magnitude averaged over RGB channels.

Gate semantics:
  M -> 1:  L_struct pushes grad(fused) toward grad(img1)  (consistent with mask)
  M -> 0:  L_struct pushes grad(fused) toward grad(img2)  (consistent with mask)
  M ~ 0.5: penalises grey-mask pixels where img1 and img2 differ structurally,
           providing image-weighted binarisation pressure strongest at focus boundaries.

  Since fused = M*img1 + (1-M)*img2:
    M=1:  |grad(fused) - grad(img1)| = 0  (perfect, no penalty)
    M=0:  |grad(fused) - grad(img2)| = 0  (perfect, no penalty)
    M=0.5: both terms contribute, weighted by |grad(img1) - grad(img2)|

Mathematical relationship to L_bin:
  L_struct simplifies to 2 * M*(1-M) * |grad(img1) - grad(img2)|,
  which is L_bin weighted by the structural difference between the two images.
  This means L_struct applies STRONGER binarisation pressure exactly where the
  images differ most — at focus boundaries — which is where decisive mask
  values matter most for Lytro's gradual defocus transitions.

Important: the OLD L_ssim is preserved and can be disabled via --w-ssim 0.
This allows clean ablation: w_struct vs w_ssim vs both.

Changed Files:

- src/losses/ImprovedFusionLoss.py  (added Sobel kernels, _grad_mag(), w_struct, loss_struct)
- src/engine/trainer.py              (updated unpacking: 5 -> 6 return values, added struct to tqdm)
- src/main.py                        (added --w-struct CLI arg, metadata)
- docs/optimization_logger.md        (this entry)

New CLI Parameter:

--w-struct 0.0  (Phase A mask-aligned gradient structural fidelity, default off)

Return signature change (BACKWARD INCOMPATIBLE — re-save checkpoints if needed):

  OLD: loss, l_detail, l_ssim, l_bin, l_tv = criterion(...)
  NEW: loss, l_detail, l_ssim, l_struct, l_bin, l_tv = criterion(...)

Phase A Experiment Commands:

# Baseline (current loss, w_struct=0, w_ssim=0.5)
python src/main.py --experiment-name loss_baseline --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-struct 0.0 --w-ssim 0.5

# Phase A only (replace SSIM with struct, w_struct=0.3, w_ssim=0)
python src/main.py --experiment-name loss_struct_only --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-struct 0.3 --w-ssim 0.0

# Phase A + SSIM (both active, w_struct=0.3, w_ssim=0.5)
python src/main.py --experiment-name loss_struct_ssim --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-struct 0.3 --w-ssim 0.5

# w_struct weight sweep (after confirming Phase A is beneficial)
python src/main.py --experiment-name loss_struct_w01 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-struct 0.1 --w-ssim 0.0
python src/main.py --experiment-name loss_struct_w05 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-struct 0.5 --w-ssim 0.0

Manual Test Conclusion:

```text
Run directories:

Best loss configuration:

Fused-image observation (struct vs baseline):

Mask observation (boundary sharpness, fragmentation):

L_struct training curve:

Comparison with old SSIM:

Initial decision:

Next step (Phase B or other):
```


---
Entry 016-a — Phase A Fix: Image-Derived Focus Target (tautology fix)

Date: 2026-05-19

Status: fixed, pending re-test

Root Cause:

  The original L_struct used M (model mask) in the structural target:

    L_struct = mean(M * |grad_f - grad_1| + (1-M) * |grad_f - grad_2|)

  Since fused = M*img1 + (1-M)*img2 by construction:

    M=0 => fused=img2 => grad_f=grad_2 => loss=0
    M=1 => fused=img1 => grad_f=grad_1 => loss=0
    M=any => fused = M*img1+(1-M)*img2
             grad(fused) = M*grad(img1) + (1-M)*grad(img2) + img1*grad(M) - img2*grad(M)
             This does NOT exactly equal M*grad(img1) + (1-M)*grad(img2) when M has spatial variation.

  However, the mask term |grad_f - grad_1| is weighted by M itself: when M -> 0 the
  penalty on |grad_f - grad_1| vanishes, and when M -> 1 the penalty on |grad_f - grad_2|
  vanishes.  The loss signal collapses as the mask becomes decisive, creating a
  self-weakening gradient that the model exploits by driving M to uniform 0 or 1.

Fix:

  Replace mask-weighted per-source fidelity with an image-derived focus-weighted target
  that is INDEPENDENT of the current mask M:

    w = |LoG(img1)| / (|LoG(img1)| + |LoG(img2)| + eps)   [reused from L_ssim / L_detail path]
    target_struct = w * img1 + (1-w) * img2
    L_struct = || grad(fused) - grad(target_struct) ||_1

  w is computed from fixed-kernel LoG responses (no learnable parameters), so
  target_struct is naturally detached from the mask.  The gradient flows:

    L_struct -> grad(fused) -> fused = M*img1 + (1-M)*img2 -> M

  pushing M toward producing fused images whose gradient structure matches the
  focus-weighted reference, without the self-weakening tautology.

Changed Files:

- src/losses/ImprovedFusionLoss.py  (L_struct formula + docstring)

CLI interface unchanged.  Re-run the same experiment commands.


---

Entry 016-b — Phase A Accepted Configuration

Date: 2026-05-19

Status: accepted, w_ssim=0.2 + w_struct=0.3 selected

The Phase A experiment found that replacing the old SSIM weight (0.5) with a
combination of reduced SSIM (0.2) and the new L_struct (0.3) improves results.

Accepted configuration:
  w_detail   = 2.0   (unchanged)
  w_ssim     = 0.2   (reduced from 0.5)
  w_struct   = 0.3   (new — Phase A image-derived focus-weighted gradient fidelity)
  w_mask_bin = 0.05  (unchanged)
  w_mask_tv  = 0.02  (unchanged)

Next: Phase B — Edge-Aware TV Loss.


---

Entry 021 — Single-Stage Training with Synchronized Data Augmentation

Date: 2026-05-21

Status: implemented, pending user experiments

Background:

  A two-stage training strategy (Stage 1: synthetic pretrain @ 256x256,
  Stage 2: Lytro finetune @ 512x512 with synthetic mix) was tested and
  found to degrade results compared to single-stage training.  The resolution
  switch and learning-rate discontinuity likely caused the model to forget
  features learned during pretraining.

  The two-stage code (--training-stage, --train-synth-dir, --synth-ratio,
  MixedDataset) has been fully rolled back from main.py.

New Strategy — Single-Stage Mixed Training:

  1. Physical dataset merge:
     dataset/train_mixed/ = train_synth (~175 pairs) + train_real_lytro (~20 pairs)
     Natural ratio ~9:1 (synthetic-dominated), consistent with user preference
     for synth_ratio=2.0.

  2. Synchronized data augmentation (NEW):
     The original MultiFocusDataset had NO augmentation — only resize + normalise.
     With only ~20 real Lytro pairs, the model saw the same 20 images every epoch.
     Added _augment_pair() with the critical constraint that BOTH images in a pair
     receive IDENTICAL random transforms to preserve focus-ground-truth.

     Augmentations applied (training only, val/test unchanged):
       - RandomHorizontalFlip  (p=0.5, same direction for both images)
       - RandomVerticalFlip    (p=0.3, same direction for both images)
       - RandomResizedCrop     (scale 0.8-1.0, SAME crop window for both images)
       - ColorJitter           (brightness/contrast 0.9-1.1, SAME params for both)

     Key implementation detail: torch.rand(1) is called ONCE per parameter,
     and the result is applied to both images.  This guarantees identical
     transforms without requiring batched transform wrappers.

  3. Training/validation separation:
     train_dataset = MultiFocusDataset(..., training=True)   -> augmentation ON
     val_dataset   = MultiFocusDataset(..., training=False)  -> resize only
     test_dataset  = MultiFocusDataset(..., training=False)  -> resize only

Changed Files:

- src/data/multifocus_dataset.py  (_augment_pair method, training flag)
- src/main.py                      (training=True for train_dataset)
- docs/optimization_logger.md      (this entry)

No new CLI parameters — augmentation is automatic when training=True.

Training Commands (single-stage with merged dataset + augmentation):

# Baseline (no BGDA, +augmentation)
python src/main.py --experiment-name single_baseline_aug --train-dir dataset/train_mixed --val-dir dataset/val_real_lytro --test-dir dataset/test_lytro_locked --img-size 512 --batch-size 4 --epochs 30 --lr 1e-4 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3

# BGDA + augmentation
python src/main.py --experiment-name single_bgda_aug --train-dir dataset/train_mixed --val-dir dataset/val_real_lytro --test-dir dataset/test_lytro_locked --img-size 512 --batch-size 4 --epochs 30 --lr 1e-4 --bottleneck-attn-mode true_cross --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode full --boundary-attn-stages all --w-ssim 0.5 --w-struct 0.3

Manual Test Conclusion:

```text
Run directories:

Augmentation vs no-augmentation (baseline comparison):

BGDA+augmentation vs baseline+augmentation:

Fused-image observation:

Mask observation:

Initial decision:

Next step:
```

---

Entry 022 — FocusCompetitionCrossFuse 深度分析与优化方向

Date: 2026-05-26

Status: 分析文档已创建, 等待讨论和用户决策

Design Alignment:

- 本条目聚焦于 plan_big.md 第三优化方向 (Bottleneck Cross-Attention) 的深度优化。
- 当前 FocusCompetitionCrossFuse v2 (Entry 015-b) 是已验证的 baseline。
- 本次分析不改变代码, 只输出优化方向供讨论。

已完成工作:

1. 完整阅读并总结了 FocusCompetitionCrossFuse v2 的四步流水线:
   Step 1: 独立 Source Quality (energy/learned/hybrid)
   Step 2: Input-Side V-Gating (V' = t * Q)
   Step 3: Quality-Gated Cross-Attention (MHA 在 gated V 上)
   Step 4: Residual Fusion (z = mean + α*sum(r))

2. 识别了五个潜在问题:
   - 问题一: Quality Scorer 过于简单 (单 token MLP, 无空间上下文, 无跨分支对比)
   - 问题二: V-Gating 的硬抑制 (Q→0 完全消除 token, 梯度消失风险)
   - 问题三: 单层交叉注意力的局限性 (无迭代精炼)
   - 问题四: 仅 bottleneck 有 cross-attention, 浅层仍是 concat-self-attention
   - 问题五: Quality Map 完全无监督, 可解释性不足

3. 调研了前沿论文并关联到当前模型:
   - PCAG (Zhang et al., 2024) — 双门控: pre-gating + contextual gate
   - DCAFusion (Fang et al., 2025) — 图像域质量权重 + 交叉注意力
   - MCGFusion (Yan et al., 2025) — 交叉门控融合
   - ATFusion (arXiv 2024) — 差异信息显式注入
   - DGFNet (2025) — 动态输入自适应融合权重

4. 提出了五个优化方向, 每个方向下有具体子方案 (详见分析文档):
   A. 上下文感知 Quality Scorer
   B. 软门控与温度调节
   C. 迭代/级联交叉注意力
   D. 多阶段质量引导
   E. Quality 监督与正则化

5. 制定了推荐实施路线:
   阶段一 (P0): A2 (跨分支对比) + B2 (残差门控) + E1 (弱监督)
   阶段二 (P1): C1 (迭代精炼) + A3 (卷积head) + B1 (可学习温度)
   阶段三 (P2): D1 + D2 + C3 (根据前两阶段结果决定)

详细分析文档:
  docs/focus_competition_optimization_analysis.md

人工测试结论:

```text
(待用户分析讨论后填写)
```

下一步:
等待用户审查分析文档, 讨论优化方向的可行性, 决定第一阶段实施的具体方案。

---

Entry 022-a — A2: Cross-Branch Contrastive Quality Scorer

Date: 2026-05-26

Status: 已实现, 等待用户实验

Design Alignment:

- 本条目是 FocusCompetitionCrossFuse P0 优化的第一步 (A2 方案)。
- 仅修改 quality scorer 的输入, 不改变门控逻辑、交叉注意力结构或融合公式。
- Energy 模式不受影响 (仍使用单分支 L2 norm)。
- CLI 接口不变 — 现有命令可直接使用。

Problem:

v2 的 quality scorer 对每个 token 独立评分:
  Q = sigmoid(MLP(t))
  MLP: Linear(dim→dim/4)→LN→ReLU→Linear(dim/4→dim/8)→LN→ReLU→Linear(dim/8→1)

这存在一个根本性问题: 要判断 "token p 在 img1 中是否比在 img2 中更可靠 (聚焦)", scorer 需要看到两个分支的特征差异。单分支输入 `t` 可以让 scorer 学到 "这个特征是否看起来像聚焦的", 但无法学到 "在当前位置, img1 是否比 img2 更聚焦"。

Fix — A2 Cross-Branch Contrastive Input:

将 scorer 输入从 `t` (dim) 扩展为 `[t, t - t_other]` (2*dim):

  Q1 = sigmoid(MLP([t1, t1 - t2]))     # img1 quality, with img2 as contrast
  Q2 = sigmoid(MLP([t2, t2 - t1]))     # img2 quality, with img1 as contrast
  MLP: Linear(2*dim→dim/4)→LN→ReLU→Linear(dim/4→dim/8)→LN→ReLU→Linear(dim/8→1)

Changed Files:

- src/models/hybrid_fusion_net.py  (FocusCompetitionCrossFuse class)
  - quality_scorer Linear: dim*1 → dim*2  (line 591)
  - _source_quality: 添加 t_other 参数, 拼接 [t, t-t_other] (line 621-652)
  - forward: Q1 = _source_quality(t1, t2), Q2 = _source_quality(t2, t1) (line 660-662)

Parameter Change:

  Old: ~10.4K  (192*48 + 48*24 + 24*1)
  New: ~19.6K  (384*48 + 48*24 + 24*1)
  Delta: +9.2K  (negligible)

Design Rationale:

1. Why [t, t-t_other] instead of [t1, t2] (v1's pairwise approach)?
   [t, t-t_other] preserves the v2 design of "scoring t FOR t's branch" —
   the scorer still answers "is t a quality source?" rather than v1's
   "which of t1 and t2 wins?".  t-t_other provides contextual contrast
   without reverting to zero-sum pairwising.

2. Why shared weights?
   Same as v2 — the scorer learns a universal "token quality with context"
   function. Q1 and Q2 are the SAME function applied to swapped inputs,
   which enforces symmetry by construction.

3. Why not also add t * t_other (element-wise product)?
   t-t_other is the most direct contrast signal.  Product could be added
   later (A2+) if ablation shows subtraction alone is insufficient.

Test Commands:

# v2 baseline (单分支 scorer, 用于对比)
python src/main.py --experiment-name fc_v2_learned --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode learned --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3

# A2 cross-branch contrastive (learned)
python src/main.py --experiment-name fc_a2_learned --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode learned --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3

# A2 cross-branch contrastive (hybrid)
python src/main.py --experiment-name fc_a2_hybrid --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode hybrid --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3

Expected Observations:

- A2 learned vs v2 learned: Quality maps (Q1/Q2) should show stronger
  spatial differentiation — clearer distinction between focused and
  defocused regions, especially at focus boundaries.
- The t-t_other term provides per-position branch comparison, so the
  scorer should better identify "img1 is more focused HERE" vs "img2
  is more focused HERE".
- If successful: mask should be more decisive, less gray areas at
  boundaries, fewer wrong-source selections.
- If no change: the scorer may be relying mostly on |t| (energy-like),
  and cross-branch contrast adds little — then try A2+ with t*t_other.

Manual Test Conclusion:

```text
Run directories:
fc_a2_learned

Q1/Q2 visualisation (stronger differentiation?):
边界处 quality 差异化增强, 同质区域 quality 退化。

Fused-image comparison (A2 vs v2):
聚焦边界处 mask 更明确 (边界伪影减少), 但聚焦区域内部更多误指向散焦源图像。

Mask comparison (A2 vs v2):
边界改善 + 内部退化 — 根因: 同质区域 t1≈t2, t-t_other≈0,
scorer 失去判别信号, 退化为接近随机。

Comparison with v2 learned baseline:
边界优于 v2, 内部不如 v2。需要修复同质区域兜底逻辑。

Initial decision:
A2 纯跨分支输入存在结构缺陷 — scorer 对差异信号过度依赖。
采用残差评分 (q_base + q_mod) 修复: 添加单分支 baseline 路径
在同质区域兜底, 跨分支调制在边界处增强。

Next step:
```
→ 实施 A2 修复: 残差评分 (Entry 022-b)

---

Entry 022-b — A2 Fix: Residual Scoring (q_base + q_mod)

Date: 2026-05-26

Status: 已实现, 等待重测

Design Alignment:

- 本条目修复 Entry 022-a 中发现的结构缺陷。
- 不改变 V-gating、交叉注意力结构或融合公式。
- CLI 接口不变。

Root Cause:

022-a 将 scorer 输入从 t (dim) 扩展为 [t, t - t_other] (2*dim),
但所有信息都塞进一个 MLP。问题出在:

1. 在聚焦同质区域内部, 散焦对平滑区域影响很小, stage4 特征 t1≈t2。
2. 此时 t-t_other ≈ 0, scorer 的跨分支信号消失。
3. 训练时 scorer 学会依赖差异信号做决策 — 该信号在边界处很强,
   但在同质区域内部几乎为零, 导致 scorer 退化。
4. 结果: 边界决策变好 (差异信号强), 内部误判 (差异信号缺失)。

Fix — Residual Scoring:

将评分分解为两条路径, 残差相加:

  q_base = Linear(dim → 1)(t)              ← 单分支 baseline, 永远可靠
  q_mod  = MLP(2*dim → 1)([t, t-t_other])  ← 跨分支调制, 边界增强
  Q = sigmoid(q_base + q_mod)

参数:
  quality_base:    Linear(192 → 1)    = 193 参数
  quality_scorer:  MLP(384→48→24→1)  ≈ 19.6K 参数
  总计: +193 vs 022-a

初始化策略:
  quality_scorer 最后一层 (Linear→1) 用零初始化。
  训练初 q_mod=0, 模型等价于 v2 单分支行为。
  随着训练进行, q_mod 逐步学会在边界处增强决策。

Changed Files:

- src/models/hybrid_fusion_net.py (FocusCompetitionCrossFuse class)
  - 新增 quality_base (Linear(dim, 1)) — line 592
  - quality_scorer 保留但最后层零初始化 — lines 606-607
  - _source_quality: q_base + q_mod 残差组合 — lines 653-664
  - else 分支新增 quality_base = None — line 609

Test Commands:

# A2 修复 (learned, 残差评分)
python src/main.py --experiment-name fc_a2b_learned --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode learned --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3

# A2 修复 (hybrid)
python src/main.py --experiment-name fc_a2b_hybrid --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode hybrid --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3

Expected Observations:

- 边界决策应与 022-a 持平或更好 (q_mod 在差异大时激活)。
- 同质区域内部应恢复 v2 水平 (q_base 兜底)。
- 整体 mask 应同时保持边界锐利和内部区域正确。

Manual Test Conclusion:

```text
Run directories:

Boundary quality (vs 022-a, vs v2):

Internal region accuracy (vs 022-a, vs v2):

Fused-image observation:

Mask observation:

Initial decision:
残差评分修复有效 — 同质区域判别恢复 v2 水平, 边界质量保持 022-a 提升。
A2 残差评分 (022-b) 接受为新的 Quality Scorer baseline。

Next step:
```
→ 实施 P0 第二步: B2 残差门控 (Entry 022-c)

---

Entry 022-c — B2: Residual Gating for V-Gating (Soft Gating)

Date: 2026-05-26

Status: 已实现, 等待用户实验

Design Alignment:

- 本条目是 FocusCompetitionCrossFuse P0 优化的第二步 (B2 方案)。
- 仅修改 V-gating 的硬度, 不改变 quality scorer 或交叉注意力结构。
- CLI 接口不变。

Root Cause:

v2 的 V-gating 使用硬门控:
  V' = t * Q,  Q ∈ [0,1]

当 Q → 0 (散焦 token), 该 token 被完全消除:
- 散焦区域的 token 仍然编码了全局上下文信息 (如光照、颜色)。
- 完全抑制意味着交叉注意力无法利用这些全局线索。
- Sigmoid 饱和区梯度消失: 一旦 scorer 输出 Q≈0, 梯度几乎为零,
  scorer 难以从 "过度抑制" 中恢复。
- 没有机制让模型在 "信任" 和 "拒绝" 之间平滑过渡。

Fix — Residual Gating (B2):

引入可学习残差比例 λ ∈ (0, 1):
  V' = t * (λ + (1-λ) * Q)

其中 λ = sigmoid(raw), raw 初始化为 -2.2 (λ ≈ 0.1)。

行为:
  Q = 1.0  → V' = t * (λ + (1-λ)*1.0) = t              ← 完整通过
  Q = 0.5  → V' = t * (λ + (1-λ)*0.5) = t * 0.55       ← 部分通过
  Q = 0.0  → V' = t * (λ + (1-λ)*0.0) = t * λ ≈ t*0.1  ← 保留 λ=10%

解释:
- λ 控制 "信任下限": 即使 scorer 认为 token 完全不靠谱, 仍有 λ
  比例的信息通过, 保证全局上下文不会完全丢失。
- 训练初 λ≈0.1, 接近硬门控行为但保留梯度逃生通道。
- 模型可以学习调整 λ: 增大 → 更软门控 (保守), 减小 → 更硬门控 (激进)。
- Sigmoid 参数化保证梯度平滑且 λ ∈ (0, 1)。

Parameter:
  self.residual_gate_raw (1 scalar): +1 参数
  Initialized to -2.2 (λ ≈ 0.1)

Changed Files:

- src/models/hybrid_fusion_net.py (FocusCompetitionCrossFuse class)
  - __init__: 新增 self.residual_gate_raw (line ~608)
  - forward Step 2: V = t * (λ + (1-λ)*Q) (line ~685)

Design Rationale:

1. 为何用 sigmoid 而非 clamp?
   Sigmoid 提供平滑梯度, 对 λ 的任何值都有非零梯度, 避免 clamp
   在边界处的梯度截断。

2. 为何 λ 初始化为 0.1 而非 0?
   训练初给 scorer 一个 "安全网" — 即使 scorer 输出错误, 梯度也能
   通过残差路径传回。随着 scorer 变好, λ 可以学得更小 (门控更硬)。

3. 为何 λ 共享 (不分 Q1/Q2)?
   λ 控制的是 "门控机制的硬度", 而非 "哪个分支更好"。
   这两个概念正交。分支判别由 Q1/Q2 独立完成。

Test Commands:

# B2 (learned, 残差门控 + A2 残差评分)
python src/main.py --experiment-name fc_b2_learned --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode learned --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3

# B2 (hybrid)
python src/main.py --experiment-name fc_b2_hybrid --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode hybrid --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3

Expected Observations:

- 训练应更稳定 (Q 不会过早饱和到 0/1)。
- 散焦区域 token 仍保留少量全局上下文, fused 图像颜色/光照更一致。
- 训练结束后查看 λ 的收敛值: 如果 λ → 0 (raw → -∞), 说明模型偏好硬门控;
  如果 λ 保持在 0.1-0.3, 说明软门控确实有持续价值。
- λ 收敛值可记录到实验元数据中。

Manual Test Conclusion:

```text
Run directories:

B2 测试效果不行 — 残差门控被拒绝。

失败原因分析:
  残差门控 V' = t*(λ+(1-λ)*Q) 强制保留 10% 的散焦 token 信息。
  如果 quality scorer 对某个 token 输出低 Q 是正确的 (该 token 确实散焦),
  强制保留 10% 反而是让散焦噪声污染交叉注意力。
  "防止过度抑制" 的前提是 scorer 可能出错, 但如果 scorer 的判断是对的,
  残差门控就是有害的。

关键洞察:
  B2 是"治标" — 修改门控机制来容忍 scorer 错误。
  应该"治本" — 直接提高 scorer 的准确性, 让它更少的出错。
  如果 scorer 足够准确, 硬门控反而是最优的。

Initial decision:
B2 方案拒绝。代码已回滚。转向 E1 方案: 弱监督 Quality 信号。

Next step:
```
→ 实施 E1: LoG-ratio 弱监督 Quality (Entry 022-d)

---

Entry 022-d — E1: Weak Supervision for Quality Scorer (LoG-Ratio Guidance)

Date: 2026-05-26

Status: 待实现, 等待用户确认方案

Design Alignment:

- 本条目是 FocusCompetitionCrossFuse P0 优化的第三步 (E1 方案)。
- B2 (残差门控) 被拒绝后, 方向从 "容忍 scorer 错误" 转向 "提高 scorer 精度"。
- 不改变 V-gating 机制 (维持 v2 硬门控) 或交叉注意力结构。

Problem:

Quality scorer 完全无监督, 仅通过 fusion loss 间接优化。这导致:
  - Scorer 可能学到"对 loss 有利的任意变换"而非"物理聚焦质量"。
  - 没有显式信号告诉 scorer 什么是好的 Q。
  - A2b 的跨分支对比改善了相对判断, 但没有给出绝对质量参考。

Fix — E1 Weak Supervision:

利用已有的 LoG ratio (在 SemanticPriorM 和 L_detail/L_ssim 中已计算)
作为 quality 的弱标签, 提供极低权重的方向引导:

  w_LoG = |LoG(img1)| / (|LoG(img1)| + |LoG(img2)| + eps)  ∈ [0,1]

  L_q = MSE(Q1, w_LoG) + MSE(Q2, (1 - w_LoG))

  Total:  fusion_loss + w_q * L_q

其中 w_q 默认很小 (如 0.01), 仅提供方向引导:
  - 在 Q1 应该高的地方 (img1 聚焦), w_LoG→1 提供了正向信号
  - 在 Q1 应该低的地方 (img1 散焦), w_LoG→0 提供了抑制信号

关键设计权衡:

  LoG ratio 作为弱标签的优缺点:
    + 无参, 可导, 已在代码中可用
    + 物理含义明确: 高 LoG 能量 ≈ 聚焦, 低 ≈ 散焦
    - 不完美: 纹理区域天然高 LoG, 平滑区域天然低 LoG
    - 作为"弱"标签 (w_q=0.01) 刚好: 够提供方向, 不够强行对齐

  为何 w_q 要这么小?
    如果 w_q 太大, scorer 退化为模仿 LoG ratio → 失去了学习超越
    LoG 的更好质量表示的能力。小权重提供先验引导而不取代学习。

Implementation:

1. FocusCompetitionCrossFuse: 存储非 detach 的 _q1_raw, _q2_raw (lines ~677-678)
2. HybridFusionNet.forward: 将 Q reshape 为 2D spatial map 并返回 (lines ~1179-1188)
3. ImprovedFusionLoss: 新增 w_q 参数, forward 接受 q1/q2, 复用 LoG ratio w 计算 L_q
   L_q = MSE(Q1, adaptive_avg_pool(w)) + MSE(Q2, 1 - adaptive_avg_pool(w))
4. trainer.py: 解包扩展为 5 (model) + 9 (loss) 个值, tqdm 增加 "q" 项
5. main.py: --w-q 参数 (default 0.0)

Changed Files:
- src/models/hybrid_fusion_net.py  (FocusCompetitionCrossFuse + HybridFusionNet)
- src/losses/ImprovedFusionLoss.py   (w_q + L_q computation)
- src/engine/trainer.py              (unpacking + tqdm)
- src/engine/evaluator.py            (unpacking fix)
- scripts/demo_custom_deeplab_fusion.py (unpacking fix)
- src/main.py                        (--w-q CLI + metadata)
- docs/optimization_logger.md        (this entry)

Key Design Decisions:

1. LoG ratio 复用: w = abs1/(abs1+abs2) 已在 L_detail/L_ssim 计算, 直接用
   adaptive_avg_pool2d 下采样到 Q 的空间尺寸 (64×64), 零额外计算开销。

2. Q 的非 detach 存储: _q1_raw/_q2_raw 保留梯度, 让 L_q 的梯度直接流回
   quality scorer (q_base + q_mod)。

3. 非 focus_competition 模式兼容: q1/q2 为 None 时 L_q=0, 不影响 pseudo
   和 true_cross 模式的训练。

Return Signature Change (BACKWARD INCOMPATIBLE):
  OLD: fused, mask, mask_logits = model(img1, img2)
  NEW: fused, mask, mask_logits, q1, q2 = model(img1, img2)
  All call sites updated (trainer, evaluator, demo, predictor already generic).

Test Commands:

# E1 weak supervision (w_q=0.01, learned)
python src/main.py --experiment-name fc_e1_learned --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode learned --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3 --w-q 0.01

# E1 weak supervision (w_q=0.01, hybrid)
python src/main.py --experiment-name fc_e1_hybrid --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode hybrid --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3 --w-q 0.01

# w_q weight sweep (optional)
python src/main.py --experiment-name fc_e1_wq002 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode learned --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3 --w-q 0.002
python src/main.py --experiment-name fc_e1_wq005 --train-dir dataset/train --val-dir dataset/val --test-dir dataset/test --img-size 512 --batch-size 2 --epochs 10 --bottleneck-attn-mode focus_competition --focus-competition-mode learned --focus-competition-alpha 1.0 --focus-competition-residual pure --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca --boundary-attn-mode none --w-ssim 0.5 --w-struct 0.3 --w-q 0.05

Expected Observations:

- L_q 应在训练过程中稳定下降, 表明 scorer 学习对齐 LoG ratio。
- Mask 在聚焦区域内部的错误选择应减少 (scorer 得到更明确的信号)。
- Q1/Q2 可视化应显示与 LoG ratio 更相似的模式, 但不完全相同
  (模型仍可通过 fusion loss 学习超越 LoG 的质量表示)。
- 如果 w_q 太大 (≥0.05), scorer 可能过度依赖 LoG, 失去学习
  更好表示的灵活性。

Manual Test Conclusion:

```text
Run directories:

E1 测试效果也不行 — 弱监督被拒绝。

失败原因分析:
  LoG ratio 作为弱标签存在根本性的信息不匹配:
  1. LoG ratio 是 2nd-order 导数响应比 (高频能量), 衡量的是"纹理锐度"。
  2. Q 需要衡量的是"该 token 作为交叉注意力 source 的可靠性"。
  3. 两者在概念上相关但不相等: 高 LoG 区域确实是聚焦的, 但低 LoG 区域
     可能是"聚焦的平滑区域" (如天空) 或"散焦区域"。
  4. 用 MSE(Q, w_LoG) 强制对齐会迫使 Q 将平滑的聚焦区域误判为散焦。

  更根本的问题: LoG ratio 是 pixel-level 信号, Q 是 stage4 token-level
  信号 (64×64, 每个 token 压缩了 8×8 的图像信息)。自适应平均池化
  只是空间降采样, 但语义鸿沟 (low-level vs high-level) 无法弥合。

关键洞察:
  弱监督的方向是对的, 但 LoG ratio 不是合适的弱标签。
  可行的替代路线:
  - 使用 stage4 特征本身的能量差异作为弱标签 (而非图像空间 LoG)
  - 使用 learnable prior (不依赖外部手工特征)
  - 或者干脆放弃 E 方向, 转投 C1 (迭代精炼交叉注意力)

Initial decision:
E1 (LoG-ratio 弱监督) 方案拒绝。代码已回滚。
P0 优化结果: A2b (残差评分) 接受, B2 (残差门控) 拒绝, E1 (弱监督) 拒绝。

Next step:
```
讨论下一步方向:
- 继续 P1 方向? (C1 迭代精炼 / B1 可学习温度 / A3 卷积 head)
- 还是从 C1 (迭代精炼) 开始?
