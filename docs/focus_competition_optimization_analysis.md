# FocusCompetitionCrossFuse (FCGCA) 模块深度分析与优化方向

日期: 2026-05-26

---

## 1. 当前实现总结

### 1.1 模块定位

FocusCompetitionCrossFuse (v2) 位于 bottleneck 位置（Stage4 之后，Decoder 之前），作用是将两条编码器分支（img1 分支 s4_f1, img2 分支 s4_f2）的 token 进行交叉注意力融合，输出融合后的 token 表示 z。

```
前向流程:
  s4_f1 (B,C,64,64)  ──proj1──> t1 (B,1024,192)
  s4_f2 (B,C,64,64)  ──proj2──> t2 (B,1024,192)
                                   │
                    ┌──────────────┴──────────────┐
                    │  FocusCompetitionCrossFuse   │
                    │         (v2)                 │
                    └──────────────┬──────────────┘
                                   │
                               z (B,1024,192)
                                   │
                          bottleneck_back -> Decoder
```

### 1.2 v2 核心设计 (Source-Quality V-Gating)

#### 四步流水线

```
Step 1: Source Quality (独立, 共享权重, 无零和)
  Q1 = quality(t1) ∈ [0,1]  (B, L, 1)
  Q2 = quality(t2) ∈ [0,1]  (B, L, 1)

Step 2: Input-Side V-Gating
  V2' = t2 * Q2     # 散焦 token → Q→0 → V'≈0, 全局一致抑制
  V1' = t1 * Q1     # 聚焦 token → Q→1 → V'≈V, 完整参与注意力

Step 3: Quality-Gated Cross-Attention
  a12 = MHA(q=t1, k=t2, v=V2')   # img1 查询质量过滤后的 img2
  a21 = MHA(q=t2, k=t1, v=V1')   # img2 查询质量过滤后的 img1

Step 4: Residual Fusion (无输出侧门控)
  r12 = ResProj(a12 - t1)        # cross-complementary residual
  r21 = ResProj(a21 - t2)
  z = (t1 + t2) / 2.0 + α * (r12 + r21)
  z = LN(z + FFN(z))
```

#### Quality Scorer 架构

```
focus_mode:
  "energy":   Q = normalize(||t||_2)              # 无参数
  "learned":  Q = sigmoid(MLP(t))                  # ~25K 参数, 共享权重
  "hybrid":   Q = 0.5*energy + 0.5*learned

MLP: Linear(dim→dim/4) → LN → ReLU
   → Linear(dim/4→dim/8) → LN → ReLU
   → Linear(dim/8→1)
```

### 1.3 与经典 CrossAttentionFuse 的关键区别

| 维度 | CrossAttentionFuse | FocusCompetitionCrossFuse v2 |
|------|-------------------|------------------------------|
| Value 来源 | 原始 t1, t2 (未过滤) | V1' = t1*Q1, V2' = t2*Q2 |
| 输出融合 | a12 + a21 直接相加 | (t1+t2)/2 + α*(r12+r21) |
| 残差形式 | 无 | pure: r=a-t 或 direct: r=a |
| 门控位置 | 无门控 | Input-side (V上) |
| Quality评分 | 无 | 独立, 共享, 无零和约束 |

---

## 2. v2 设计的已有优势

1. **全局一致性**: V-gating 在 source token 级别抑制, 对所有 query 一致, 解决了 v1 的 "局部门控 vs 全局注意力" 空间不匹配。

2. **无零和约束**: 两个 branch 的 quality 独立计算, 边界区域两个都可以部分贡献, 纹理区域两个都可以被抑制。

3. **梯度路径直接**: 质量评分器的梯度通过注意力 value 直接传递, 比输出侧门控信号更强。

4. **参数高效**: 共享的 quality_scorer 仅约 25K 参数, 是 v1 pairwise scorer (~100K) 的 1/4。

---

## 3. 当前设计的潜在问题与优化空间

### 3.1 问题一: Quality Scorer 过于简单

**现状**: 3层 MLP (dim→dim/4→dim/8→1), 对每个 token 独立评分。

**问题**:
- Token quality 是**局部**概念（该位置的特征是否来自聚焦区域），但当前 scorer 只看单个 token 的 embedding，缺少**空间上下文**。
- 在特征空间均匀的纹理区域, token 的 L2 norm 或 MLP 输出可能无法可靠区分聚焦/散焦。
- scorer 没有利用 img1 和 img2 token 之间的**对比信息**（v1 有 pairwise 输入, v2 完全去掉了）。

**优化方向 A — 上下文感知 Quality Scorer**:

```
方案 A1: 局部窗口上下文
  Q[t] = scorer( t[t], mean(t[neighbors_of_t]) )
  在计算 Q[t] 时加入其空间邻域的平均特征, 让 scorer 感知局部对比度。

方案 A2: 跨分支对比残差
  Q1 = scorer( t1, t1 - t2 )    # scorer 看到两分支的差异
  Q2 = scorer( t2, t2 - t1 )
  保留 v2 的独立评分, 但输入中加入跨分支残差, 让 scorer 感知 "谁更聚焦"。

方案 A3: 小卷积 Quality Head
  将 token 序列 reshape 回 2D → 3×3 Conv → MLP → sigmoid
  利用空间局部性, 比纯 MLP 更适用于图像特征。
```

### 3.2 问题二: V-Gating 的 "硬抑制" 特性

**现状**: V2' = t2 * Q2, Q2 ∈ [0,1] 由 sigmoid 输出。

**问题**:
- Q→0 时, token 被完全消除, 即使是部分散焦区域的 token 也可能包含有用信息。
- Sigmoid 的饱和区会导致梯度消失, 使 scorer 难以从 "过度抑制" 中恢复。
- 没有机制让模型在 "完全信任" 和 "完全拒绝" 之间平滑过渡。

**优化方向 B — 软门控与温度调节**:

```
方案 B1: 可学习温度
  Q = sigmoid(raw / τ), τ 可学习
  较小的 τ → 更接近 hard gate; 较大的 τ → 更 soft
  模型可以根据训练阶段自适应调节门控硬度。

方案 B2: 残差门控 (Residual Gating)
  V2' = t2 * (λ + (1-λ)*Q2), λ ∈ [0,1] 可学习
  保证即使 Q2=0, token 仍有 λ 比例的信息通过。
  类似 "skip connection" 在门控中的思想。

方案 B3: 熵正则化
  L_entropy = -mean(Q*log(Q) + (1-Q)*log(1-Q))
  鼓励 Q 接近 0/1 (更确定性), 但通过权重控制强度。
```

### 3.3 问题三: 单层交叉注意力的局限性

**现状**: 单次 MHA + FFN, 直接从 t1/t2 到 z。

**问题**:
- 一次交叉注意力可能不足以充分交换信息, 尤其是当 V 被 Q 大幅修改后。
- 没有迭代精炼机制: 第一轮的融合结果 z 不能回溯修正 Q1/Q2。
- FFN 是标准的 2 层 MLP, 没有利用融合特有的归纳偏置。

**优化方向 C — 迭代/级联交叉注意力**:

```
方案 C1: 迭代精炼 (Iterative Refinement)
  第 1 轮: z0 = FCGCA(t1, t2)
  第 2 轮: z1 = FCGCA(z0, z0)  # self-attention 精炼
  或:     z1 = FCGCA(t1, t2, init_quality_from=z0)

方案 C2: 双阶段 "粗糙→精细"
  Stage 1: 在低分辨率 (如 32×32) 做全局交叉注意力, 获得粗粒度 quality
  Stage 2: 在高分辨率 (64×64) 用 Stage1 的 quality 作为先验做精细交叉注意力

方案 C3: 多尺度交叉注意力
  并行地在 64×64 和 32×32 (stride=2 avgpool) 做交叉注意力
  quality map 由多尺度特征共同决定
```

### 3.4 问题四: 前融合 (Pre-Fusion) 与后融合 (Post-Fusion) 的空间

**现状**: 所有操作都发生在 bottleneck (最深层, 64×64, 192 维), 然后直接送入 decoder。

**问题**:
- 交叉注意力只在最深层做一次, 浅层特征 (s1_f1/s2_f1 等) 之间没有直接的跨图像交互。
- 当前的 PatchTokenMixer (tr1-tr4) 是对 concat(f1, f2) 做 **self-attention**, 不是真正的 cross-attention。
- 缺乏从深到浅的 quality 信息回流。

**优化方向 D — 多阶段质量引导交叉注意力**:

```
方案 D1: 深层 quality 引导浅层交叉注意力
  bottleneck 产生的 Q1/Q2 (64×64) 上采样后用于引导 Stage3 的交叉注意力
  形成从上到下的 quality-aware 特征交互链。

方案 D2: 逐阶段交叉注意力替代 concat-self-attention
  Stage1-4 的 PatchTokenMixer 升级为轻量级 FocusCompetitionCrossFuse
  每个阶段都做 quality-gated cross-attention, 而非 concat 后 self-attention。
  成本和收益需要仔细权衡。

方案 D3: 浅层交叉 + 深层门控的混合架构
  浅层 (Stage1-2): 使用更轻量的交叉注意力 (如单头, 低维)
  深层 (Stage3-4): 使用完整的 FocusCompetitionCrossFuse
  仅 bottleneck 使用 quality gating (避免浅层 quality 不可靠的问题)
```

### 3.5 问题五: Quality Map 的可解释性与监督

**现状**: Q1/Q2 完全无监督, 仅通过 fusion loss 间接优化。

**问题**:
- Q1/Q2 是否学到了 "聚焦质量" 的语义, 还是仅仅学到了对 loss 有利的任意变换?
- 缺少直接证据证明 quality gating 在做正确的事。
- 如果 scorer 退化 (如所有 Q≈0.5), 模型退化为简单的平均融合, 但对 loss 影响可能不大。

**优化方向 E — Quality 监督与正则化**:

```
方案 E1: 弱监督 Quality 信号
  使用 LoG/梯度差异 (已有, 在 SemanticPriorM 中) 作为 quality 的弱标签:
    L_q_supervise = MSE(Q1, w_LoG) + MSE(Q2, 1-w_LoG)
  权重很低 (如 0.01), 只提供方向引导, 不强制对齐。

方案 E2: Quality 对比正则化
  L_q_contrast = -mean( (Q1 - Q2)^2 )    # 鼓励两个 quality map 有区分性
  或: L_q_var = -mean( |Q - 0.5| )       # 鼓励 quality 远离 0.5

方案 E3: Quality-Mask 一致性 (间接)
  观察 Q1/Q2 与最终 mask 的一致性, 但不直接加 loss。
  在验证时输出 quality_map 的可视化用于诊断。
```

---

## 4. 前沿论文关联

### 4.1 PCAG (Zhang et al., Neural Networks 2024)
- **核心思想**: 双门控 — Pre-gating (交叉注意力前) + Contextual Attention Gate (交叉注意力后)
- **与我们的关联**: 当前 v2 仅在 V 上做 pre-gating, PCAG 的思路暗示可以在 attention 后增加一个 **上下文门控** 来降低 attention 引入的不确定性。
- **可借鉴点**: 在 Step 4 (残差之后, FFN 之前) 加入轻量上下文门控模块。

### 4.2 DCAFusion (Fang et al., Information Sciences 2025)
- **核心思想**: Swin Transformer + Dual Cross-Attention + 动态质量权重 (来自梯度和亮度)
- **与我们的关联**: 同样使用 Swin 架构和交叉注意力, DCAFusion 的质量权重来自**图像域**（梯度和亮度）, 而我们的来自**特征域**（token embedding）。
- **可借鉴点**: 将图像域的梯度/对比度信息作为 quality scorer 的额外输入, 融合图像域和特征域的质量估计。

### 4.3 MCGFusion (Yan et al., ICIC 2025)
- **核心思想**: Cross Gated Fusion Module — 交叉特征交互后进行自适应门控融合
- **与我们的关联**: 与我们的 "V-gating + cross-attention" 方向一致, 但 MCGFusion 的门控在**交叉注意力之后**做融合选择, 我们在**之前**做 source 过滤。
- **可借鉴点**: 两种门控可能是互补的: pre-attention V-gating (过滤噪声) + post-attention fusion gating (选择有用信息)。

### 4.4 ATFusion (arXiv 2024)
- **核心思想**: Discrepancy Information Injection Module (DIIM) — 显式注入差异信息
- **与我们的关联**: 我们的 r = a - t 隐含地编码了差异信息, 但 DIIM 显式地将差异作为一个独立的信息流注入。
- **可借鉴点**: 在交叉注意力中显式建模 t1-t2 作为 "差异信息通道", 而不是仅依赖残差计算。

### 4.5 动态门控融合 (DGFNet, 2025)
- **核心思想**: 学习 "依赖于输入的" 融合权重, 而非固定或启发式权重
- **与我们的关联**: 当前 focus_alpha 是固定超参数, 可以考虑让它变为输入自适应的。

---

## 5. 优化方向优先级

### P0 — 最优先 (预期收益最大, 风险最小)

| # | 方向 | 描述 | 预期收益 |
|---|------|------|----------|
| A2 | 跨分支对比 Quality | scorer 输入加入 t1-t2, 保留独立评分 | 改善 quality 估计精度 |
| B2 | 残差门控 | V' = t * (λ + (1-λ)*Q), 防止过度抑制 | 提升训练稳定性 |
| E1 | 弱监督 Quality 信号 | 用 LoG ratio 提供 quality 弱标签 | 引导 scorer 学习正确语义 |

### P1 — 次优先 (预期收益中等, 或需要更多实验验证)

| # | 方向 | 描述 | 预期收益 |
|---|------|------|----------|
| C1 | 迭代精炼 | 两轮交叉注意力, 第二轮用第一轮输出精炼 | 更充分的特征交互 |
| A3 | 卷积 Quality Head | 用 3×3 Conv 替代纯 MLP | 利用空间上下文 |
| B1 | 可学习温度 | Q = sigmoid(raw/τ), τ 可学习 | 自适应门控硬度 |

### P2 — 探索性 (有趣但风险较高或成本较大)

| # | 方向 | 描述 | 预期收益 |
|---|------|------|----------|
| D1 | 深层 quality 引导浅层 | bottleneck Q 引导浅层交叉注意力 | 自上而下 quality-aware 特征链 |
| D2 | 逐阶段交叉注意力 | 每个 Stage 都升级为 cross-attention | 更强的跨图像交互 |
| C3 | 多尺度交叉注意力 | 并行 64×64 和 32×32 交叉注意力 | 多尺度 quality 估计 |
| C2 | 双阶段粗糙→精细 | 低分辨率全局 + 高分辨率精细 | 类似 cascade 检测 |

---

## 6. 推荐实施路线

### 阶段一: Quality Scorer 增强 (P0)

1. **A2 跨分支对比输入**: 修改 `_source_quality` 使其接收 `(t, t_other)` → MLP 输入变为 `[t, t - t_other]` (2*dim)。
2. **B2 残差门控**: 在 V-gating 中加入可学习 λ (初始化为 0.1, 允许小比例原始信息通过)。
3. **E1 弱监督信号**: 在 loss 中可选加入 L_q (默认权重 0, 可通过 CLI 开启)。

### 阶段二: 交叉注意力结构增强 (P1)

4. **C1 迭代精炼**: 将当前单次 FCGCA 包装为 2 次迭代 (共享权重或不共享)。
5. **B1 可学习温度**: 在 sigmoid 中引入可学习 temperature。

### 阶段三: 架构级别优化 (P2, 根据前两阶段结果决定)

6. 如果阶段一二收益显著, 考虑将 quality-gated cross-attention 扩展到浅层。
7. 如果收益有限, 回退到当前 v2 作为最终版本, 聚焦其他模块。

---

## 7. 实验设计原则

1. **单变量对比**: 每次只改一个组件, 对比 v2 baseline。
2. **保留 CLI 兼容**: 新参数通过 `--fc-quality-*` 前缀添加, 默认值保持当前行为。
3. **Quality Map 可视化**: 每次实验输出 Q1/Q2 热力图, 判断 scorer 是否学习到物理上有意义的聚焦质量。
4. **固定其他模块**: 特征注意力、BGDA、损失权重等保持当前最优配置不变。

---

## 8. 与论文叙事的关联

当前 v2 的论文表达核心:
> "Source-quality-gated cross-attention prevents defocused tokens from contributing to the fused representation. Independent per-branch quality scoring avoids the zero-sum constraint that is physically incorrect for boundary zones."

如果 P0 优化 (A2 + B2) 成功, 论文中可增加:
> "The quality scorer leverages cross-branch contrastive features (t1 - t2) to make comparative focus assessments. A residual gating mechanism (V' = t * (λ + (1-λ)Q)) prevents complete token suppression, ensuring training stability and smooth quality transitions at focus boundaries."

如果 P1 优化 (C1 迭代精炼) 成功:
> "A lightweight iterative refinement mechanism allows the cross-attention to revisit and correct its initial quality estimates, producing more reliable fused representations with minimal additional parameters."
