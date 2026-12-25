# P0 优化实现说明

## 📌 实现内容

已完成对 `add_blur.py` 的 P0 级改进（多种模糊核 + 多尺度模糊）。

## 🔄 核心改变

### 1. **新增三种模糊核生成函数**

#### `create_disk_kernel(radius, sigma)`
- **用途**：模拟真实相机光圈缺焦（circular aperture）
- **优势**：比 Gaussian blur 更逼近真实光学DOF
- **原理**：圆形孔径 + 边缘高斯渐变，模拟真实焦外像
- **应用**：拍照系统中最常见的模糊形式

#### `create_motion_kernel(size, angle, intensity)`
- **用途**：模拟相机抖动或主体运动模糊
- **优势**：增加训练多样性，让模型学习到动态模糊特征
- **原理**：沿指定方向的线性模糊核（可旋转）
- **应用**：低光/快速拍摄场景

#### `create_multiscale_blur_kernel(base_size, num_scales=3)`
- **用途**：生成多尺度高斯金字塔（逐步加强的模糊）
- **优势**：模拟真实 DOF 从清晰 → 半焦点 → 完全失焦的渐变过程
- **原理**：堆叠 3 层不同 sigma 的高斯核，权重递进
- **应用**：更逼近真实焦点过渡

### 2. **增强 `apply_blur_on_mask()` 函数**

**新参数**：
```python
blur_type: str = "gaussian"   # "gaussian" | "disk" | "motion" | "multiscale"
rng: np.random.Generator = None  # 用于motion blur的随机角度
```

**处理流程**：
```
输入图像 → [选择blur类型] → 生成对应模糊核 → 应用到mask区域 
→ 软边界过渡（feather） → 输出
```

**关键特性**：
- 四种模糊方式随机选择
- 每张图的 A/B 可使用不同的模糊类型
- 软边界过渡保持不变（GaussianBlur on alpha）

### 3. **主函数随机策略**

```python
blur_types = ["gaussian", "disk", "motion", "multiscale"]
blur_type_a = rng.choice(blur_types, p=[0.4, 0.3, 0.15, 0.15])
blur_type_b = rng.choice(blur_types, p=[0.4, 0.3, 0.15, 0.15])
```

**概率分布**：
- **Gaussian**: 40% - 最稳定，基础
- **Disk**: 30% - 真实光圈缺焦
- **Motion**: 15% - 动态模糊
- **Multiscale**: 15% - 复杂DOF过渡

这样生成的数据更多样化，模型学到不同焦点形式。

## ✨ 对模型的预期改进

| 方面 | 之前 | 之后 | 预期效果 |
|------|------|------|---------|
| **梯度多样性** | 单一 Gaussian | 4种不同特性 | 模型不会过度拟合单一梯度模式 |
| **焦点边界** | 硬切边界 | 自然渐变 | 生成的mask边界更平滑，Lytro上伪影少 |
| **失焦模拟** | 单调 | 多样 | 学到更丰富的焦点表现形式 |
| **Laplacian响应** | 规律性强 | 随机性高 | 对真实数据泛化更好 |

## 🚀 使用方式

基本用法保持不变：
```bash
python add_blur.py \
  --input_dir E:\train2017_part2 \
  --output_dir E:\train2017_part2\output \
  --blur_ksize 31 \
  --sigma 8.0
```

自动会：
1. 随机生成互补焦点区域（maskA, maskB）
2. 为 A 随机选择模糊类型（概率分布）
3. 为 B 随机选择不同的模糊类型
4. 生成 `pair*/A.jpg` 和 `pair*/B.jpg`

## 📊 生成数据示例分布

处理 100 张图像后，期望得到约：
- 40 对：两个都是 Gaussian
- 30 对：至少一个 Disk blur
- 15 对：至少一个 Motion blur  
- 15 对：至少一个 Multiscale blur

实际会有交叉，所以多样性远高于此。

## 🔧 后续可选优化 (P1/P2)

虽然 P0 已经很强，但还可以进一步优化：

1. **P1 - 焦点梯度 mask**
   - 将二元 mask 改为连续梯度（用 `cv2.distanceTransform`）
   - 内部清晰，边界渐进失焦
   - 需要修改 `build_masks()` 函数

2. **P1 - HSV 纹理扰动**
   - 在焦点区域加入轻微噪声、色彩漂移
   - 增强真实感和数据多样性

3. **P2 - Poisson blending**
   - 更自然的边界融合
   - 避免出现 halo 伪影

## 📝 代码组织

新增函数位置：
- `create_disk_kernel()` - 第70-90行
- `create_motion_kernel()` - 第93-115行  
- `create_multiscale_blur_kernel()` - 第118-130行
- 修改 `apply_blur_on_mask()` - 第245-305行
- 修改 main 中调用 - 第498-502行

## ✅ 验证清单

- [x] 多种 blur kernel 实现
- [x] apply_blur_on_mask 支持 blur_type 参数
- [x] 多尺度模糊实现
- [x] 主函数中随机选择blur类型
- [x] 软边界过渡保持
- [ ] 运行测试验证生成效果
- [ ] 可视化对比旧版与新版输出

---

**建议下一步**：运行脚本在小数据集上测试，视觉对比生成图像质量。
