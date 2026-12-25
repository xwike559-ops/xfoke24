# 使用自定义 DeepLabv3 权重进行多焦距融合

这个目录包含了微调 DeepLabv3 模型并在多焦距融合中使用自定义权重的完整流程。

## 文件说明

- `finetune_deeplabv3.py`: DeepLabv3 微调训练脚本
- `demo_custom_deeplab_fusion.py`: 使用微调权重进行融合推理的示例

## 完整流程

### 1. 准备数据

准备你的语义分割标注数据：

```
dataset_seg/
├── train/
│   ├── images/     # 训练图像
│   └── masks/      # 对应的语义分割 mask
└── val/
    ├── images/     # 验证图像
    └── masks/      # 对应的语义分割 mask
```

**注意**：
- mask 应该是单通道图像，类别值从 0 开始
- 图像和 mask 文件名需要对应（例如 `img001.jpg` ↔ `img001.png`）

### 2. 微调 DeepLabv3

```bash
python scripts/finetune_deeplabv3.py \
  --train-images dataset_seg/train/images \
  --train-masks dataset_seg/train/masks \
  --val-images dataset_seg/val/images \
  --val-masks dataset_seg/val/masks \
  --img-size 512 \
  --batch-size 4 \
  --epochs 20 \
  --num-classes 2 \
  --output-dir deeplab_finetune_runs
```

训练完成后，会在 `deeplab_finetune_runs/` 目录生成：
- `best_deeplabv3.pth`: 验证集上最好的权重
- `checkpoint_epoch_*.pth`: 定期保存的检查点

### 3. 在融合模型中使用自定义权重

#### 方法一：使用演示脚本

```bash
python scripts/demo_custom_deeplab_fusion.py
```

（记得修改脚本中的路径）

#### 方法二：通过命令行参数

```bash
python src/main.py \
  --experiment-name fusion_custom_deeplab \
  --train-dir dataset/train \
  --val-dir dataset/val \
  --test-dir dataset/test \
  --deeplab-ckpt-path deeplab_finetune_runs/best_deeplabv3.pth \
  --bottleneck-attn-mode true_cross \
  --feature-attn-config stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca
```

#### 方法三：程序化使用

```python
from src.models.hybrid_fusion_net import HybridFusionNet

model = HybridFusionNet(
    use_deeplab=True,
    deeplab_ckpt_path="deeplab_finetune_runs/best_deeplabv3.pth",
    # 其他参数...
)
```

## 参数说明

### 微调脚本参数

- `--train-images`, `--train-masks`: 训练数据路径
- `--val-images`, `--val-masks`: 验证数据路径
- `--num-classes`: 语义分割类别数（包括背景）
- `--freeze-backbone-epochs`: 前 N 个 epoch 只训练分类头
- `--lr`: 学习率
- `--batch-size`: 批大小

### 融合模型参数

- `--deeplab-ckpt-path`: 自定义 DeepLabv3 权重路径
- `--use-deeplab`: 启用 DeepLabv3 先验（默认开启）
- `--prior-diff-mode`: 差异计算模式（lap, grad, etc.）
- `--prior-semantic-mode`: 语义融合模式（edge, gate, etc.）

## 预期效果

使用微调后的 DeepLabv3 权重，应该能获得：

1. **更好的语义先验 M**: 更准确的结构/边界信息
2. **改进的融合质量**: 特别是在你的目标领域数据上
3. **更稳定的训练**: 减少语义噪声对融合的影响

## 故障排除

### 权重加载失败
- 检查权重文件路径是否正确
- 确认权重是使用相同 `--num-classes` 训练的
- 如果是其他框架训练的权重，可能需要转换格式

### 内存不足
- 减小 `--batch-size`
- 使用 `--img-size 256` 或更小

### 融合效果不佳
- 检查语义分割的质量（先单独测试 DeepLabv3）
- 调整 `--prior-lam`, `--prior-gamma` 等先验参数
- 尝试不同的 `--prior-semantic-mode`

## 扩展

如果你想进一步定制：

1. **修改类别数**: 调整 `--num-classes` 和模型的分类头
2. **使用其他分割模型**: 修改 `SemanticPriorM` 类
3. **集成到其他框架**: 参考 `demo_custom_deeplab_fusion.py` 的加载逻辑