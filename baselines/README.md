# 官方融合模型对比部署

本目录独立于项目当前语义先验 CNN-Swin 模型，用于受控的第三方基线对比，不修改主模型结构或训练逻辑。

## 当前状态

| 模型 | 官方代码 | 官方权重 | Lytro 20 组结果 | 输出模式 |
|---|---:|---:|---:|---|
| DenseFuse | 已集成 | `1e2` checkpoint | 20/20 | 灰度，addition |
| RFN-Nest | 已集成 | NestFuse + two-stage RFN | 20/20 | 灰度 |
| SwinFusion | 已集成 | 多聚焦 `10000_E.pth` | 20/20 | 灰度 |
| DATFuse | 已集成 | `model_10.pth` | 20/20 | 灰度 |
| U2Fusion | 已集成 | `model.ckpt` | 20/20 | 官方亮度输出 |
| LRRNet | 已集成 | block-4 官方权重 | 20/20 | 灰度 |
| DeepM2CDL | 已集成 | 52 个多聚焦组件权重 | 未纳入本轮六模型测试 | RGB |

已验证的示例输入：

```text
E:\Multi-Fusion_EvaluateMetric\dataset\lytro-20-20260526-105959-baseline\input
```

示例结果目录：

```text
E:\Multi-Fusion_EvaluateMetric\dataset\lytro-20-20260526-105959-baseline\output\<模型名>
```

每个结果目录包含 `pair1.png` 至 `pairN.png`，以及记录源图、权重和运行模式的 `manifest.json`。`N` 根据当前输入数据动态确定。

## 输入视图

`prepare_lytro_inputs.py` 将 `pairN/A.jpg + pairN/B.jpg` 转换为各官方项目常用的目录命名。它支持递归查找，并接受 `.jpg`、`.jpeg`、`.png`、`.bmp`、`.tif` 和 `.tiff`：

| 模型 | 目录结构 |
|---|---|
| DeepM2CDL | `test_A/source_A`、`test_B/source_B` |
| DenseFuse | `images/MF_images/color` |
| RFN-Nest | `images/lytro20/ir`、`vis` |
| SwinFusion | `Dataset/testsets/lytro20/A_Y`、`B_Y` |
| DATFuse | `source images/lytro20/ir`、`vi` |
| U2Fusion | `test_imgs/multi-focus/lytro20/far`、`near` |
| LRRNet | `images/lytro20/ir`、`vis` |

每套输入位于 `official/<模型>/evaluation/<数据集名称>`，并通过 `pairs.json` 供统一推理脚本读取。准备阶段优先创建硬链接；文件系统不支持时才复制图像。

## 一键运行

在项目根目录的 PowerShell 中直接执行：

```powershell
powershell -ExecutionPolicy Bypass -File "baselines\run_six_models.ps1"
```

该脚本依次准备输入、运行六个模型并验证输出。PyTorch 模型默认使用 `CellDetecting` 环境并自动选择设备；DenseFuse、U2Fusion 使用现有 `U2fusion` TensorFlow 环境的 CPU 模式。

脚本支持动态更换数据集、输出位置、运行模型和设备。原始图像目录推荐使用以下结构：

```text
input/
  pair1/
    A.jpg
    B.jpg
  pair2/
    A.png
    B.png
```

### 更换数据集根目录

当新数据集仍使用 `<数据集根目录>/input`，并希望结果写入 `<数据集根目录>/output` 时，只需要修改 `-DatasetRoot`：

```powershell
powershell -ExecutionPolicy Bypass -File "baselines\run_six_models.ps1" -DatasetRoot "D:\datasets\my-multifocus-set"
```

### 分别指定输入和输出目录

输入目录不叫 `input`，或者希望结果保存到其他位置时：

```powershell
powershell -ExecutionPolicy Bypass -File "baselines\run_six_models.ps1" -InputDir "D:\datasets\my-set\source-pairs" -OutputDir "D:\fusion-results\my-set" -DatasetName "my-set"
```

`-DatasetName` 只用于生成各模型内部的临时输入视图目录。省略时，脚本会根据输入目录名自动生成。

### 只运行部分模型

下面的命令只运行 DATFuse、SwinFusion 和 U2Fusion：

```powershell
powershell -ExecutionPolicy Bypass -File "baselines\run_six_models.ps1" -DatasetRoot "D:\datasets\my-multifocus-set" -Methods DATFuse,SwinFusion,U2Fusion
```

### 设备与运行环境

可以显式选择 PyTorch 和 TensorFlow 模型的运行设备：

```powershell
powershell -ExecutionPolicy Bypass -File "baselines\run_six_models.ps1" -DatasetRoot "D:\datasets\my-multifocus-set" -TorchDevice cuda -TensorFlowDevice cpu
```

如果 Python 环境位置不同：

```powershell
powershell -ExecutionPolicy Bypass -File "baselines\run_six_models.ps1" -DatasetRoot "D:\datasets\my-multifocus-set" -PyTorchPython "D:\envs\torch\python.exe" -TensorFlowPython "D:\envs\tensorflow\python.exe"
```

### 准备、覆盖与验证控制

只生成各模型所需的输入目录，不执行推理：

```powershell
powershell -ExecutionPolicy Bypass -File "baselines\run_six_models.ps1" -DatasetRoot "D:\datasets\my-multifocus-set" -PrepareOnly
```

输入视图已经生成时，可以使用 `-SkipPrepare`。当输出目录中存在旧结果时，建议显式使用 `-CleanOutput`，它只清理所选模型在当前 `-OutputDir` 下的结果子目录：

```powershell
powershell -ExecutionPolicy Bypass -File "baselines\run_six_models.ps1" -DatasetRoot "D:\datasets\my-multifocus-set" -SkipPrepare -CleanOutput
```

`-ExpectedCount` 默认为 `0`，表示从 `pairs.json` 自动读取图像对数量。需要额外断言数量时可以显式传入，例如 `-ExpectedCount 20`。`-SkipValidation` 可跳过最终结果检查，但正式实验不建议使用。

### 参数说明

| 参数 | 默认值 | 作用 |
|---|---|---|
| `-DatasetRoot` | 已验证的 Lytro 数据集目录 | 同时推导 `input` 和 `output` |
| `-InputDir` | 空 | 直接指定图像对目录，优先于 `DatasetRoot/input` |
| `-OutputDir` | 空 | 直接指定结果根目录 |
| `-DatasetName` | 自动推导 | 各官方模型内部的输入视图名称 |
| `-Methods` | 六个模型 | 指定要运行的模型子集 |
| `-TorchDevice` | `auto` | PyTorch 模型使用 `auto`、`cuda` 或 `cpu` |
| `-TensorFlowDevice` | `cpu` | TensorFlow 模型使用 `auto`、`cuda` 或 `cpu` |
| `-DenseFuseStrategy` | `addition` | DenseFuse 使用 `addition` 或 `l1` |
| `-ExpectedCount` | `0` | `0` 为自动识别，否则检查指定数量 |
| `-PrepareOnly` | 关闭 | 只准备输入，不运行模型 |
| `-SkipPrepare` | 关闭 | 使用已有输入视图和 `pairs.json` |
| `-SkipValidation` | 关闭 | 不进行输出数量和非黑图检查 |
| `-CleanOutput` | 关闭 | 清理所选模型的旧输出后再运行 |

仅重新检查结果：

```powershell
python "baselines\validate_outputs.py" --output-root "E:\Multi-Fusion_EvaluateMetric\dataset\lytro-20-20260526-105959-baseline\output" --expected-count 20 --methods DATFuse DenseFuse RFN-Nest SwinFusion U2Fusion LRRNet
```

## 对比约束

- SwinFusion 使用作者测试代码实际加载的 EMA 权重 `10000_E.pth`，不是存在性检查中写到的 `10000_G.pth`。
- DenseFuse 按作者示例使用 `SSIM weight=100` 的 checkpoint 和 addition 特征融合。
- RFN-Nest、DATFuse、LRRNet 的官方权重主要面向红外/可见光融合；在 Lytro 上属于跨任务零样本测试。
- 六个模型统一输出灰度图，避免把额外的颜色恢复算法引入对照变量。
- U2Fusion 的网络和权重未改，只增加 TensorFlow 1 到 TensorFlow 2.10 的接口兼容层。
