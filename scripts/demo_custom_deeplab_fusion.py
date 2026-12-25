"""
示例：如何使用微调后的 DeepLabv3 权重进行多焦距融合

这个脚本展示了：
1. 加载微调后的 DeepLabv3 权重
2. 在融合模型中使用自定义权重
3. 运行推理并可视化结果
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

# 导入你的模型
from src.models.hybrid_fusion_net import HybridFusionNet


def load_and_run_fusion(deeplab_ckpt_path, image1_path, image2_path, output_path=None):
    """
    使用微调后的 DeepLabv3 权重进行多焦距融合

    Args:
        deeplab_ckpt_path: 微调后的 DeepLabv3 权重路径
        image1_path: 近焦图像路径
        image2_path: 远焦图像路径
        output_path: 输出保存路径（可选）
    """

    # 1. 初始化融合模型，使用自定义 DeepLabv3 权重
    model = HybridFusionNet(
        img_size=512,
        use_semantic_prior=True,
        prior_diff_mode="lap",
        prior_semantic_mode="edge",
        prior_lam=2.0,
        prior_gamma=1.5,
        use_deeplab=True,
        deeplab_ckpt_path=deeplab_ckpt_path,  # 使用微调后的权重
        bottleneck_attn_mode="true_cross",
        feature_attn_config="stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    # 2. 加载和预处理图像
    def load_image(path):
        img = Image.open(path).convert('RGB')
        img = img.resize((512, 512), Image.BILINEAR)
        img = np.array(img).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        return img.to(device)

    img1 = load_image(image1_path)
    img2 = load_image(image2_path)

    # 3. 运行融合
    with torch.no_grad():
        fused, mask, mask_logits = model(img1, img2)

    # 4. 可视化结果
    def tensor_to_numpy(tensor):
        return tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 第一行：输入图像
    axes[0, 0].imshow(tensor_to_numpy(img1))
    axes[0, 0].set_title("Near-focus")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(tensor_to_numpy(img2))
    axes[0, 1].set_title("Far-focus")
    axes[0, 1].axis('off')

    # 第二行：融合结果和掩膜
    axes[1, 0].imshow(tensor_to_numpy(fused))
    axes[1, 0].set_title("Fused Image")
    axes[1, 0].axis('off')

    mask_np = mask.squeeze(0).squeeze(0).cpu().numpy()
    axes[1, 1].imshow(mask_np, cmap='gray', vmin=0, vmax=1)
    axes[1, 1].set_title("Focus Mask")
    axes[1, 1].axis('off')

    # 叠加可视化
    overlay = tensor_to_numpy(img1) * mask_np[:, :, np.newaxis] + \
              tensor_to_numpy(img2) * (1 - mask_np[:, :, np.newaxis])
    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title("Overlay (Near + Far)")
    axes[1, 2].axis('off')

    # 空出中间位置
    axes[0, 2].axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        print(f"Results saved to: {output_path}")
    else:
        plt.show()

    return fused, mask


def main():
    # 示例用法
    deeplab_ckpt_path = "deeplab_finetune_runs/best_deeplabv3.pth"  # 你的微调权重路径
    image1_path = "dataset/test/pair1/lytro-01-A.jpg"  # 近焦图像
    image2_path = "dataset/test/pair1/lytro-01-B.jpg"  # 远焦图像
    output_path = "fusion_result_custom_deeplab.png"  # 输出路径

    # 检查文件是否存在
    if not Path(deeplab_ckpt_path).exists():
        print(f"Error: DeepLabv3 checkpoint not found at {deeplab_ckpt_path}")
        print("Please run the fine-tuning script first:")
        print("python scripts/finetune_deeplabv3.py --train-images ... --train-masks ...")
        return

    if not Path(image1_path).exists() or not Path(image2_path).exists():
        print(f"Error: Test images not found at {image1_path} or {image2_path}")
        return

    # 运行融合
    print("Loading custom DeepLabv3 weights and running fusion...")
    fused, mask = load_and_run_fusion(deeplab_ckpt_path, image1_path, image2_path, output_path)

    print("Fusion completed!")
    print(".3f")
    print(".3f")


if __name__ == "__main__":
    main()