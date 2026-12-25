#!/usr/bin/env python3
"""
P0 优化演示脚本 - 对比不同模糊类型的效果

用途：可视化四种模糊类型在同一图像上的效果
生成：output_demo/ 文件夹中的对比结果
"""
import os
import cv2
import numpy as np
import sys
sys.path.insert(0, r'E:\Multi-fusion_cnn-swinv2\src\utils')

from add_blur import (
    create_disk_kernel,
    create_motion_kernel,
    create_multiscale_blur_kernel,
    apply_blur_on_mask,
    make_random_blob_mask,
    force_area_fraction,
    ensure_odd
)


def create_demo_image(h=256, w=256, seed=42):
    """生成一张演示图像（带纹理）"""
    rng = np.random.default_rng(seed)
    
    # 生成彩色纹理
    img = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)
    
    # 添加圆形和矩形
    cv2.circle(img, (80, 80), 40, (0, 255, 0), -1)
    cv2.rectangle(img, (150, 100), (250, 200), (0, 0, 255), -1)
    
    # 添加文本
    cv2.putText(img, 'P0 Demo', (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2)
    
    # 添加细节（线条、网格等）
    for i in range(0, w, 30):
        cv2.line(img, (i, 0), (i, h), (100, 100, 100), 1)
    for i in range(0, h, 30):
        cv2.line(img, (0, i), (w, i), (100, 100, 100), 1)
    
    return img


def create_demo_mask(h=256, w=256, seed=42):
    """生成演示用的模糊mask"""
    rng = np.random.default_rng(seed)
    
    # 创建一个自然blob mask
    target_area_range = (0.25, 0.40)
    aspect_range = (0.5, 2.0)
    
    mask = make_random_blob_mask(h, w, area_range=target_area_range, 
                                  aspect_range=aspect_range, rng=rng)
    mask = force_area_fraction(mask, target_area_range, rng)
    
    return mask.astype(np.uint8)


def demo_single_blur_type():
    """演示单张图的四种模糊效果"""
    print("=" * 60)
    print("P0 多种模糊核演示")
    print("=" * 60)
    
    # 创建演示资源
    img = create_demo_image(h=512, w=512, seed=42)
    mask = create_demo_mask(h=512, w=512, seed=42)
    
    os.makedirs("output_demo", exist_ok=True)
    
    # 保存原始图像和mask
    cv2.imwrite("output_demo/00_original.jpg", img)
    cv2.imwrite("output_demo/01_mask.jpg", mask * 255)
    
    print("\n[1/5] 原始图像已保存: output_demo/00_original.jpg")
    print("[2/5] 模糊区域mask已保存: output_demo/01_mask.jpg")
    
    # 应用四种模糊
    rng = np.random.default_rng(42)
    
    ksize = 31
    sigma = 8.0
    
    blur_types = [
        ("gaussian", "传统高斯模糊 - 最稳定"),
        ("disk", "光圈模糊 - 更像真实光学"),
        ("motion", "运动模糊 - 模拟快门"),
        ("multiscale", "多尺度 - 逐步焦点过渡")
    ]
    
    for idx, (blur_type, description) in enumerate(blur_types):
        print(f"\n[{idx + 3}/{len(blur_types) + 2}] 应用 {blur_type}...")
        
        result = apply_blur_on_mask(img, mask, ksize, sigma, 
                                    blur_type=blur_type, rng=rng)
        
        fname = f"output_demo/02_{idx:02d}_{blur_type}.jpg"
        cv2.imwrite(fname, result)
        print(f"   ✓ 已保存: {fname}")
        print(f"   说明: {description}")
    
    print("\n" + "=" * 60)
    print("演示完成！")
    print("=" * 60)
    print("\n输出文件：")
    print("  output_demo/00_original.jpg      - 原始图像")
    print("  output_demo/01_mask.jpg          - 模糊区域mask")
    print("  output_demo/02_00_gaussian.jpg   - Gaussian模糊")
    print("  output_demo/02_01_disk.jpg       - Disk/光圈模糊")
    print("  output_demo/02_02_motion.jpg     - Motion运动模糊")
    print("  output_demo/02_03_multiscale.jpg - Multiscale多尺度模糊")
    print("\n可以在图像查看器中打开这些文件进行对比！\n")


def demo_kernel_visualization():
    """可视化四种模糊核的形态"""
    print("=" * 60)
    print("模糊核可视化")
    print("=" * 60)
    
    ksize = 31
    sigma = 8.0
    radius = ksize // 2
    
    os.makedirs("output_demo", exist_ok=True)
    
    # 1. Gaussian kernel
    print("\n[1/4] 生成Gaussian核...")
    gaussian_kernel = cv2.getGaussianKernel(ksize, sigma)
    gaussian_kernel = gaussian_kernel @ gaussian_kernel.T
    gaussian_vis = (gaussian_kernel / gaussian_kernel.max() * 255).astype(np.uint8)
    cv2.imwrite("output_demo/kernel_01_gaussian.jpg", gaussian_vis)
    print("   ✓ 已保存: output_demo/kernel_01_gaussian.jpg")
    
    # 2. Disk kernel
    print("[2/4] 生成Disk核...")
    from add_blur import create_disk_kernel
    disk_kernel = create_disk_kernel(radius, sigma)
    disk_vis = (disk_kernel / disk_kernel.max() * 255).astype(np.uint8)
    cv2.imwrite("output_demo/kernel_02_disk.jpg", disk_vis)
    print("   ✓ 已保存: output_demo/kernel_02_disk.jpg")
    
    # 3. Motion kernel
    print("[3/4] 生成Motion核...")
    from add_blur import create_motion_kernel
    motion_kernel = create_motion_kernel(ksize, angle=45, intensity=1.2)
    motion_vis = (motion_kernel / motion_kernel.max() * 255).astype(np.uint8)
    cv2.imwrite("output_demo/kernel_03_motion.jpg", motion_vis)
    print("   ✓ 已保存: output_demo/kernel_03_motion.jpg")
    
    # 4. Multiscale kernels
    print("[4/4] 生成Multiscale核...")
    from add_blur import create_multiscale_blur_kernel
    ms_kernels = create_multiscale_blur_kernel(ksize, num_scales=3)
    for scale_idx, k in enumerate(ms_kernels):
        ms_vis = (k / k.max() * 255).astype(np.uint8)
        cv2.imwrite(f"output_demo/kernel_04_multiscale_scale{scale_idx}.jpg", ms_vis)
    print("   ✓ 已保存: output_demo/kernel_04_multiscale_scale*.jpg")
    
    print("\n" + "=" * 60)
    print("核可视化完成！")
    print("=" * 60)
    print("\n核的特性对比：")
    print("  Gaussian   - 圆形对称，快速递减，物理模型最简单")
    print("  Disk       - 圆盘形，中心均匀，真实光圈形状")
    print("  Motion     - 条纹状，特定方向，模拟运动")
    print("  Multiscale - 三层递进，底层最强，模拟焦点过渡\n")


if __name__ == "__main__":
    print("\n")
    
    # 演示主功能
    demo_single_blur_type()
    
    # 可选：显示核的可视化
    try:
        print("\n现在演示模糊核的可视化...\n")
        demo_kernel_visualization()
    except Exception as e:
        print(f"\n[警告] 核可视化演示失败: {e}")
        print("这不影响主功能的使用。\n")
    
    print("\n💡 提示：")
    print("   - 打开output_demo/文件夹中的图片进行视觉对比")
    print("   - 观察mask边界的过渡效果（应该很柔和，不是硬切）")
    print("   - 注意焦点区域内部的模糊纹理差异")
    print("   - 多尺度模糊应该看起来最自然、最渐变\n")
