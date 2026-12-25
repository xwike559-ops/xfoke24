import os
import random

import cv2
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


class MultiFocusDataset(Dataset):
    def __init__(self, root_dir, img_size=512, training=False):
        self.root_dir = root_dir
        self.img_size = img_size
        self.training = training
        self.image_pairs = []

        print(f"Loading dataset from: {root_dir}")
        if not os.path.exists(root_dir):
            raise ValueError(f"Dataset directory {root_dir} does not exist!")

        for pair_dir in os.listdir(root_dir):
            pair_path = os.path.join(root_dir, pair_dir)
            if os.path.isdir(pair_path):
                files = os.listdir(pair_path)
                a_files = [f for f in files if 'a' in f.lower()]
                b_files = [f for f in files if 'b' in f.lower()]

                for a_file in a_files:
                    for b_file in b_files:
                        img_a_path = os.path.join(pair_path, a_file)
                        img_b_path = os.path.join(pair_path, b_file)
                        self.image_pairs.append((img_a_path, img_b_path))

        # 全局配对回退策略
        if len(self.image_pairs) == 0:
            print("⚠️ Switching to global sequential pairing...")
            all_images = [os.path.join(root_dir, f) for f in os.listdir(root_dir)
                          if f.lower().endswith(('.jpg', '.png', '.bmp'))]
            all_images.sort()
            for i in range(0, len(all_images) - 1, 2):
                self.image_pairs.append((all_images[i], all_images[i + 1]))

        print(f"Total {len(self.image_pairs)} image pairs found")

    def __len__(self):
        return len(self.image_pairs)

    def _augment_pair(self, img_a, img_b):
        """
        Synchronized augmentation — identical random parameters for both images.

        Critical constraint for multi-focus fusion: the "which region is focused"
        ground truth must be preserved.  Applying different spatial transforms to
        the two images would break this correspondence.

        img_a, img_b: (C, H, W) tensors in [0, 1]
        """
        # --- horizontal flip (p=0.5) ---
        if torch.rand(1).item() < 0.5:
            img_a = TF.hflip(img_a)
            img_b = TF.hflip(img_b)

        # --- vertical flip (p=0.3) ---
        if torch.rand(1).item() < 0.3:
            img_a = TF.vflip(img_a)
            img_b = TF.vflip(img_b)

        # --- random resized crop (same crop window for both) ---
        crop_scale = 0.8 + torch.rand(1).item() * 0.2       # [0.8, 1.0]
        crop_h = max(int(self.img_size * crop_scale), 1)
        crop_w = max(int(self.img_size * crop_scale), 1)
        top = torch.randint(0, self.img_size - crop_h + 1, (1,)).item()
        left = torch.randint(0, self.img_size - crop_w + 1, (1,)).item()

        img_a = TF.crop(img_a, top, left, crop_h, crop_w)
        img_b = TF.crop(img_b, top, left, crop_h, crop_w)
        img_a = TF.resize(img_a, (self.img_size, self.img_size), antialias=True)
        img_b = TF.resize(img_b, (self.img_size, self.img_size), antialias=True)

        # --- colour jitter (same brightness / contrast for both) ---
        brightness = 0.9 + torch.rand(1).item() * 0.2       # [0.9, 1.1]
        contrast = 0.9 + torch.rand(1).item() * 0.2         # [0.9, 1.1]
        img_a = TF.adjust_brightness(img_a, brightness)
        img_a = TF.adjust_contrast(img_a, contrast)
        img_b = TF.adjust_brightness(img_b, brightness)
        img_b = TF.adjust_contrast(img_b, contrast)

        return img_a, img_b

    def __getitem__(self, idx):
        img_a_path, img_b_path = self.image_pairs[idx]
        try:
            # Windows OpenCV imread may reject Unicode absolute paths.
            img_a = cv2.imdecode(np.fromfile(img_a_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            img_b = cv2.imdecode(np.fromfile(img_b_path, dtype=np.uint8), cv2.IMREAD_COLOR)

            # 强制转为RGB
            img_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)
            img_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB)

            # Resize到512 (适应Swin Transformer Window操作)
            img_a = cv2.resize(img_a, (self.img_size, self.img_size))
            img_b = cv2.resize(img_b, (self.img_size, self.img_size))

            img_a = img_a.astype(np.float32) / 255.0
            img_b = img_b.astype(np.float32) / 255.0

            img_a = torch.from_numpy(img_a).permute(2, 0, 1)
            img_b = torch.from_numpy(img_b).permute(2, 0, 1)

            # 训练时应用同步数据增强
            if self.training:
                img_a, img_b = self._augment_pair(img_a, img_b)

            return img_a, img_b
        except Exception as e:
            raise RuntimeError(f"Unreadable pair: {img_a_path}, {img_b_path}") from e



