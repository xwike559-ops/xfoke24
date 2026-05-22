"""
Generate synthetic multi-focus A/B pairs from clear images.

This script follows the DUTS-style complementary synthesis idea:

    A = F * I + (1 - F) * BlurA(I)
    B = (1 - F) * I + F * BlurB(I)

where F is a soft focus decision mask. A is sharp inside F and blurred outside
F; B is the complementary source image.

Output layout follows the existing project dataset convention:

    output_dir/
      pair1/
        A.jpg
        B.jpg
      pair2/
        A.jpg
        B.jpg
      _focus_masks/
        p000001.png
      _meta/
        p000001.json

The auxiliary folders are kept outside pairN directories because the current
MultiFocusDataset discovers A/B by filename substring.

Requires: opencv-python, numpy
"""

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np


def list_images(input_dir: str, exts=(".jpg", ".jpeg", ".png", ".bmp", ".webp")) -> List[str]:
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(input_dir, f"*{ext}")))
        paths.extend(glob.glob(os.path.join(input_dir, f"*{ext.upper()}")))
    return sorted(paths)


def ensure_odd(k: int) -> int:
    k = int(k)
    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1
    return k


def clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def disk_kernel(radius: int) -> np.ndarray:
    radius = max(2, int(radius))
    size = radius * 2 + 1
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    mask = (xx * xx + yy * yy) <= radius * radius
    kernel = mask.astype(np.float32)
    kernel /= kernel.sum() + 1e-12
    return kernel


def motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    length = ensure_odd(length)
    kernel = np.zeros((length, length), dtype=np.float32)
    center = length // 2
    cv2.line(kernel, (0, center), (length - 1, center), 1.0, thickness=1)

    rot = cv2.getRotationMatrix2D((center, center), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length), flags=cv2.INTER_LINEAR)
    kernel /= kernel.sum() + 1e-12
    return kernel


def apply_blur(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Apply one random blur type. Input/output are float32 BGR images in [0, 1].
    """
    blur_type = str(rng.choice(
        ["disk", "gaussian", "motion", "multiscale"],
        p=[0.55, 0.25, 0.10, 0.10],
    ))

    meta: Dict[str, float] = {"type": blur_type}

    if blur_type == "disk":
        radius = int(rng.integers(4, 13))
        kernel = disk_kernel(radius)
        out = cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT101)
        meta["radius"] = radius

    elif blur_type == "gaussian":
        ksize = ensure_odd(int(rng.integers(9, 32)))
        sigma = float(rng.uniform(2.0, 8.0))
        out = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        meta["ksize"] = ksize
        meta["sigma"] = sigma

    elif blur_type == "motion":
        length = ensure_odd(int(rng.integers(5, 17)))
        angle = float(rng.uniform(0.0, 180.0))
        kernel = motion_kernel(length, angle)
        out = cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT101)
        meta["length"] = length
        meta["angle"] = angle

    else:
        sigma1 = float(rng.uniform(1.5, 4.0))
        sigma2 = float(rng.uniform(5.0, 9.0))
        k1 = ensure_odd(int(6 * sigma1 + 1))
        k2 = ensure_odd(int(6 * sigma2 + 1))
        b1 = cv2.GaussianBlur(img, (k1, k1), sigmaX=sigma1, sigmaY=sigma1)
        b2 = cv2.GaussianBlur(img, (k2, k2), sigmaX=sigma2, sigmaY=sigma2)
        mix = float(rng.uniform(0.35, 0.65))
        out = mix * b1 + (1.0 - mix) * b2
        meta["sigma1"] = sigma1
        meta["sigma2"] = sigma2
        meta["mix"] = mix

    return clamp01(out.astype(np.float32)), meta


def make_main_blob_mask(
    h: int,
    w: int,
    area_range: Tuple[float, float],
    aspect_range: Tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    target_area = float(rng.uniform(area_range[0], area_range[1]) * h * w)
    aspect = float(rng.uniform(aspect_range[0], aspect_range[1]))
    bw = max(32, min(w, int(round(math.sqrt(target_area * aspect)))))
    bh = max(32, min(h, int(round(math.sqrt(target_area / aspect)))))
    cx = int(rng.integers(0, w))
    cy = int(rng.integers(0, h))

    shape_type = str(rng.choice(["ellipse", "poly"], p=[0.65, 0.35]))
    if shape_type == "ellipse":
        axes = (max(16, bw // 2), max(16, bh // 2))
        angle = float(rng.uniform(0.0, 180.0))
        cv2.ellipse(mask, (cx, cy), axes, angle, 0, 360, 1, -1)
    else:
        n = int(rng.integers(7, 13))
        pts = []
        for i in range(n):
            ang = 2 * math.pi * i / n + float(rng.uniform(-0.35, 0.35))
            rx = float(rng.uniform(0.35, 0.65) * bw)
            ry = float(rng.uniform(0.35, 0.65) * bh)
            x = int(np.clip(cx + rx * math.cos(ang), 0, w - 1))
            y = int(np.clip(cy + ry * math.sin(ang), 0, h - 1))
            pts.append([x, y])
        cv2.fillPoly(mask, [np.asarray(pts, dtype=np.int32)], 1)

    if rng.random() < 0.20:
        # Optional small satellite focus region. Keep probability low to avoid
        # turning early training into a fragmented segmentation problem.
        sx = int(rng.integers(0, w))
        sy = int(rng.integers(0, h))
        sa = int(rng.integers(max(12, min(h, w) // 24), max(18, min(h, w) // 10)))
        sb = int(rng.integers(max(12, min(h, w) // 24), max(18, min(h, w) // 10)))
        cv2.ellipse(mask, (sx, sy), (sa, sb), float(rng.uniform(0, 180)), 0, 360, 1, -1)

    k = ensure_odd(int(rng.integers(7, 17)))
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return (mask > 0).astype(np.uint8)


def force_area_fraction(mask: np.ndarray, area_range: Tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    for _ in range(30):
        frac = float(m.mean())
        if area_range[0] <= frac <= area_range[1]:
            break
        if frac < area_range[0]:
            k = ensure_odd(int(rng.integers(7, 15)))
            m = cv2.dilate(m, np.ones((k, k), np.uint8), iterations=1)
        else:
            k = ensure_odd(int(rng.integers(5, 13)))
            m = cv2.erode(m, np.ones((k, k), np.uint8), iterations=1)
        m = (m > 0).astype(np.uint8)
    return m


def feather_mask(mask: np.ndarray, feather_min: int, feather_max: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, int]]:
    k = ensure_odd(int(rng.integers(feather_min, feather_max + 1)))
    sigma = max(1.0, k / 6.0)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (k, k), sigmaX=sigma, sigmaY=sigma)
    soft = np.clip(soft, 0.0, 1.0)
    return soft[..., None].astype(np.float32), {"feather_ksize": k, "feather_sigma": float(sigma)}


def apply_light_perturb(img: np.ndarray, rng: np.random.Generator, enable: bool = True) -> Tuple[np.ndarray, Dict[str, float]]:
    if not enable:
        return img, {"brightness": 1.0, "contrast": 1.0, "noise_std": 0.0}

    brightness = float(rng.uniform(0.97, 1.03))
    contrast = float(rng.uniform(0.96, 1.04))
    noise_std = float(rng.uniform(0.0, 0.008))

    mean = img.mean(axis=(0, 1), keepdims=True)
    out = (img - mean) * contrast + mean
    out = out * brightness
    if noise_std > 0:
        out = out + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
    return clamp01(out), {
        "brightness": brightness,
        "contrast": contrast,
        "noise_std": noise_std,
    }


def synthesize_pair(
    img_bgr_u8: np.ndarray,
    rng: np.random.Generator,
    area_range: Tuple[float, float],
    aspect_range: Tuple[float, float],
    feather_min: int,
    feather_max: int,
    perturb: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    img = img_bgr_u8.astype(np.float32) / 255.0
    h, w = img.shape[:2]

    hard_mask = make_main_blob_mask(h, w, area_range, aspect_range, rng)
    hard_mask = force_area_fraction(hard_mask, area_range, rng)
    soft_mask, feather_meta = feather_mask(hard_mask, feather_min, feather_max, rng)

    blur_a, blur_meta_a = apply_blur(img, rng)
    blur_b, blur_meta_b = apply_blur(img, rng)

    img_a = soft_mask * img + (1.0 - soft_mask) * blur_a
    img_b = (1.0 - soft_mask) * img + soft_mask * blur_b

    img_a, perturb_a = apply_light_perturb(img_a, rng, enable=perturb)
    img_b, perturb_b = apply_light_perturb(img_b, rng, enable=perturb)

    meta = {
        "mask_area": float(hard_mask.mean()),
        "blur_a": blur_meta_a,
        "blur_b": blur_meta_b,
        "feather": feather_meta,
        "perturb_a": perturb_a,
        "perturb_b": perturb_b,
    }

    img_a_u8 = np.clip(img_a * 255.0, 0, 255).astype(np.uint8)
    img_b_u8 = np.clip(img_b * 255.0, 0, 255).astype(np.uint8)
    mask_u8 = (hard_mask * 255).astype(np.uint8)
    return img_a_u8, img_b_u8, mask_u8, meta


def parse_args():
    parser = argparse.ArgumentParser(description="Generate complementary synthetic multi-focus pairs.")
    parser.add_argument("--input_dir", type=str, default=r"E:\train2017_part2",
                        help="Folder containing clear source images.")
    parser.add_argument("--output_dir", type=str, default=r"E:\train2017_part2\output_complementary",
                        help="Output folder using pairN/A.jpg and pairN/B.jpg layout.")
    parser.add_argument("--start_index", type=int, default=1)
    parser.add_argument("--max_images", type=int, default=0, help="0 means all images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--area_min", type=float, default=0.25)
    parser.add_argument("--area_max", type=float, default=0.45)
    parser.add_argument("--aspect_min", type=float, default=0.5)
    parser.add_argument("--aspect_max", type=float, default=2.0)
    parser.add_argument("--feather_min", type=int, default=9)
    parser.add_argument("--feather_max", type=int, default=41)
    parser.add_argument("--no_perturb", action="store_true", help="Disable light brightness/contrast/noise perturbation.")
    parser.add_argument("--save_aux", action="store_true", help="Save focus masks and JSON metadata outside pair folders.")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    img_paths = list_images(args.input_dir)
    if not img_paths:
        raise FileNotFoundError(f"No images found in: {args.input_dir}")
    if args.max_images > 0:
        img_paths = img_paths[:args.max_images]

    os.makedirs(args.output_dir, exist_ok=True)
    mask_dir = os.path.join(args.output_dir, "_focus_masks")
    meta_dir = os.path.join(args.output_dir, "_meta")
    if args.save_aux:
        os.makedirs(mask_dir, exist_ok=True)
        os.makedirs(meta_dir, exist_ok=True)

    area_range = (float(args.area_min), float(args.area_max))
    aspect_range = (float(args.aspect_min), float(args.aspect_max))
    idx = int(args.start_index)
    written = 0

    for path in img_paths:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[Skip] failed to read: {path}")
            continue

        img_a, img_b, mask, meta = synthesize_pair(
            img,
            rng=rng,
            area_range=area_range,
            aspect_range=aspect_range,
            feather_min=args.feather_min,
            feather_max=args.feather_max,
            perturb=not args.no_perturb,
        )

        pair_name = f"pair{idx}"
        pair_dir = os.path.join(args.output_dir, pair_name)
        os.makedirs(pair_dir, exist_ok=True)
        cv2.imwrite(os.path.join(pair_dir, "A.jpg"), img_a)
        cv2.imwrite(os.path.join(pair_dir, "B.jpg"), img_b)

        if args.save_aux:
            aux_name = f"p{idx:06d}"
            cv2.imwrite(os.path.join(mask_dir, f"{aux_name}.png"), mask)
            meta["source"] = os.path.basename(path)
            meta["pair"] = pair_name
            with open(os.path.join(meta_dir, f"{aux_name}.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

        idx += 1
        written += 1
        if written % 100 == 0:
            print(f"Generated {written} pairs...")

    print(f"Done. Wrote pairs: {written} to {args.output_dir}")


if __name__ == "__main__":
    main()

