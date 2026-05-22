"""
SwinMFF-style synthetic multi-focus data generation from all-in-focus images.

Input:
  A folder of clear images.

Output:
  output_dir/
    pair1/
      A.jpg
      B.jpg
    pair2/
      A.jpg
      B.jpg

  label_dir/
    decisionmap/
      pair1.png
      pair2.png
    decisionmap_soft/
      pair1.png
      pair2.png
    groundtruth/
      pair1.jpg
      pair2.jpg
    meta/
      pair1.json
      pair2.json

Meaning:
  decisionmap marks the region where A is sharp.

  A = soft_mask * clear + (1 - soft_mask) * blur_a(clear)
  B = (1 - soft_mask) * clear + soft_mask * blur_b(clear)

The pair folders stay compatible with the current MultiFocusDataset, while
decision maps and ground truth are stored in a separate supervision directory.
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


def apply_random_blur(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, float]]:
    blur_type = str(rng.choice(
        ["disk", "gaussian", "motion", "multiscale"],
        p=[0.55, 0.25, 0.10, 0.10],
    ))
    meta: Dict[str, float] = {"type": blur_type}

    if blur_type == "disk":
        radius = int(rng.integers(4, 13))
        out = cv2.filter2D(img, -1, disk_kernel(radius), borderType=cv2.BORDER_REFLECT101)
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
        out = cv2.filter2D(img, -1, motion_kernel(length, angle), borderType=cv2.BORDER_REFLECT101)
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


def make_random_focus_mask(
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

    shape = str(rng.choice(["ellipse", "polygon", "band"], p=[0.55, 0.35, 0.10]))
    if shape == "ellipse":
        axes = (max(16, bw // 2), max(16, bh // 2))
        cv2.ellipse(mask, (cx, cy), axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    elif shape == "polygon":
        points = []
        n = int(rng.integers(7, 13))
        for i in range(n):
            angle = 2 * math.pi * i / n + float(rng.uniform(-0.35, 0.35))
            rx = float(rng.uniform(0.35, 0.65) * bw)
            ry = float(rng.uniform(0.35, 0.65) * bh)
            x = int(np.clip(cx + rx * math.cos(angle), 0, w - 1))
            y = int(np.clip(cy + ry * math.sin(angle), 0, h - 1))
            points.append([x, y])
        cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 1)
    else:
        thickness = int(rng.integers(max(24, min(h, w) // 12), max(32, min(h, w) // 5)))
        pt1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        pt2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.line(mask, pt1, pt2, 1, thickness=thickness)

    if rng.random() < 0.20:
        sx = int(rng.integers(0, w))
        sy = int(rng.integers(0, h))
        ax = int(rng.integers(max(12, min(h, w) // 26), max(18, min(h, w) // 10)))
        ay = int(rng.integers(max(12, min(h, w) // 26), max(18, min(h, w) // 10)))
        cv2.ellipse(mask, (sx, sy), (ax, ay), float(rng.uniform(0, 180)), 0, 360, 1, -1)

    k = ensure_odd(int(rng.integers(7, 17)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8), iterations=1)
    return force_area_fraction(mask, area_range, rng)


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


def make_soft_mask(mask: np.ndarray, feather_min: int, feather_max: int, rng: np.random.Generator):
    ksize = ensure_odd(int(rng.integers(feather_min, feather_max + 1)))
    sigma = max(1.0, ksize / 6.0)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    soft = np.clip(soft, 0.0, 1.0).astype(np.float32)
    return soft[..., None], {"ksize": ksize, "sigma": float(sigma)}


def apply_light_perturb(img: np.ndarray, rng: np.random.Generator, enable: bool):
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


def synthesize(clear_bgr: np.ndarray, args, rng: np.random.Generator):
    clear = clear_bgr.astype(np.float32) / 255.0
    h, w = clear.shape[:2]

    hard_mask = make_random_focus_mask(
        h, w,
        area_range=(args.area_min, args.area_max),
        aspect_range=(args.aspect_min, args.aspect_max),
        rng=rng,
    )
    soft_mask, feather_meta = make_soft_mask(hard_mask, args.feather_min, args.feather_max, rng)

    blur_a, blur_meta_a = apply_random_blur(clear, rng)
    blur_b, blur_meta_b = apply_random_blur(clear, rng)

    source_a = soft_mask * clear + (1.0 - soft_mask) * blur_a
    source_b = (1.0 - soft_mask) * clear + soft_mask * blur_b

    source_a, perturb_a = apply_light_perturb(source_a, rng, enable=not args.no_perturb)
    source_b, perturb_b = apply_light_perturb(source_b, rng, enable=not args.no_perturb)

    meta = {
        "mask_area": float(hard_mask.mean()),
        "feather": feather_meta,
        "blur_a": blur_meta_a,
        "blur_b": blur_meta_b,
        "perturb_a": perturb_a,
        "perturb_b": perturb_b,
    }

    return (
        np.clip(source_a * 255.0, 0, 255).astype(np.uint8),
        np.clip(source_b * 255.0, 0, 255).astype(np.uint8),
        (hard_mask * 255).astype(np.uint8),
        np.clip(soft_mask[..., 0] * 255.0, 0, 255).astype(np.uint8),
        clear_bgr,
        meta,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Make SwinMFF-style synthetic multi-focus pairs.")
    parser.add_argument("--input_dir", type=str, default=r"E:\train2017_part2\520x520-originalPic",
                        help="Folder containing all-in-focus clear images.")
    parser.add_argument("--output_dir", type=str, default=r"E:\train2017_part2\output_pairs",
                        help="Pair output folder. Contains pairN/A.jpg and pairN/B.jpg.")
    parser.add_argument("--label_dir", type=str, default=None,
                        help="Folder for decisionmap/groundtruth/meta. Default: <output_dir>_labels.")
    parser.add_argument("--start_index", type=int, default=1)
    parser.add_argument("--max_images", type=int, default=0, help="0 means all images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--area_min", type=float, default=0.25)
    parser.add_argument("--area_max", type=float, default=0.45)
    parser.add_argument("--aspect_min", type=float, default=0.5)
    parser.add_argument("--aspect_max", type=float, default=2.0)
    parser.add_argument("--feather_min", type=int, default=9)
    parser.add_argument("--feather_max", type=int, default=41)
    parser.add_argument("--no_perturb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    label_dir = args.label_dir or f"{args.output_dir}_labels"
    rng = np.random.default_rng(args.seed)

    img_paths = list_images(args.input_dir)
    if not img_paths:
        raise FileNotFoundError(f"No images found in: {args.input_dir}")
    if args.max_images > 0:
        img_paths = img_paths[:args.max_images]

    os.makedirs(args.output_dir, exist_ok=True)
    decision_dir = os.path.join(label_dir, "decisionmap")
    decision_soft_dir = os.path.join(label_dir, "decisionmap_soft")
    gt_dir = os.path.join(label_dir, "groundtruth")
    meta_dir = os.path.join(label_dir, "meta")
    for d in (decision_dir, decision_soft_dir, gt_dir, meta_dir):
        os.makedirs(d, exist_ok=True)

    idx = int(args.start_index)
    written = 0

    for path in img_paths:
        clear = cv2.imread(path, cv2.IMREAD_COLOR)
        if clear is None:
            print(f"[Skip] failed to read: {path}")
            continue

        source_a, source_b, decision, decision_soft, gt, meta = synthesize(clear, args, rng)
        pair_name = f"pair{idx}"
        pair_dir = os.path.join(args.output_dir, pair_name)
        os.makedirs(pair_dir, exist_ok=True)

        cv2.imwrite(os.path.join(pair_dir, "A.jpg"), source_a)
        cv2.imwrite(os.path.join(pair_dir, "B.jpg"), source_b)
        cv2.imwrite(os.path.join(decision_dir, f"{pair_name}.png"), decision)
        cv2.imwrite(os.path.join(decision_soft_dir, f"{pair_name}.png"), decision_soft)
        cv2.imwrite(os.path.join(gt_dir, f"{pair_name}.jpg"), gt)

        meta["source"] = os.path.basename(path)
        meta["pair"] = pair_name
        with open(os.path.join(meta_dir, f"{pair_name}.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        idx += 1
        written += 1
        if written % 100 == 0:
            print(f"Generated {written} pairs...")

    print(f"Done. Wrote pairs: {written}")
    print(f"Pair images: {args.output_dir}")
    print(f"Decision maps and ground truth: {label_dir}")


if __name__ == "__main__":
    main()

