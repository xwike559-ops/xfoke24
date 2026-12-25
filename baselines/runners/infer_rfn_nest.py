from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


BASELINES_DIR = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = BASELINES_DIR / "official" / "RFN-Nest"
sys.path.insert(0, str(BASELINES_DIR))
sys.path.insert(0, str(UPSTREAM_DIR))

from common import (  # noqa: E402
    choose_torch_device,
    discover_pairs,
    ensure_same_shape,
    existing_file,
    load_gray,
    load_torch_checkpoint,
    minmax_normalize,
    output_path,
    print_progress,
    save_gray,
    strip_module_prefix,
    write_manifest,
)
from net import Fusion_network, NestFuse_light2_nodense  # noqa: E402


DEFAULT_ENCODER = UPSTREAM_DIR / "models" / "nestfuse" / "nestfuse_gray_1e2.model"
DEFAULT_FUSION = (
    UPSTREAM_DIR
    / "models"
    / "rfn_twostage"
    / "6.0"
    / "Final_epoch_2_alpha_700_wir_6.0_wvi_3.0_ssim_vi.model"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch inference with official RFN-Nest weights.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--encoder-weights", default=str(DEFAULT_ENCODER))
    parser.add_argument("--fusion-weights", default=str(DEFAULT_FUSION))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    return parser.parse_args()


def infer_patch(
    encoder: NestFuse_light2_nodense,
    fusion: Fusion_network,
    image_a: torch.Tensor,
    image_b: torch.Tensor,
) -> torch.Tensor:
    features_a = encoder.encoder(image_a)
    features_b = encoder.encoder(image_b)
    fused_features = fusion(features_a, features_b)
    return encoder.decoder_eval(fused_features)[0]


def infer_image(
    encoder: NestFuse_light2_nodense,
    fusion: Fusion_network,
    image_a: torch.Tensor,
    image_b: torch.Tensor,
) -> torch.Tensor:
    height, width = image_a.shape[-2:]
    if height <= 512 and width <= 512:
        return infer_patch(encoder, fusion, image_a, image_b)

    center_h = height // 2
    center_w = width // 2
    regions = (
        (slice(0, center_h + 3), slice(0, center_w + 3)),
        (slice(0, center_h + 3), slice(center_w - 2, width)),
        (slice(center_h - 2, height), slice(0, center_w + 3)),
        (slice(center_h - 2, height), slice(center_w - 2, width)),
    )
    accumulated = torch.zeros_like(image_a)
    counts = torch.zeros_like(image_a)
    for rows, columns in regions:
        patch = infer_patch(
            encoder,
            fusion,
            image_a[:, :, rows, columns],
            image_b[:, :, rows, columns],
        )
        accumulated[:, :, rows, columns] += patch
        counts[:, :, rows, columns] += 1
    return accumulated / counts.clamp_min(1)


def main() -> None:
    args = parse_args()
    pairs = discover_pairs(args.input_dir)
    encoder_weights = existing_file(args.encoder_weights, "RFN-Nest encoder weights")
    fusion_weights = existing_file(args.fusion_weights, "RFN-Nest fusion weights")
    device = choose_torch_device(torch, args.device)

    channels = [64, 112, 160, 208, 256]
    encoder = NestFuse_light2_nodense(channels, 1, 1, deepsupervision=False)
    fusion = Fusion_network(channels, "res")
    encoder_state = load_torch_checkpoint(torch, encoder_weights, device)
    fusion_state = load_torch_checkpoint(torch, fusion_weights, device)
    encoder.load_state_dict(strip_module_prefix(encoder_state), strict=True)
    fusion.load_state_dict(strip_module_prefix(fusion_state), strict=True)
    encoder.to(device).eval()
    fusion.to(device).eval()

    records = []
    with torch.inference_mode():
        for index, pair in enumerate(pairs, start=1):
            image_a = load_gray(pair.image_a)
            image_b = load_gray(pair.image_b)
            ensure_same_shape(image_a, image_b, pair)
            tensor_a = torch.from_numpy((image_a * 255.0)[None, None]).to(device)
            tensor_b = torch.from_numpy((image_b * 255.0)[None, None]).to(device)
            fused = infer_image(encoder, fusion, tensor_a, tensor_b)
            fused_array = fused.squeeze().detach().cpu().numpy()
            destination = output_path(args.output_dir, pair)
            save_gray(destination, minmax_normalize(fused_array))
            records.append((pair, destination))
            print_progress(index, len(pairs), pair, destination)

    write_manifest(
        args.output_dir,
        "RFN-Nest",
        fusion_weights,
        records,
        {"device": str(device), "encoder_weights": str(encoder_weights)},
    )


if __name__ == "__main__":
    main()
