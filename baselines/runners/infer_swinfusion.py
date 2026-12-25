from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


BASELINES_DIR = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = BASELINES_DIR / "official" / "SwinFusion"
sys.path.insert(0, str(BASELINES_DIR))
sys.path.insert(0, str(UPSTREAM_DIR))

from common import (  # noqa: E402
    choose_torch_device,
    discover_pairs,
    ensure_same_shape,
    existing_file,
    load_gray,
    load_torch_checkpoint,
    output_path,
    print_progress,
    save_gray,
    strip_module_prefix,
    write_manifest,
)
from models.network_swinfusion1 import SwinFusion  # noqa: E402


DEFAULT_WEIGHTS = (
    UPSTREAM_DIR
    / "Model"
    / "Multi_Focus_Fusion"
    / "Multi_Focus_Fusion"
    / "models"
    / "10000_E.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch inference with official SwinFusion MFF weights.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    return parser.parse_args()


def build_model() -> SwinFusion:
    return SwinFusion(
        upscale=1,
        in_chans=1,
        img_size=128,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6],
        embed_dim=60,
        num_heads=[6, 6, 6, 6],
        mlp_ratio=2,
        upsampler=None,
        resi_connection="1conv",
    )


def reflection_pad_to_window(tensor: torch.Tensor, window_size: int = 8) -> tuple[torch.Tensor, int, int]:
    height, width = tensor.shape[-2:]
    pad_h = (height // window_size + 1) * window_size - height
    pad_w = (width // window_size + 1) * window_size - width
    tensor = torch.cat((tensor, torch.flip(tensor, (2,))), dim=2)[:, :, : height + pad_h, :]
    tensor = torch.cat((tensor, torch.flip(tensor, (3,))), dim=3)[:, :, :, : width + pad_w]
    return tensor, height, width


def main() -> None:
    args = parse_args()
    pairs = discover_pairs(args.input_dir)
    weights = existing_file(args.weights, "SwinFusion MFF EMA weights")
    device = choose_torch_device(torch, args.device)

    model = build_model()
    state = load_torch_checkpoint(torch, weights, device)
    if isinstance(state, dict) and "params" in state:
        state = state["params"]
    model.load_state_dict(strip_module_prefix(state), strict=True)
    model.to(device).eval()

    records = []
    with torch.inference_mode():
        for index, pair in enumerate(pairs, start=1):
            image_a = load_gray(pair.image_a)
            image_b = load_gray(pair.image_b)
            ensure_same_shape(image_a, image_b, pair)
            tensor_a = torch.from_numpy(image_a[None, None]).to(device)
            tensor_b = torch.from_numpy(image_b[None, None]).to(device)
            tensor_a, height, width = reflection_pad_to_window(tensor_a)
            tensor_b, _, _ = reflection_pad_to_window(tensor_b)
            fused = model(tensor_a, tensor_b)[..., :height, :width]
            fused_array = fused.squeeze().detach().cpu().numpy()
            destination = output_path(args.output_dir, pair)
            save_gray(destination, fused_array)
            records.append((pair, destination))
            print_progress(index, len(pairs), pair, destination)

    write_manifest(args.output_dir, "SwinFusion-MFF", weights, records, {"device": str(device)})


if __name__ == "__main__":
    main()
