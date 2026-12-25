from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


BASELINES_DIR = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = BASELINES_DIR / "official" / "LRRNet"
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
from net_lista import LRR_NET  # noqa: E402


DEFAULT_WEIGHTS = (
    UPSTREAM_DIR
    / "model"
    / "final_lrr_net_lam2_1.5_wir_3.0_lam3_gram_2000_epoch_4_block_4.model"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch inference with official LRRNet weights.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pairs = discover_pairs(args.input_dir)
    weights = existing_file(args.weights, "LRRNet weights")
    device = choose_torch_device(torch, args.device)

    model = LRR_NET(s=3, n=128, channel=1, stride=1, num_block=4, fusion_type="cat")
    state = load_torch_checkpoint(torch, weights, device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(strip_module_prefix(state), strict=True)
    model.to(device).eval()

    records = []
    with torch.inference_mode():
        for index, pair in enumerate(pairs, start=1):
            image_a = load_gray(pair.image_a)
            image_b = load_gray(pair.image_b)
            ensure_same_shape(image_a, image_b, pair)
            image_a = minmax_normalize(image_a)
            image_b = minmax_normalize(image_b)
            tensor_a = torch.from_numpy(image_a[None, None]).to(device)
            tensor_b = torch.from_numpy(image_b[None, None]).to(device)
            fused = model(tensor_a, tensor_b)["fuse"].squeeze().detach().cpu().numpy()
            fused = minmax_normalize(fused)
            destination = output_path(args.output_dir, pair)
            save_gray(destination, fused)
            records.append((pair, destination))
            print_progress(index, len(pairs), pair, destination)

    write_manifest(args.output_dir, "LRRNet", weights, records, {"device": str(device)})


if __name__ == "__main__":
    main()
