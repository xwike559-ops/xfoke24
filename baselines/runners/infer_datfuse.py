from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


BASELINES_DIR = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = BASELINES_DIR / "official" / "DATFuse"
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
from Networks.network import MODEL  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch inference with official DATFuse weights.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights", default=str(UPSTREAM_DIR / "model_10.pth"))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pairs = discover_pairs(args.input_dir)
    weights = existing_file(args.weights, "DATFuse weights")
    device = choose_torch_device(torch, args.device)

    model = MODEL(in_channel=2).to(device)
    state = load_torch_checkpoint(torch, weights, device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(strip_module_prefix(state), strict=True)
    model.eval()

    records = []
    with torch.inference_mode():
        for index, pair in enumerate(pairs, start=1):
            image_a = load_gray(pair.image_a)
            image_b = load_gray(pair.image_b)
            ensure_same_shape(image_a, image_b, pair)
            inputs = np.stack((image_a, image_b), axis=0)[None]
            tensor = torch.from_numpy(inputs).to(device=device, dtype=torch.float32)
            fused = model(tensor).squeeze().detach().cpu().numpy()
            destination = output_path(args.output_dir, pair)
            save_gray(destination, fused)
            records.append((pair, destination))
            print_progress(index, len(pairs), pair, destination)

    write_manifest(args.output_dir, "DATFuse", weights, records, {"device": str(device)})


if __name__ == "__main__":
    main()
