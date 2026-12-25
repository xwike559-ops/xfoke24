from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


BASELINES_DIR = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = BASELINES_DIR / "official" / "DeepM2CDL"
CODE_DIR = UPSTREAM_DIR / "Multi-Focus_Fusion" / "code"
sys.path.insert(0, str(BASELINES_DIR))
sys.path.insert(0, str(CODE_DIR))

from common import (  # noqa: E402
    choose_torch_device,
    discover_pairs,
    ensure_same_shape,
    existing_file,
    load_rgb,
    load_torch_checkpoint,
    output_path,
    print_progress,
    save_rgb,
    write_manifest,
)
from models.MMIF_MF_select_network import select_network  # noqa: E402


DEFAULT_WEIGHTS = UPSTREAM_DIR / "weights" / "Multi-Focus_Fusion"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch inference with official DeepM2CDL MFF weights.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights-dir", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--down-scale", type=float, default=3.0)
    return parser.parse_args()


def network_options() -> dict[str, object]:
    return {
        "is_train": False,
        "data": {"type": "multi_focus", "n_channels": 3},
        "netG": {
            "type": "multi_focus",
            "d_size": [5, 3],
            "x_iter": 2,
            "y_iter": 2,
            "rnn_iter": 2,
            "c_iter": 2,
            "in_nc": 3,
            "out_nc": 3,
            "nc_x": [64, 128, 256, 512],
            "nb": 4,
        },
    }


def component_path(weights_dir: Path, name: str) -> Path:
    return existing_file(weights_dir / f"{name}.pth", f"DeepM2CDL component {name}")


def load_components(network: torch.nn.Module, weights_dir: Path, device: torch.device) -> None:
    for scale in range(2):
        network.headx.head_list[scale].load_state_dict(
            load_torch_checkpoint(torch, component_path(weights_dir, f"headx_c{scale}"), device),
            strict=True,
        )
        network.heady.head_list[scale].load_state_dict(
            load_torch_checkpoint(torch, component_path(weights_dir, f"heady_c{scale}"), device),
            strict=True,
        )

    for recurrent in range(2):
        for scale in range(2):
            block = network.FB_list[recurrent].FB_list[scale]
            x_scale = network.body_listx[recurrent].scale_list[scale]
            y_scale = network.body_listy[recurrent].scale_list[scale]
            components = (
                (block.update_feature_x, f"UFBx_r{recurrent}_c{scale}"),
                (block.update_feature_y, f"UFBy_r{recurrent}_c{scale}"),
                (block.update_dictionary_x, f"UDBx_r{recurrent}_c{scale}"),
                (block.update_dictionary_y, f"UDBy_r{recurrent}_c{scale}"),
                (x_scale.body.net_x, f"ax_r{recurrent}_c{scale}"),
                (x_scale.body.net_d, f"dx_r{recurrent}_c{scale}"),
                (y_scale.body.net_x, f"ay_r{recurrent}_c{scale}"),
                (y_scale.body.net_d, f"dy_r{recurrent}_c{scale}"),
            )
            for module, name in components:
                module.load_state_dict(
                    load_torch_checkpoint(torch, component_path(weights_dir, name), device),
                    strict=True,
                )
            for iteration in range(2):
                x_scale.hypa_list[iteration].load_state_dict(
                    load_torch_checkpoint(
                        torch,
                        component_path(weights_dir, f"hypax_r{recurrent}_c{scale}_i{iteration}"),
                        device,
                    ),
                    strict=True,
                )
                y_scale.hypa_list[iteration].load_state_dict(
                    load_torch_checkpoint(
                        torch,
                        component_path(weights_dir, f"hypay_r{recurrent}_c{scale}_i{iteration}"),
                        device,
                    ),
                    strict=True,
                )


def main() -> None:
    args = parse_args()
    if args.down_scale <= 0:
        raise ValueError("--down-scale must be positive.")
    pairs = discover_pairs(args.input_dir)
    weights_dir = Path(args.weights_dir).expanduser().resolve()
    if not weights_dir.is_dir():
        raise FileNotFoundError(f"DeepM2CDL weights directory not found: {weights_dir}")
    device = choose_torch_device(torch, args.device)

    model = select_network(network_options())
    load_components(model, weights_dir, device)
    model.to(device).eval()
    sigma = torch.tensor([[[[1.0 / args.down_scale]]]], dtype=torch.float32, device=device)

    records = []
    with torch.inference_mode():
        for index, pair in enumerate(pairs, start=1):
            image_a = load_rgb(pair.image_a)
            image_b = load_rgb(pair.image_b)
            ensure_same_shape(image_a, image_b, pair)
            tensor_a = torch.from_numpy(image_a.transpose(2, 0, 1)[None]).to(device)
            tensor_b = torch.from_numpy(image_b.transpose(2, 0, 1)[None]).to(device)
            fused_outputs = model(tensor_a, tensor_b, sigma, sigma)[0]
            fused = fused_outputs[-1].squeeze(0).detach().cpu().clamp(0, 1).numpy()
            fused = fused.transpose(1, 2, 0)
            destination = output_path(args.output_dir, pair)
            save_rgb(destination, fused)
            records.append((pair, destination))
            print_progress(index, len(pairs), pair, destination)

    write_manifest(
        args.output_dir,
        "DeepM2CDL-MFF",
        weights_dir,
        records,
        {"device": str(device), "down_scale": args.down_scale},
    )


if __name__ == "__main__":
    main()
