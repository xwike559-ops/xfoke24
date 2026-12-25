from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate baseline fusion output directories.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--expected-count",
        type=int,
        help="Expected image count. If omitted, use each method manifest count.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        help="Only validate these method directories. By default all result directories are checked.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.output_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Output root does not exist: {root}")
    if args.expected_count is not None and args.expected_count <= 0:
        raise ValueError("--expected-count must be greater than zero")

    if args.methods:
        method_dirs = [root / method for method in args.methods]
    else:
        method_dirs = sorted(path for path in root.iterdir() if path.is_dir())

    failed = False
    evaluated = 0
    for method_dir in method_dirs:
        if not method_dir.is_dir():
            print(f"{method_dir.name}: FAILED, result directory is missing")
            failed = True
            continue
        images = sorted(method_dir.glob("pair*.png"))
        if not images:
            print(f"{method_dir.name}: FAILED, no pair*.png outputs found")
            failed = True
            continue
        evaluated += 1
        arrays = []
        for image_path in images:
            with Image.open(image_path) as image:
                arrays.append(np.asarray(image))
        shapes = sorted({str(array.shape) for array in arrays})
        minimum = min(int(array.min()) for array in arrays)
        maximum = max(int(array.max()) for array in arrays)
        standard_deviations = [float(array.std()) for array in arrays]
        manifest_path = method_dir / "manifest.json"
        manifest_count = None
        if manifest_path.is_file():
            manifest_count = json.loads(manifest_path.read_text(encoding="utf-8")).get("count")
        expected_count = args.expected_count if args.expected_count is not None else manifest_count
        valid = (
            expected_count is not None
            and len(images) == expected_count
            and manifest_count == expected_count
            and minimum < maximum
            and min(standard_deviations) > 0.0
        )
        failed = failed or not valid
        status = "OK" if valid else "FAILED"
        print(
            f"{method_dir.name}: {status}, expected={expected_count}, "
            f"files={len(images)}, manifest={manifest_count}, "
            f"shapes={shapes}, range={minimum}-{maximum}, "
            f"min_std={min(standard_deviations):.3f}, "
            f"mean_std={np.mean(standard_deviations):.3f}"
        )
    if evaluated == 0:
        failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
