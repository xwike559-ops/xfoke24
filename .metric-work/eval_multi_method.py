import argparse
import re
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from openpyxl import Workbook
from openpyxl.utils import get_column_letter
from tqdm import tqdm

from Metric import *


warnings.filterwarnings("ignore")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
METRIC_NAMES = (
    "EN", "MI", "SF", "AG", "SD", "CC", "SCD", "VIF",
    "MSE", "PSNR", "Qabf", "Nabf", "SSIM", "MS_SSIM",
    "FMIpixel", "EME",
)


def natsorted(values, key=None):
    """Natural sort without requiring the third-party natsort package."""
    value_key = key or (lambda value: value)

    def natural_key(value):
        text = str(value_key(value)).lower()
        return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]

    return sorted(values, key=natural_key)


def evaluation_one(source_a_name, source_b_name, fused_name):
    fused = np.array(Image.open(fused_name).convert("L"))
    source_a = np.array(Image.open(source_a_name).convert("L"))
    source_b = np.array(Image.open(source_b_name).convert("L"))

    if source_a.shape != source_b.shape or source_a.shape != fused.shape:
        raise ValueError(
            "Image sizes do not match: "
            f"A={source_a.shape}, B={source_b.shape}, fused={fused.shape}; "
            f"files=({source_a_name}, {source_b_name}, {fused_name})"
        )

    fused_int = fused.astype(np.int32)
    fused_float = fused.astype(np.float32)
    source_a_int = source_a.astype(np.int32)
    source_a_float = source_a.astype(np.float32)
    source_b_int = source_b.astype(np.int32)
    source_b_float = source_b.astype(np.float32)

    values = (
        EN_function(fused_int),
        MI_function(source_a_int, source_b_int, fused_int, gray_level=256),
        SF_function(fused_float),
        AG_function(fused_float),
        SD_function(fused_float),
        CC_function(source_a_float, source_b_float, fused_float),
        SCD_function(source_a_float, source_b_float, fused_float),
        VIF_function(source_a_float, source_b_float, fused_float),
        MSE_function(source_a_float, source_b_float, fused_float),
        PSNR_function(source_a_float, source_b_float, fused_float),
        Qabf_function(source_a_float, source_b_float, fused_float),
        Nabf_function(source_a_float, source_b_float, fused_float),
        SSIM_function(source_a_float, source_b_float, fused_float),
        MS_SSIM_function(source_a_float, source_b_float, fused_float),
        FMIpixel_function(source_a_float, source_b_float, fused_float),
        EME_function(fused_float),
    )
    return dict(zip(METRIC_NAMES, values))


def _image_matches(folder, stem):
    return natsorted(
        [
            path for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTS
            and path.stem.lower() == stem.lower()
        ],
        key=lambda path: path.name.lower(),
    )


def _find_unique_image(folder, stem, label):
    matches = _image_matches(folder, stem)
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple {label} images with stem '{stem}' found in {folder}: {matches}"
        )
    return matches[0] if matches else None


def _pair_number(pair_name):
    match = re.search(r"(\d+)$", pair_name)
    return int(match.group(1)) if match else None


def _parse_pair_range(value):
    match = re.fullmatch(r"(\d+)-(\d+)", value.strip())
    if not match:
        raise argparse.ArgumentTypeError(
            "Pair range must use START-END format, for example 1-20."
        )
    start, end = int(match.group(1)), int(match.group(2))
    if start > end:
        raise argparse.ArgumentTypeError("Pair range START must not exceed END.")
    return start, end


def discover_source_pairs(source_root, source_a_stem="A", source_b_stem="B"):
    source_root = Path(source_root)
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source root not found: {source_root}")

    candidate_dirs = [source_root]
    candidate_dirs.extend(path for path in source_root.rglob("*") if path.is_dir())
    candidate_dirs = natsorted(candidate_dirs, key=lambda path: str(path).lower())

    pairs = []
    for folder in candidate_dirs:
        source_a = _find_unique_image(folder, source_a_stem, "source A")
        source_b = _find_unique_image(folder, source_b_stem, "source B")
        if source_a is None and source_b is None:
            continue
        if source_a is None or source_b is None:
            raise FileNotFoundError(
                f"Incomplete pair in {folder}: A={source_a}, B={source_b}"
            )
        pairs.append(
            {
                "name": folder.name,
                "number": _pair_number(folder.name),
                "source_a": source_a,
                "source_b": source_b,
            }
        )

    if not pairs:
        raise RuntimeError(
            f"No source pairs found under {source_root}. Expected files such as "
            f"pair1/{source_a_stem}.jpg and pair1/{source_b_stem}.jpg."
        )

    names = [pair["name"].lower() for pair in pairs]
    if len(names) != len(set(names)):
        raise RuntimeError(f"Duplicate pair directory names found under {source_root}")
    return pairs


def find_fused_image(result_dir, pair):
    result_dir = Path(result_dir)
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    pair_name = pair["name"]
    number = pair["number"]
    search_specs = [
        (result_dir / pair_name, ("fused", "fusion", "fuse", "result")),
    ]

    flat_stems = [pair_name]
    if number is not None:
        flat_stems = [
            f"fuse-{number}", f"fused-{number}", f"fusion-{number}",
            f"fuse_{number}", f"fused_{number}", f"fusion_{number}",
            pair_name, str(number), f"{number:02d}",
        ]
    search_specs.append((result_dir, tuple(flat_stems)))

    for folder, stems in search_specs:
        if not folder.is_dir():
            continue
        for stem in stems:
            match = _find_unique_image(folder, stem, "fused")
            if match is not None:
                return match

    expected = f"fuse-{number}.png" if number is not None else f"{pair_name}.png"
    raise FileNotFoundError(
        f"No fused image found for {pair_name} in {result_dir}. "
        f"Expected a flat file such as {expected}, or {pair_name}/fused.png."
    )


def evaluate_result_dir(source_pairs, result_dir, method_name):
    rows = []
    progress = tqdm(source_pairs, desc=method_name)
    for pair in progress:
        fused = find_fused_image(result_dir, pair)
        progress.set_description(f"{method_name} | {pair['name']}")
        metrics = evaluation_one(pair["source_a"], pair["source_b"], fused)
        rows.append({"pair": pair["name"], "fused": fused, "metrics": metrics})
    return rows


def save_excel(output_path, method_results, with_summary=True):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    workbook = Workbook()
    workbook.remove(workbook.active)
    method_names = list(method_results)
    first_rows = method_results[method_names[0]]
    pair_names = [row["pair"] for row in first_rows]

    for method_name, rows in method_results.items():
        if [row["pair"] for row in rows] != pair_names:
            raise RuntimeError(f"Pair order mismatch for method: {method_name}")

    for metric_name in METRIC_NAMES:
        worksheet = workbook.create_sheet(title=metric_name)
        worksheet.append(["image", *method_names])

        for row_index, pair_name in enumerate(pair_names):
            worksheet.append(
                [
                    pair_name,
                    *[
                        round(
                            float(
                                method_results[method][row_index]["metrics"][metric_name]
                            ),
                            3,
                        )
                        for method in method_names
                    ],
                ]
            )

        if with_summary:
            means = []
            stds = []
            for method in method_names:
                values = np.asarray(
                    [
                        row["metrics"][metric_name]
                        for row in method_results[method]
                    ],
                    dtype=np.float64,
                )
                means.append(round(float(np.mean(values)), 3))
                stds.append(round(float(np.std(values)), 3))
            worksheet.append(["mean", *means])
            worksheet.append(["std", *stds])

        worksheet.column_dimensions["A"].width = 18
        for column_index in range(2, len(method_names) + 2):
            worksheet.column_dimensions[get_column_letter(column_index)].width = 24

    workbook.save(output_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch-evaluate one or more multi-focus fusion result directories."
    )
    parser.add_argument(
        "--source-root",
        required=True,
        help="Root containing pair folders, for example pair1/A.jpg and pair1/B.jpg.",
    )
    parser.add_argument(
        "--result-dir",
        action="append",
        required=True,
        help="Fusion result directory. Repeat this option to compare multiple methods.",
    )
    parser.add_argument(
        "--method-name",
        action="append",
        default=None,
        help="Method label written to Excel. Repeat in the same order as --result-dir.",
    )
    parser.add_argument("--output", required=True, help="Output .xlsx path.")
    parser.add_argument("--source-a-stem", default="A")
    parser.add_argument("--source-b-stem", default="B")
    parser.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help="Fail unless exactly this many source pairs are found.",
    )
    parser.add_argument(
        "--pair-range",
        type=_parse_pair_range,
        default=None,
        help="Evaluate only numbered pairs in this inclusive range, for example 1-20.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Do not append mean/std rows.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    source_pairs = discover_source_pairs(
        args.source_root,
        source_a_stem=args.source_a_stem,
        source_b_stem=args.source_b_stem,
    )
    if args.pair_range is not None:
        start, end = args.pair_range
        source_pairs = [
            pair for pair in source_pairs
            if pair["number"] is not None and start <= pair["number"] <= end
        ]
    if args.expected_count is not None and len(source_pairs) != args.expected_count:
        raise RuntimeError(
            f"Expected {args.expected_count} source pairs, but found {len(source_pairs)}."
        )

    result_dirs = [Path(path) for path in args.result_dir]
    if args.method_name is None:
        method_names = [path.name for path in result_dirs]
    else:
        method_names = args.method_name
        if len(method_names) != len(result_dirs):
            raise ValueError(
                "The number of --method-name values must match "
                "the number of --result-dir values."
            )
    if len(method_names) != len(set(method_names)):
        raise ValueError("Method names must be unique.")

    print(f"Found {len(source_pairs)} source pairs.")
    method_results = {}
    for method_name, result_dir in zip(method_names, result_dirs):
        print(f"Evaluating {method_name}: {result_dir}")
        method_results[method_name] = evaluate_result_dir(
            source_pairs, result_dir, method_name
        )

    save_excel(args.output, method_results, with_summary=not args.no_summary)
    print(f"Done. Metrics saved to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
