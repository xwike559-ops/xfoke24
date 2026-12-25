from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from common import ImagePair, discover_pairs


BASELINES_DIR = Path(__file__).resolve().parent
OFFICIAL_DIR = BASELINES_DIR / "official"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare lightweight Lytro input views for official baselines.")
    parser.add_argument("--input-dir", required=True, help="Directory containing pairN/A.* and pairN/B.*")
    parser.add_argument("--name", default="lytro20", help="Name of the prepared evaluation set")
    parser.add_argument(
        "--methods",
        nargs="+",
        help="Only prepare the named baselines. By default all integrated models are prepared.",
    )
    return parser.parse_args()


def pair_number(pair: ImagePair, fallback: int) -> int:
    digits = "".join(character for character in pair.key if character.isdigit())
    return int(digits) if digits else fallback


def link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def relative_text(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def layouts(name: str):
    return {
        "DeepM2CDL": lambda number: (
            Path("test_A/source_A") / f"lytro-{number:02d}-A.jpg",
            Path("test_B/source_B") / f"lytro-{number:02d}-B.jpg",
        ),
        "DenseFuse": lambda number: (
            Path("images/MF_images/color") / f"lytro-{number:02d}-A.jpg",
            Path("images/MF_images/color") / f"lytro-{number:02d}-B.jpg",
        ),
        "RFN-Nest": lambda number: (
            Path("images") / name / "ir" / f"{number}.jpg",
            Path("images") / name / "vis" / f"{number}.jpg",
        ),
        "SwinFusion": lambda number: (
            Path("Dataset/testsets") / name / "A_Y" / f"{number}.jpg",
            Path("Dataset/testsets") / name / "B_Y" / f"{number}.jpg",
        ),
        "DATFuse": lambda number: (
            Path("source images") / name / "ir" / f"{number}.jpg",
            Path("source images") / name / "vi" / f"{number}.jpg",
        ),
        "U2Fusion": lambda number: (
            Path("test_imgs/multi-focus") / name / "far" / f"{number}.jpg",
            Path("test_imgs/multi-focus") / name / "near" / f"{number}.jpg",
        ),
        "LRRNet": lambda number: (
            Path("images") / name / "ir" / f"{number}.jpg",
            Path("images") / name / "vis" / f"{number}.jpg",
        ),
    }


def main() -> None:
    args = parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in {".", ".."}:
        raise ValueError("--name must be one safe directory name, not a path")

    pairs = discover_pairs(args.input_dir)
    available_layouts = layouts(args.name)
    selected_methods = args.methods or list(available_layouts)
    unknown_methods = sorted(set(selected_methods) - set(available_layouts))
    if unknown_methods:
        raise ValueError(
            "Unknown methods: " + ", ".join(unknown_methods)
            + ". Available methods: " + ", ".join(available_layouts)
        )

    numbered_pairs = [(pair_number(pair, index), pair) for index, pair in enumerate(pairs, start=1)]
    numbers = [number for number, _ in numbered_pairs]
    if len(numbers) != len(set(numbers)):
        raise ValueError("Multiple input pairs resolve to the same numeric output name")

    modes: set[str] = set()

    for method in selected_methods:
        layout = available_layouts[method]
        root = OFFICIAL_DIR / method / "evaluation" / args.name
        manifest_records = []
        for number, pair in numbered_pairs:
            relative_a, relative_b = layout(number)
            target_a = root / relative_a
            target_b = root / relative_b
            modes.add(link_or_copy(pair.image_a, target_a))
            modes.add(link_or_copy(pair.image_b, target_b))
            manifest_records.append(
                {
                    "key": f"pair{number}",
                    "image_a": relative_text(target_a, root),
                    "image_b": relative_text(target_b, root),
                }
            )

        root.mkdir(parents=True, exist_ok=True)
        with (root / "pairs.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "dataset": args.name,
                    "source": str(Path(args.input_dir).expanduser().resolve()),
                    "method": method,
                    "count": len(manifest_records),
                    "pairs": manifest_records,
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )
        print(f"{method}: {len(manifest_records)} pairs -> {root}")

    print(f"prepared_count={len(numbered_pairs)}")
    print("storage mode: " + ", ".join(sorted(modes)))


if __name__ == "__main__":
    main()
