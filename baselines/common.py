from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImagePair:
    key: str
    image_a: Path
    image_b: Path


def _natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.casefold()
            for part in re.split(r"(\d+)", value)]


def _pair_role(stem: str) -> tuple[str, str] | None:
    lowered = stem.casefold()
    if lowered in {"a", "b"}:
        return "", lowered
    match = re.match(r"^(.*?)(?:[-_])([ab])$", lowered)
    if match:
        return match.group(1), match.group(2)
    return None


def discover_pairs(input_dir: str | Path) -> list[ImagePair]:
    root = Path(input_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {root}")

    manifest_path = root / "pairs.json"
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        records = payload.get("pairs") if isinstance(payload, dict) else None
        if not isinstance(records, list) or not records:
            raise ValueError(f"Invalid or empty pair manifest: {manifest_path}")
        pairs = []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"Invalid pair record in {manifest_path}")
            key = str(record["key"])
            image_a = (root / str(record["image_a"])).resolve()
            image_b = (root / str(record["image_b"])).resolve()
            if not image_a.is_file() or not image_b.is_file():
                raise FileNotFoundError(f"Missing image for pair {key}: {image_a}, {image_b}")
            pairs.append(ImagePair(key=key, image_a=image_a, image_b=image_b))
        pairs.sort(key=lambda pair: _natural_key(pair.key))
        return pairs

    grouped: dict[tuple[Path, str], dict[str, Path]] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.casefold() not in IMAGE_EXTENSIONS:
            continue
        role = _pair_role(path.stem)
        if role is None:
            continue
        prefix, side = role
        slot = grouped.setdefault((path.parent, prefix), {})
        if side in slot:
            raise ValueError(
                f"Duplicate {side.upper()} image in {path.parent}: "
                f"{slot[side].name}, {path.name}"
            )
        slot[side] = path

    pairs: list[ImagePair] = []
    incomplete: list[str] = []
    for (directory, prefix), sides in grouped.items():
        if set(sides) != {"a", "b"}:
            missing = "B" if "a" in sides else "A"
            incomplete.append(f"{directory} (missing {missing})")
            continue

        relative = directory.relative_to(root)
        parts = list(relative.parts)
        if prefix:
            parts.append(prefix)
        if not parts:
            parts.append(root.name)
        key = "__".join(parts)
        pairs.append(ImagePair(key=key, image_a=sides["a"], image_b=sides["b"]))

    if incomplete:
        raise ValueError("Incomplete image pairs:\n  " + "\n  ".join(incomplete))
    if not pairs:
        raise ValueError(
            f"No A/B image pairs found under {root}. Expected pairN/A.jpg and pairN/B.jpg."
        )

    pairs.sort(key=lambda pair: _natural_key(pair.key))
    keys = [pair.key.casefold() for pair in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("Output names are not unique after recursive pair discovery.")
    return pairs


def load_gray(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def load_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def ensure_same_shape(image_a: np.ndarray, image_b: np.ndarray, pair: ImagePair) -> None:
    if image_a.shape != image_b.shape:
        raise ValueError(
            f"Pair {pair.key} has different image sizes: "
            f"A={image_a.shape}, B={image_b.shape}"
        )


def save_gray(path: str | Path, image: np.ndarray) -> None:
    array = np.asarray(image, dtype=np.float32)
    array = np.clip(array, 0.0, 1.0)
    output = np.rint(array * 255.0).astype(np.uint8)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output, mode="L").save(destination)


def save_rgb(path: str | Path, image: np.ndarray) -> None:
    array = np.asarray(image, dtype=np.float32)
    array = np.clip(array, 0.0, 1.0)
    output = np.rint(array * 255.0).astype(np.uint8)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output, mode="RGB").save(destination)


def minmax_normalize(image: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    low = float(array.min())
    high = float(array.max())
    return (array - low) / (high - low + epsilon)


def output_path(output_dir: str | Path, pair: ImagePair) -> Path:
    return Path(output_dir).expanduser().resolve() / f"{pair.key}.png"


def write_manifest(
    output_dir: str | Path,
    method: str,
    weights: str | Path,
    records: Sequence[tuple[ImagePair, Path]],
    extra: dict[str, object] | None = None,
) -> None:
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "method": method,
        "weights": str(Path(weights).expanduser().resolve()),
        "count": len(records),
        "images": [
            {
                "key": pair.key,
                "image_a": str(pair.image_a),
                "image_b": str(pair.image_b),
                "fused": str(fused),
            }
            for pair, fused in records
        ],
    }
    if extra:
        payload["settings"] = extra
    with (destination / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def existing_file(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def choose_torch_device(torch_module: object, requested: str):
    torch = torch_module
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
    return torch.device(requested)


def load_torch_checkpoint(torch_module: object, path: str | Path, device: object):
    torch = torch_module
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def strip_module_prefix(state_dict: dict[str, object]) -> dict[str, object]:
    if state_dict and all(key.startswith("module.") for key in state_dict):
        return {key[7:]: value for key, value in state_dict.items()}
    return state_dict


def print_progress(index: int, total: int, pair: ImagePair, destination: Path) -> None:
    print(f"[{index}/{total}] {pair.key} -> {destination}", flush=True)
