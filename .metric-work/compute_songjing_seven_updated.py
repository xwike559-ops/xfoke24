from __future__ import annotations

import json
import sys
from pathlib import Path


METRIC_CODE_DIR = Path(
    r"E:\Multi-Fusion_EvaluateMetric\fusion_metric-main\fusion_metric-main\Metric_Python"
)
DATASET_ROOT = Path("E:/Multi-Fusion_EvaluateMetric/dataset/\u677e\u830e-15")
SOURCE_ROOT = DATASET_ROOT / "input"
RESULT_ROOT = DATASET_ROOT / "output"
OUTPUT_JSON = (
    Path(__file__).resolve().parents[1]
    / ".codex-spreadsheet"
    / "output"
    / "songjing_seven_updated_metrics.json"
)
METHODS = (
    "DATFuse",
    "DenseFuse",
    "RFN-Nest",
    "SwinFusion",
    "U2Fusion",
    "LRRNet",
    "Ours",
)
RESULT_DIRS = {
    "DATFuse": RESULT_ROOT / "DATFuse",
    "DenseFuse": RESULT_ROOT / "DenseFuse",
    "RFN-Nest": RESULT_ROOT / "RFN-Nest",
    "SwinFusion": RESULT_ROOT / "SwinFusion",
    "U2Fusion": RESULT_ROOT / "U2Fusion",
    "LRRNet": RESULT_ROOT / "LRRNet",
    "Ours": RESULT_ROOT / "ours",
}

sys.path.insert(0, str(METRIC_CODE_DIR))

from eval_multi_method import (  # noqa: E402
    METRIC_NAMES,
    discover_source_pairs,
    evaluate_result_dir,
    find_fused_image,
)


def main() -> None:
    source_pairs = discover_source_pairs(SOURCE_ROOT)
    if len(source_pairs) != 15:
        raise RuntimeError(f"Expected 15 source pairs, found {len(source_pairs)}")

    for method in METHODS:
        for pair in source_pairs:
            find_fused_image(RESULT_DIRS[method], pair)

    payload: dict[str, object] = {
        "dataset": "松茎-15",
        "source_root": str(SOURCE_ROOT),
        "methods": list(METHODS),
        "metrics": list(METRIC_NAMES),
        "pairs": [pair["name"] for pair in source_pairs],
        "results": {},
        "definitions": {
            "FMIpixel": "FAST-FMI raw-pixel feature, overlapping 3x3 windows",
            "EME": "Robust EME, 8x8 blocks, local P95/P5, epsilon=1 on 8-bit scale",
        },
    }
    results: dict[str, object] = payload["results"]  # type: ignore[assignment]
    for index, method in enumerate(METHODS, start=1):
        print(f"[{index}/{len(METHODS)}] Evaluating {method}", flush=True)
        rows = evaluate_result_dir(source_pairs, RESULT_DIRS[method], method)
        results[method] = {
            row["pair"]: {
                metric: float(row["metrics"][metric]) for metric in METRIC_NAMES
            }
            for row in rows
        }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Metrics JSON saved to: {OUTPUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
