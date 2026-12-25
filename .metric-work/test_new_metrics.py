from pathlib import Path
from time import perf_counter

import numpy as np

from eval_multi_method import evaluation_one


root = Path("E:/Multi-Fusion_EvaluateMetric/dataset/\u677e\u830e-15")
started = perf_counter()
metrics = evaluation_one(
    root / "input" / "pair1" / "A.tif",
    root / "input" / "pair1" / "B.tif",
    root / "output" / "ours" / "fuse-1.png",
)
print(metrics)
print(f"SECONDS={perf_counter() - started:.3f}")
print(f"FINITE={all(np.isfinite(list(metrics.values())))}")
