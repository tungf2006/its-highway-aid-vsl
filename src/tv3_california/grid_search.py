"""TV 3: Grid Search optimizer for California thresholds (T1, T2, T3) minimizing PI."""

from __future__ import annotations

from itertools import product
from typing import Any

import pandas as pd

from src.tv3_california.algorithms import California7Detector, California8Detector, CaliforniaOriginalDetector
from src.tv5_eval_dashboard.metrics import compute_aid_metrics


def grid_search_california(
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    variant: str = "cal_8",
    t1_grid: list[float] | None = None,
    t2_grid: list[float] | None = None,
    t3_grid: list[float] | None = None,
) -> pd.DataFrame:
    """Evaluate Cartesian product of (T1, T2, T3) and rank by lowest Performance Index (PI)."""
    t1_vals = t1_grid or [6.0, 8.0, 10.0, 12.0]
    t2_vals = t2_grid or [0.25, 0.30, 0.35, 0.40]
    t3_vals = t3_grid or ([0.10, 0.15, 0.20] if variant == "cal_orig" else [18.0, 22.0, 26.0])

    records: list[dict[str, Any]] = []
    for t1, t2, t3 in product(t1_vals, t2_vals, t3_vals):
        if variant == "cal_orig":
            detector = CaliforniaOriginalDetector(t1=t1, t2=t2, t3=t3)
        elif variant == "cal_7":
            detector = California7Detector(t1=t1, t2=t2, t3=t3)
        elif variant == "cal_8":
            detector = California8Detector(t1=t1, t2=t2, t3=t3)
        else:
            raise ValueError(f"Unsupported variant '{variant}'.")

        preds = detector.detect_batch(sensor_df)
        metrics = compute_aid_metrics(gt_df, preds)
        records.append({"variant": variant, "T1": t1, "T2": t2, "T3": t3, **metrics})

    results = pd.DataFrame(records).sort_values(["PI", "FAR", "MTTD_s"], ascending=[True, True, True])
    return results.reset_index(drop=True)
