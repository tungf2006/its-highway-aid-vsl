"""PI-ranked threshold grid search for the California AID family (Spec §5.4)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import pandas as pd

from src.tv3_california.algorithms import (
    California7Detector,
    California8Detector,
    CaliforniaOriginalDetector,
)
from src.tv5_eval_dashboard.metrics import compute_aid_metrics

GRID_SEARCH_COLUMNS: list[str] = [
    "variant",
    "T1",
    "T2",
    "T3",
    "DR_pct",
    "FAR_pct",
    "MTTD_s",
    "PI",
    "ROC_AUC",
    "wave_false_alarms",
]

_DETECTOR_REGISTRY = {
    "cal_orig": CaliforniaOriginalDetector,
    "cal_7": California7Detector,
    "cal_8": California8Detector,
}

_DEFAULT_GRIDS: dict[str, tuple[list[float], list[float], list[float]]] = {
    "cal_orig": ([6.0, 8.0, 10.0], [0.25, 0.30, 0.35], [0.10, 0.15, 0.20]),
    "cal_7": ([6.0, 8.0, 10.0], [0.25, 0.30, 0.35], [18.0, 20.0, 25.0]),
    "cal_8": ([8.0, 10.0, 12.0], [0.25, 0.30, 0.35], [20.0, 25.0, 30.0]),
}


def grid_search_california(
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    variant: str = "cal_8",
    t1_grid: Sequence[float] | None = None,
    t2_grid: Sequence[float] | None = None,
    t3_grid: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Evaluate (T1, T2, T3) threshold combinations and rank ascending by (PI, FAR_pct, MTTD_s)."""
    if variant not in _DETECTOR_REGISTRY:
        valid = sorted(_DETECTOR_REGISTRY.keys())
        raise ValueError(f"Unknown California variant '{variant}'; expected one of {valid}")

    default_t1, default_t2, default_t3 = _DEFAULT_GRIDS[variant]
    t1_vals = [float(v) for v in (default_t1 if t1_grid is None else t1_grid)]
    t2_vals = [float(v) for v in (default_t2 if t2_grid is None else t2_grid)]
    t3_vals = [float(v) for v in (default_t3 if t3_grid is None else t3_grid)]

    if not t1_vals or not t2_vals or not t3_vals:
        raise ValueError("t1_grid, t2_grid, and t3_grid must all be non-empty")

    detector_cls = _DETECTOR_REGISTRY[variant]
    rows: list[dict[str, Any]] = []

    for t1, t2, t3 in itertools.product(t1_vals, t2_vals, t3_vals):
        detector = detector_cls(t1=t1, t2=t2, t3=t3)
        pred_df = detector.detect_batch(sensor_df)
        metrics = compute_aid_metrics(gt_df, pred_df)
        rows.append(
            {
                "variant": variant,
                "T1": t1,
                "T2": t2,
                "T3": t3,
                "DR_pct": metrics["DR_pct"],
                "FAR_pct": metrics["FAR_pct"],
                "MTTD_s": metrics["MTTD_s"],
                "PI": metrics["PI"],
                "ROC_AUC": metrics["ROC_AUC"],
                "wave_false_alarms": metrics["wave_false_alarms"],
            }
        )

    rows.sort(
        key=lambda r: (
            float(r["PI"]),
            float(r["FAR_pct"]),
            math.inf if r["MTTD_s"] is None else float(r["MTTD_s"]),
        )
    )
    return pd.DataFrame(rows, columns=GRID_SEARCH_COLUMNS)
