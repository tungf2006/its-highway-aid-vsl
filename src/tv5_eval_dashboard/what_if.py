"""Interactive What-If threshold tuning engine for California AID & ML models (2C)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.common.schemas import validate_ground_truth, validate_predictions, validate_sensor_data
from src.tv3_california.algorithms import (
    California7Detector,
    California8Detector,
    CaliforniaOriginalDetector,
)
from src.tv5_eval_dashboard.metrics import compute_aid_metrics, compute_confusion_matrix


def _build_operating_point(cm: dict[str, int], label: str) -> dict[str, Any]:
    tp = int(cm["TP"])
    fp = int(cm["FP"])
    tn = int(cm["TN"])
    fn = int(cm["FN"])
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    return {
        "fpr": fpr,
        "tpr": tpr,
        "precision": precision,
        "recall": tpr,
        "label": label,
    }


def evaluate_california_what_if(
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    *,
    model_name: str = "cal_8",
    t1: float,
    t2: float,
    t3: float,
    t4: float | None = None,
    t5: float | None = None,
    persistence_steps: int = 2,
    suppression_steps: int = 10,
) -> dict[str, Any]:
    """Re-run a California detector with custom thresholds and return metrics, CM, and op-point."""
    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)

    detector: CaliforniaOriginalDetector | California7Detector | California8Detector
    if model_name == "cal_orig":
        detector = CaliforniaOriginalDetector(t1=t1, t2=t2, t3=t3)
        op_label = f"Cal Orig (T1={t1:.1f}, T2={t2:.2f}, T3={t3:.2f})"
    elif model_name == "cal_7":
        detector = California7Detector(
            t1=t1,
            t2=t2,
            t3=t3,
            persistence_steps=int(persistence_steps),
        )
        op_label = f"Cal #7 (T1={t1:.1f}, T2={t2:.2f}, T3={t3:.1f}, p={int(persistence_steps)})"
    elif model_name == "cal_8":
        detector = California8Detector(
            t1=t1,
            t2=t2,
            t3=t3,
            t4=t4,
            t5=t5,
            persistence_steps=int(persistence_steps),
            suppression_steps=int(suppression_steps),
        )
        op_label = f"Cal #8 (T1={t1:.1f}, T2={t2:.2f}, T3={t3:.1f}, p={int(persistence_steps)})"
    else:
        raise ValueError(
            f"Unsupported California model_name: {model_name!r}; expected 'cal_orig', 'cal_7', or 'cal_8'."
        )

    pred_df = detector.detect_batch(sensor_df)
    metrics = compute_aid_metrics(gt_df, pred_df)
    cm = compute_confusion_matrix(gt_df, pred_df)
    operating_point = _build_operating_point(cm, label=op_label)
    return {
        "pred_df": pred_df,
        "metrics": metrics,
        "cm": cm,
        "operating_point": operating_point,
    }


def evaluate_ml_threshold_what_if(
    gt_df: pd.DataFrame,
    base_pred_df: pd.DataFrame,
    *,
    prob_threshold: float,
    persistence_steps: int = 2,
) -> dict[str, Any]:
    """Re-apply causal probability threshold & persistence filtering on precomputed ML scores."""
    validate_ground_truth(gt_df)
    validate_predictions(base_pred_df)

    if not (0.0 <= prob_threshold <= 1.0):
        raise ValueError(f"prob_threshold must be within [0.0, 1.0]; got {prob_threshold}")
    if persistence_steps < 1:
        raise ValueError(f"persistence_steps must be >= 1; got {persistence_steps}")

    p_steps = int(persistence_steps)
    ordered = base_pred_df.sort_values(by=["scenario_id", "pair_id", "timestamp"], kind="mergesort").copy()

    alarm_states: list[int] = []
    pred_incidents: list[int] = []

    for _key, grp in ordered.groupby(["scenario_id", "pair_id"], sort=False):
        streak = 0
        for score in grp["score"].to_numpy(dtype=float):
            if score >= prob_threshold:
                streak += 1
                state = 2 if streak >= p_steps else 1
            else:
                streak = 0
                state = 0
            alarm_states.append(state)
            pred_incidents.append(1 if state == 2 else 0)

    ordered["alarm_state"] = alarm_states
    ordered["pred_incident"] = pred_incidents
    ordered = ordered.reset_index(drop=True)
    validate_predictions(ordered)

    model_name = str(ordered["model_name"].iloc[0])
    metrics = compute_aid_metrics(gt_df, ordered)
    cm = compute_confusion_matrix(gt_df, ordered)
    op_label = f"{model_name.upper()} (p≥{prob_threshold:.2f}, k={p_steps})"
    operating_point = _build_operating_point(cm, label=op_label)

    return {
        "pred_df": ordered,
        "metrics": metrics,
        "cm": cm,
        "operating_point": operating_point,
    }
