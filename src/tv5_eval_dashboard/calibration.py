"""Probability calibration diagnostics and post-hoc threshold optimization for AID (Phase 4A)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.tv5_eval_dashboard.metrics import _align_gt_and_pred, compute_aid_metrics

_VALID_OBJECTIVES: frozenset[str] = frozenset({"f1", "youden", "pi"})


def _extract_unit_scores(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    require_unit_interval: bool = True,
) -> tuple[pd.DataFrame, str, np.ndarray, np.ndarray]:
    """Align GT & predictions and validate finite (and optionally [0, 1]) scores."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    model_name = str(merged["model_name"].iloc[0])
    y_true = merged["is_incident"].to_numpy(dtype=float)
    scores = merged["score"].to_numpy(dtype=float)

    if not np.all(np.isfinite(scores)):
        raise ValueError(f"Non-finite scores detected for model {model_name!r}.")
    if require_unit_interval and (float(np.min(scores)) < 0.0 or float(np.max(scores)) > 1.0):
        raise ValueError(
            f"Scores for model {model_name!r} fall outside [0, 1] "
            f"(min={float(np.min(scores)):.4f}, max={float(np.max(scores)):.4f}); "
            "probability calibration requires unit-interval scores."
        )
    return merged, model_name, y_true, scores


def compute_calibration_metrics(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    n_bins: int = 10,
    require_unit_interval: bool = True,
) -> dict[str, Any]:
    """Compute Brier score, ECE, MCE, and equal-width reliability bins on score in [0, 1]."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2; got {n_bins}")

    _merged, model_name, y_true, scores = _extract_unit_scores(
        gt_df,
        pred_df,
        require_unit_interval=require_unit_interval,
    )
    n_samples = int(len(scores))
    brier_score = float(np.mean((scores - y_true) ** 2))
    positive_rate = float(np.mean(y_true))
    mean_confidence = float(np.mean(scores))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0

    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (scores >= lo) & (scores <= hi)
        else:
            mask = (scores >= lo) & (scores < hi)
        count = int(np.sum(mask))
        if count > 0:
            bin_conf = float(np.mean(scores[mask]))
            bin_acc = float(np.mean(y_true[mask]))
            gap = abs(bin_acc - bin_conf)
            ece += (count / n_samples) * gap
            mce = max(mce, gap)
        else:
            bin_conf = 0.0
            bin_acc = 0.0
            gap = 0.0

        bins.append(
            {
                "bin_idx": idx,
                "bin_lower": lo,
                "bin_upper": hi,
                "count": count,
                "mean_confidence": bin_conf,
                "empirical_accuracy": bin_acc,
                "abs_gap": float(gap),
            }
        )

    return {
        "model_name": model_name,
        "n_samples": n_samples,
        "n_bins": int(n_bins),
        "positive_rate": positive_rate,
        "mean_confidence": mean_confidence,
        "brier_score": brier_score,
        "ece": float(ece),
        "mce": float(mce),
        "bins": bins,
    }


def _evaluate_threshold_row(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    objective: str,
) -> dict[str, Any]:
    """Compute binary classification metrics (and optional ITS PI) at a single score threshold."""
    y_pred = (scores >= threshold).astype(int)
    pos = y_true == 1.0
    neg = ~pos

    tp = int(np.sum(pos & (y_pred == 1)))
    fp = int(np.sum(neg & (y_pred == 1)))
    tn = int(np.sum(neg & (y_pred == 0)))
    fn = int(np.sum(pos & (y_pred == 0)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    youden = recall - fpr

    row: dict[str, Any] = {
        "threshold": float(threshold),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "youden": float(youden),
    }
    if objective == "pi":
        thr_pred = pred_df.copy()
        thr_pred["pred_incident"] = (thr_pred["score"].to_numpy(dtype=float) >= threshold).astype(int)
        thr_pred["alarm_state"] = np.where(thr_pred["pred_incident"] == 1, 2, 0).astype(int)
        metrics = compute_aid_metrics(gt_df, thr_pred)
        row["pi"] = float(metrics["PI"])
        row["dr_pct"] = float(metrics["DR_pct"])
        row["far_pct"] = float(metrics["FAR_pct"])
        row["objective_value"] = float(metrics["PI"])
    elif objective == "youden":
        row["objective_value"] = float(youden)
    else:
        row["objective_value"] = float(f1)

    return row


def optimize_decision_threshold(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    objective: str = "f1",
    grid_size: int = 51,
) -> dict[str, Any]:
    """Scan probability thresholds in [0, 1] to optimize 'f1', 'youden', or ITS 'pi' post-hoc."""
    if objective not in _VALID_OBJECTIVES:
        raise ValueError(f"Unsupported objective {objective!r}; expected one of {sorted(_VALID_OBJECTIVES)}.")
    if grid_size < 5:
        raise ValueError(f"grid_size must be >= 5; got {grid_size}")

    merged, model_name, y_true, scores = _extract_unit_scores(
        gt_df,
        pred_df,
        require_unit_interval=True,
    )
    aligned_pred = merged[
        ["scenario_id", "timestamp", "pair_id", "model_name", "alarm_state", "pred_incident", "score"]
    ].copy()

    grid = np.linspace(0.0, 1.0, grid_size)
    if not np.any(np.isclose(grid, 0.5)):
        grid = np.sort(np.append(grid, 0.5))

    curve: list[dict[str, Any]] = [
        _evaluate_threshold_row(gt_df, aligned_pred, y_true, scores, float(thr), objective=objective)
        for thr in grid
    ]

    default_050 = min(curve, key=lambda r: abs(float(r["threshold"]) - 0.5))
    if objective == "pi":
        optimal = min(curve, key=lambda r: (float(r["objective_value"]), abs(float(r["threshold"]) - 0.5)))
    else:
        optimal = max(curve, key=lambda r: (float(r["objective_value"]), -abs(float(r["threshold"]) - 0.5)))

    return {
        "model_name": model_name,
        "objective": objective,
        "best_threshold": float(optimal["threshold"]),
        "best_objective_value": float(optimal["objective_value"]),
        "default_050": default_050,
        "optimal": optimal,
        "curve": curve,
    }
