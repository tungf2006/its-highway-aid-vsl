"""ITS AID and VSL evaluation metrics engine (TV 5A — Spec §5.6.1)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_auc_score, roc_curve

from src.common.config import SAMPLING_INTERVAL_S, load_config
from src.common.schemas import (
    validate_ground_truth,
    validate_predictions,
    validate_vsl_comparison,
)

_PI_DR_FLOOR: float = 0.001
_PI_FAR_FLOOR: float = 0.01
_PI_MTTD_FLOOR: float = float(SAMPLING_INTERVAL_S) / 2.0
_PI_MTTD_FALLBACK_S: float = 3600.0


def _align_gt_and_pred(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and strictly align ground truth and single-model predictions on composite keys."""
    validate_ground_truth(gt_df)
    validate_predictions(pred_df)

    model_names = pred_df["model_name"].astype(str).unique()
    if len(model_names) != 1:
        raise ValueError(
            f"predictions must contain exactly one model_name for evaluation; got {sorted(model_names.tolist())}"
        )

    merge_keys = ["scenario_id", "timestamp", "pair_id"]
    merged = gt_df.merge(
        pred_df,
        on=merge_keys,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if (merged["_merge"] != "both").any():
        left_only = int((merged["_merge"] == "left_only").sum())
        right_only = int((merged["_merge"] == "right_only").sum())
        raise ValueError(
            "Ground truth and predictions are not aligned on (scenario_id, timestamp, pair_id): "
            f"gt_only={left_only}, pred_only={right_only}"
        )

    return (
        merged.drop(columns=["_merge"])
        .sort_values(["scenario_id", "pair_id", "timestamp"], kind="mergesort")
        .reset_index(drop=True)
    )


def compute_aid_metrics(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact-pair incident-level DR/MTTD, interval FAR, PI, ROC-AUC, and wave FA."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    model_name = str(merged["model_name"].iloc[0])

    pi_weights = load_config()["evaluation"]["pi_weights"]
    n_w = float(pi_weights["n"])
    p_w = float(pi_weights["p"])
    q_w = float(pi_weights["q"])

    # Incident-level DR & MTTD (exact (scenario_id, incident_id, pair_id) match within [start_t, end_t])
    inc_df = merged[merged["is_incident"] == 1]
    total_incidents = 0
    detected_incidents = 0
    detection_delays: list[float] = []

    if not inc_df.empty:
        for _key, grp in inc_df.groupby(["scenario_id", "incident_id", "pair_id"], sort=True):
            total_incidents += 1
            start_t = int(grp["incident_start_t"].iloc[0])
            end_t = int(grp["incident_end_t"].iloc[0])
            hits = grp[
                (grp["timestamp"] >= start_t)
                & (grp["timestamp"] <= end_t)
                & (grp["pred_incident"] == 1)
            ]
            if not hits.empty:
                detected_incidents += 1
                first_alarm_t = int(hits["timestamp"].min())
                detection_delays.append(float(first_alarm_t - start_t))

    dr_pct = (detected_incidents / total_incidents) * 100.0 if total_incidents > 0 else 0.0
    mttd_s: float | None = float(np.mean(detection_delays)) if detection_delays else None

    # Interval-level FAR across all non-incident rows
    non_inc_df = merged[merged["is_incident"] == 0]
    non_inc_intervals = len(non_inc_df)
    false_alarms = int((non_inc_df["pred_incident"] == 1).sum())
    far_pct = (false_alarms / non_inc_intervals) * 100.0 if non_inc_intervals > 0 else 0.0

    # Performance Index (lower is better; floor zero terms to avoid PI collapsing to 0)
    dr_term = max((100.0 - dr_pct) / 100.0, _PI_DR_FLOOR) ** n_w
    far_term = max(far_pct, _PI_FAR_FLOOR) ** p_w
    mttd_for_pi = (
        _PI_MTTD_FALLBACK_S
        if mttd_s is None
        else max(float(mttd_s), _PI_MTTD_FLOOR)
    )
    pi_val = float(dr_term * far_term * (mttd_for_pi ** q_w))

    # ROC-AUC (None when ground truth is single-class)
    y_true = merged["is_incident"].to_numpy(dtype=int)
    y_score = merged["score"].to_numpy(dtype=float)
    roc_auc: float | None = (
        float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) >= 2 else None
    )

    # Compression-wave false alarms (non-incident wave rows with confirmed alarm)
    wave_false_alarms = int(
        (
            (merged["is_compression_wave"] == 1)
            & (merged["is_incident"] == 0)
            & (merged["pred_incident"] == 1)
        ).sum()
    )

    return {
        "model_name": model_name,
        "total_incidents": total_incidents,
        "detected_incidents": detected_incidents,
        "false_alarms": false_alarms,
        "non_incident_intervals": non_inc_intervals,
        "DR_pct": float(dr_pct),
        "FAR_pct": float(far_pct),
        "MTTD_s": mttd_s,
        "PI": pi_val,
        "ROC_AUC": roc_auc,
        "wave_false_alarms": wave_false_alarms,
    }


def compute_roc_data(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (fpr, tpr, auc_value) for plotting multi-model ROC curves."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    y_true = merged["is_incident"].to_numpy(dtype=int)
    y_score = merged["score"].to_numpy(dtype=float)

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "Cannot compute ROC curve: ground truth must contain both positive and negative classes"
        )

    fpr, tpr, _thresholds = roc_curve(y_true, y_score)
    auc_val = float(auc(fpr, tpr))
    return fpr, tpr, auc_val


def _sum_final_corridor_delay(group_df: pd.DataFrame) -> float:
    """Take max across stations at each timestamp, then sum each scenario's final cumulative delay."""
    corridor_by_ts = group_df.groupby(["scenario_id", "timestamp"], sort=True)[
        "total_delay_veh_hr"
    ].max()
    final_per_scenario = corridor_by_ts.groupby(level="scenario_id").last()
    return float(final_per_scenario.sum())


def _reduction_pct(baseline: float, treatment: float) -> float:
    """Return positive percentage reduction when treatment < baseline."""
    if baseline <= 0.0:
        return 0.0
    return float(((baseline - treatment) / baseline) * 100.0)


def compute_vsl_kpi_summary(vsl_df: pd.DataFrame) -> dict[str, Any]:
    """Compute baseline (vsl_enabled=0) vs treatment (vsl_enabled=1) VSL KPIs and positive reductions."""
    validate_vsl_comparison(vsl_df)

    present_groups = set(vsl_df["vsl_enabled"].astype(int).unique().tolist())
    if present_groups != {0, 1}:
        raise ValueError(
            "vsl_comparison must include both vsl_enabled=0 and vsl_enabled=1 groups; "
            f"got {sorted(present_groups)}"
        )

    no_vsl = vsl_df[vsl_df["vsl_enabled"] == 0]
    with_vsl = vsl_df[vsl_df["vsl_enabled"] == 1]

    delay_no_vsl = _sum_final_corridor_delay(no_vsl)
    delay_vsl = _sum_final_corridor_delay(with_vsl)

    hb_no_vsl = int(no_vsl["hard_braking_count"].sum())
    hb_vsl = int(with_vsl["hard_braking_count"].sum())

    max_queue_no_vsl = float(no_vsl["queue_length_m"].max())
    max_queue_vsl = float(with_vsl["queue_length_m"].max())

    mean_speed_no_vsl = float(no_vsl["mean_speed_kmh"].mean())
    mean_speed_vsl = float(with_vsl["mean_speed_kmh"].mean())

    return {
        "delay_no_vsl_veh_hr": delay_no_vsl,
        "delay_vsl_veh_hr": delay_vsl,
        "delay_reduction_pct": _reduction_pct(delay_no_vsl, delay_vsl),
        "hard_braking_no_vsl": hb_no_vsl,
        "hard_braking_vsl": hb_vsl,
        "hard_braking_reduction_pct": _reduction_pct(float(hb_no_vsl), float(hb_vsl)),
        "max_queue_no_vsl_m": max_queue_no_vsl,
        "max_queue_vsl_m": max_queue_vsl,
        "max_queue_reduction_pct": _reduction_pct(max_queue_no_vsl, max_queue_vsl),
        "mean_speed_no_vsl_kmh": mean_speed_no_vsl,
        "mean_speed_vsl_kmh": mean_speed_vsl,
    }
