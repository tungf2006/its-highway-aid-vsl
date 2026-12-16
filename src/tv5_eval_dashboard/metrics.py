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
    validate_sensor_data,
    validate_vsl_comparison,
)

_PI_DR_FLOOR: float = 0.001
_PI_FAR_FLOOR: float = 0.01
_PI_MTTD_FLOOR: float = float(SAMPLING_INTERVAL_S) / 2.0
_PI_MTTD_FALLBACK_S: float = 3600.0

_SCENARIO_GROUP_ORDER: tuple[str, ...] = ("vn_standard", "vn_bad", "unknown")
_INCIDENT_TYPE_ORDER: tuple[str, ...] = ("breakdown_1lane", "accident_2lanes")
_FLOW_LEVEL_ORDER: tuple[str, ...] = ("low", "medium", "high", "unknown")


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


def _compute_confusion_matrix_counts(merged: pd.DataFrame) -> dict[str, int]:
    """Compute interval-pair level confusion matrix counts from aligned GT and predictions."""
    is_inc = merged["is_incident"] == 1
    pred_inc = merged["pred_incident"] == 1
    return {
        "TP": int((is_inc & pred_inc).sum()),
        "FP": int((~is_inc & pred_inc).sum()),
        "TN": int((~is_inc & ~pred_inc).sum()),
        "FN": int((is_inc & ~pred_inc).sum()),
    }


def _compute_aid_metrics_from_aligned(
    merged: pd.DataFrame,
    model_name: str,
    pi_weights: dict[str, Any],
) -> dict[str, Any]:
    """Compute AID metrics and confusion matrix counts from pre-aligned GT & prediction rows."""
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

    # Interval-pair confusion matrix & FAR across all non-incident rows
    cm = _compute_confusion_matrix_counts(merged)
    non_inc_intervals = cm["FP"] + cm["TN"]
    false_alarms = cm["FP"]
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
        "TP": cm["TP"],
        "FP": cm["FP"],
        "TN": cm["TN"],
        "FN": cm["FN"],
        "DR_pct": float(dr_pct),
        "FAR_pct": float(far_pct),
        "MTTD_s": mttd_s,
        "PI": pi_val,
        "ROC_AUC": roc_auc,
        "wave_false_alarms": wave_false_alarms,
    }


def compute_confusion_matrix(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, int]:
    """Compute interval-pair level confusion matrix counts (TP, FP, TN, FN)."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    return _compute_confusion_matrix_counts(merged)


def compute_aid_metrics(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact-pair incident-level DR/MTTD, interval FAR, CM, PI, ROC-AUC, and wave FA."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    model_name = str(merged["model_name"].iloc[0])
    pi_weights = load_config()["evaluation"]["pi_weights"]
    return _compute_aid_metrics_from_aligned(merged, model_name=model_name, pi_weights=pi_weights)


def _classify_scenario_group(scenario_id: str) -> str:
    """Classify scenario_id into vn_standard, vn_bad, or unknown."""
    if scenario_id == "vn_standard" or scenario_id.startswith("vn_standard_"):
        return "vn_standard"
    if scenario_id == "vn_bad" or scenario_id.startswith("vn_bad_"):
        return "vn_bad"
    return "unknown"


def _classify_flow_level(
    scenario_id: str,
    sensor_mean_flows: dict[str, float] | None,
    demand_levels_vph: dict[str, Any],
) -> str:
    """Classify traffic flow level using scenario_id token first, then sensor mean flow fallback."""
    tokens = scenario_id.split("_")
    for level in ("low", "medium", "high"):
        if level in tokens:
            return level

    if sensor_mean_flows is not None and scenario_id in sensor_mean_flows:
        mean_flow = sensor_mean_flows[scenario_id]
        configured_levels = {
            str(level): float(vph)
            for level, vph in demand_levels_vph.items()
            if str(level) in ("low", "medium", "high")
        }
        if configured_levels:
            # Break exact midpoint ties toward higher demand level (matches [2700, 4400) -> medium, >= 4400 -> high)
            return min(
                configured_levels.items(),
                key=lambda item: (abs(mean_flow - item[1]), -item[1]),
            )[0]

    return "unknown"


def _infer_incident_type_from_scenario_id(scenario_id: str) -> str:
    """Fallback incident type inference from scenario_id suffix/tokens when scenario has 0 positive rows."""
    tokens = scenario_id.split("_")
    if "acc2" in tokens or scenario_id == "accident_2lanes" or scenario_id.endswith("_accident_2lanes"):
        return "accident_2lanes"
    if "brk1" in tokens or scenario_id == "breakdown_1lane" or scenario_id.endswith("_breakdown_1lane"):
        return "breakdown_1lane"
    return "none"


def _build_incident_type_slices(merged: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build per-incident-type aligned slices preserving non-incident background intervals per scenario."""
    buckets: dict[str, list[pd.DataFrame]] = {inc_type: [] for inc_type in _INCIDENT_TYPE_ORDER}

    for scenario_id, scn_df in merged.groupby("scenario_id", sort=True):
        scn_str = str(scenario_id)
        pos_df = scn_df[scn_df["is_incident"] == 1]
        if pos_df.empty:
            inferred = _infer_incident_type_from_scenario_id(scn_str)
            if inferred in buckets:
                buckets[inferred].append(scn_df)
            continue

        unique_types = [
            str(t)
            for t in pos_df["incident_type"].astype(str).unique().tolist()
            if str(t) in _INCIDENT_TYPE_ORDER
        ]
        if len(unique_types) == 1:
            buckets[unique_types[0]].append(scn_df)
        elif len(unique_types) > 1:
            neg_df = scn_df[scn_df["is_incident"] == 0]
            for inc_type in unique_types:
                type_pos = pos_df[pos_df["incident_type"].astype(str) == inc_type]
                combined = pd.concat([type_pos, neg_df], ignore_index=True)
                buckets[inc_type].append(combined)

    slices: dict[str, pd.DataFrame] = {}
    for inc_type in _INCIDENT_TYPE_ORDER:
        parts = buckets[inc_type]
        if parts:
            slices[inc_type] = (
                pd.concat(parts, ignore_index=True)
                .sort_values(["scenario_id", "pair_id", "timestamp"], kind="mergesort")
                .reset_index(drop=True)
            )
    return slices


def compute_segmented_aid_metrics(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    sensor_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute overall and segmented AID metrics across scenario group, incident type, and flow level."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    model_name = str(merged["model_name"].iloc[0])

    cfg = load_config()
    pi_weights = cfg["evaluation"]["pi_weights"]
    demand_levels_vph = cfg["simulation"]["demand_levels_vph"]

    sensor_mean_flows: dict[str, float] | None = None
    if sensor_df is not None:
        validate_sensor_data(sensor_df)
        gt_scenarios = set(merged["scenario_id"].astype(str).unique().tolist())
        sensor_scenarios = set(sensor_df["scenario_id"].astype(str).unique().tolist())
        if sensor_scenarios != gt_scenarios:
            raise ValueError(
                "sensor_df scenario_id set does not match ground_truth/predictions: "
                f"sensor={sorted(sensor_scenarios)}, eval={sorted(gt_scenarios)}"
            )
        sensor_mean_flows = {
            str(scn_id): float(mean_val)
            for scn_id, mean_val in sensor_df.groupby("scenario_id", sort=True)["flow_vph"].mean().items()
        }

    overall = _compute_aid_metrics_from_aligned(merged, model_name=model_name, pi_weights=pi_weights)

    scenario_ids_str = merged["scenario_id"].astype(str)

    # 1. By scenario group (vn_standard vs vn_bad)
    scn_group_series = scenario_ids_str.map(_classify_scenario_group)
    by_scenario_group: dict[str, dict[str, Any]] = {}
    for group_key in _SCENARIO_GROUP_ORDER:
        slice_df = merged[scn_group_series == group_key]
        if not slice_df.empty:
            by_scenario_group[group_key] = _compute_aid_metrics_from_aligned(
                slice_df.reset_index(drop=True),
                model_name=model_name,
                pi_weights=pi_weights,
            )

    # 2. By incident type (breakdown_1lane vs accident_2lanes)
    incident_slices = _build_incident_type_slices(merged)
    by_incident_type: dict[str, dict[str, Any]] = {
        inc_type: _compute_aid_metrics_from_aligned(
            slice_df,
            model_name=model_name,
            pi_weights=pi_weights,
        )
        for inc_type, slice_df in incident_slices.items()
    }

    # 3. By traffic flow level (low, medium, high)
    flow_map = {
        scn_id: _classify_flow_level(scn_id, sensor_mean_flows, demand_levels_vph)
        for scn_id in scenario_ids_str.unique().tolist()
    }
    flow_series = scenario_ids_str.map(flow_map)
    by_flow_level: dict[str, dict[str, Any]] = {}
    for flow_key in _FLOW_LEVEL_ORDER:
        slice_df = merged[flow_series == flow_key]
        if not slice_df.empty:
            by_flow_level[flow_key] = _compute_aid_metrics_from_aligned(
                slice_df.reset_index(drop=True),
                model_name=model_name,
                pi_weights=pi_weights,
            )

    return {
        "model_name": model_name,
        "overall": overall,
        "by_scenario_group": by_scenario_group,
        "by_incident_type": by_incident_type,
        "by_flow_level": by_flow_level,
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
