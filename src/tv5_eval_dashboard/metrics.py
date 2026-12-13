"""TV 5: Standardized ITS Evaluation Metrics (DR, FAR, MTTD, PI, ROC-AUC, VSL KPI)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

from src.common.config import load_config
from src.common.schemas import validate_ground_truth, validate_predictions, validate_vsl_comparison


def compute_aid_metrics(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, Any]:
    """Compute ITS Chapter 3 AID metrics on aligned (scenario_id, timestamp, pair_id) records.

    - DR (%): Incident-level detection rate across unique `(scenario_id, incident_id)`.
    - FAR (%): Interval-level false alarm rate over all non-incident pair-intervals.
    - MTTD_s (s): Mean time to first confirmed alarm across detected incidents.
    - PI: ((100 - DR)/100)^n * (FAR)^p * (MTTD_s)^q (with tiny epsilon floor to keep ordering valid).
    - ROC_AUC: Interval-level area under ROC curve using continuous `score`.
    """
    validate_ground_truth(gt_df)
    validate_predictions(pred_df)

    merged = gt_df.merge(
        pred_df[["scenario_id", "timestamp", "pair_id", "model_name", "alarm_state", "pred_incident", "score"]],
        on=["scenario_id", "timestamp", "pair_id"],
        how="inner",
    )
    if merged.empty:
        raise ValueError("No aligned rows between ground_truth and predictions.")

    # 1. Incident-level DR & MTTD
    inc_rows = merged[merged["is_incident"] == 1]
    unique_incidents = (
        inc_rows[["scenario_id", "incident_id", "pair_id", "incident_start_t", "incident_end_t"]]
        .drop_duplicates()
    )
    total_incidents = len(unique_incidents)
    detected_count = 0
    detection_times: list[float] = []

    for rec in unique_incidents.itertuples(index=False):
        hits = inc_rows[
            (inc_rows["scenario_id"] == rec.scenario_id)
            & (inc_rows["incident_id"] == rec.incident_id)
            & (inc_rows["pair_id"] == rec.pair_id)
            & (inc_rows["pred_incident"] == 1)
        ]
        if not hits.empty:
            detected_count += 1
            first_alarm_t = int(hits["timestamp"].min())
            detection_times.append(max(0.0, float(first_alarm_t - int(rec.incident_start_t))))

    dr_pct = (detected_count / total_incidents * 100.0) if total_incidents > 0 else 0.0
    mttd_s = float(np.mean(detection_times)) if detection_times else float("inf")

    # 2. Interval-level FAR
    non_inc = merged[merged["is_incident"] == 0]
    false_alarms = int((non_inc["pred_incident"] == 1).sum())
    far_pct = (false_alarms / len(non_inc) * 100.0) if len(non_inc) > 0 else 0.0

    # 3. Compression-wave false alarms (VN slow-truck diagnostic)
    wave_rows = merged[(merged["is_compression_wave"] == 1) & (merged["is_incident"] == 0)]
    wave_false_alarms = int((wave_rows["pred_incident"] == 1).sum()) if not wave_rows.empty else 0

    # 4. Performance Index (PI) — lower is better
    weights = load_config()["evaluation"]["pi_weights"]
    n_w, p_w, q_w = float(weights["n"]), float(weights["p"]), float(weights["q"])
    miss_term = max((100.0 - dr_pct) / 100.0, 0.001) ** n_w
    far_term = max(far_pct, 0.01) ** p_w
    mttd_term = (mttd_s if np.isfinite(mttd_s) else 3600.0) ** q_w
    pi_value = miss_term * far_term * mttd_term

    # 5. ROC-AUC
    y_true = merged["is_incident"].astype(int).to_numpy()
    y_score = merged["score"].astype(float).to_numpy()
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = float(auc(fpr, tpr))
    else:
        roc_auc = float("nan")

    model_name = str(pred_df["model_name"].iloc[0])
    return {
        "model_name": model_name,
        "incidents_total": total_incidents,
        "incidents_detected": detected_count,
        "DR_pct": round(dr_pct, 2),
        "FAR_pct": round(far_pct, 3),
        "MTTD_s": round(mttd_s, 1) if np.isfinite(mttd_s) else None,
        "PI": round(pi_value, 4),
        "ROC_AUC": round(roc_auc, 4) if np.isfinite(roc_auc) else None,
        "wave_false_alarms": wave_false_alarms,
    }


def compute_roc_data(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    """Return `(fpr, tpr, roc_auc)` arrays for Plotly ROC visualization."""
    merged = gt_df.merge(
        pred_df[["scenario_id", "timestamp", "pair_id", "score"]],
        on=["scenario_id", "timestamp", "pair_id"],
        how="inner",
    )
    fpr, tpr, _ = roc_curve(merged["is_incident"].astype(int), merged["score"].astype(float))
    return fpr, tpr, float(auc(fpr, tpr))


def compute_vsl_kpi_summary(vsl_df: pd.DataFrame) -> dict[str, float]:
    """Compare No-VSL (`vsl_enabled=0`) vs VSL (`vsl_enabled=1`) control effectiveness."""
    validate_vsl_comparison(vsl_df)
    no_vsl = vsl_df[vsl_df["vsl_enabled"] == 0]
    with_vsl = vsl_df[vsl_df["vsl_enabled"] == 1]

    delay_no = float(no_vsl["total_delay_veh_hr"].max())
    delay_yes = float(with_vsl["total_delay_veh_hr"].max())
    brakes_no = int(no_vsl["hard_braking_count"].sum())
    brakes_yes = int(with_vsl["hard_braking_count"].sum())
    max_q_no = float(no_vsl["queue_length_m"].max())
    max_q_yes = float(with_vsl["queue_length_m"].max())

    return {
        "delay_no_vsl_veh_hr": round(delay_no, 2),
        "delay_with_vsl_veh_hr": round(delay_yes, 2),
        "delay_reduction_pct": round((delay_no - delay_yes) / max(delay_no, 1e-6) * 100.0, 2),
        "hard_braking_no_vsl": brakes_no,
        "hard_braking_with_vsl": brakes_yes,
        "hard_braking_reduction_pct": round((brakes_no - brakes_yes) / max(brakes_no, 1) * 100.0, 2),
        "max_queue_no_vsl_m": round(max_q_no, 1),
        "max_queue_with_vsl_m": round(max_q_yes, 1),
        "max_queue_reduction_pct": round((max_q_no - max_q_yes) / max(max_q_no, 1e-6) * 100.0, 2),
    }
