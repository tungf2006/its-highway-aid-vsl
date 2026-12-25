"""Failure case extractor & ITS root-cause taxonomy for AID inspection (Phase 4A)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.schemas import validate_sensor_data
from src.tv5_eval_dashboard.metrics import _align_gt_and_pred

FAILURE_CASE_COLUMNS: list[str] = [
    "model_name",
    "scenario_id",
    "timestamp",
    "pair_id",
    "error_type",
    "root_cause",
    "incident_id",
    "incident_type",
    "score",
    "delay_s",
    "upstream_occ_pct",
    "upstream_speed_kmh",
    "emg_flow_vph",
]

TAXONOMY_SUMMARY_COLUMNS: list[str] = [
    "model_name",
    "error_type",
    "root_cause",
    "count",
    "mean_score",
    "mean_delay_s",
]

_BOUNDARY_PAIRS: frozenset[str] = frozenset({"P00", "P09"})
_LOW_FLOW_THRESHOLD_VPH: float = 2200.0
_RECOVERY_TAIL_WINDOW_S: int = 120


def _build_prior_incident_ends(gt_df: pd.DataFrame) -> dict[tuple[str, str], list[int]]:
    """Map (scenario_id, pair_id) -> sorted incident end timestamps for recovery-tail tagging."""
    ends: dict[tuple[str, str], list[int]] = {}
    inc_rows = gt_df[gt_df["is_incident"] == 1]
    if inc_rows.empty:
        return ends
    for (scn_id, pair_id, _inc_id), grp in inc_rows.groupby(
        ["scenario_id", "pair_id", "incident_id"], sort=True
    ):
        key = (str(scn_id), str(pair_id))
        ends.setdefault(key, []).append(int(grp["incident_end_t"].max()))
    for key in ends:
        ends[key].sort()
    return ends


def _is_recovery_tail(
    prior_ends: dict[tuple[str, str], list[int]],
    scenario_id: str,
    pair_id: str,
    timestamp: int,
) -> bool:
    """Return True when timestamp falls within (0, 120s] after a prior incident on the same pair."""
    for end_t in prior_ends.get((scenario_id, pair_id), []):
        delta = timestamp - end_t
        if 0 < delta <= _RECOVERY_TAIL_WINDOW_S:
            return True
    return False


def _classify_fp_root_cause(
    *,
    scenario_id: str,
    pair_id: str,
    timestamp: int,
    is_compression_wave: int,
    emg_flow_vph: float,
    prior_ends: dict[tuple[str, str], list[int]],
) -> str:
    """Assign the primary ITS root-cause label for a false-positive interval."""
    if is_compression_wave == 1:
        return "compression_wave"
    if _is_recovery_tail(prior_ends, scenario_id, pair_id, timestamp):
        return "recovery_tail"
    if "vn_bad" in scenario_id.lower() and emg_flow_vph > 0.0:
        return "shoulder_violation_vn_bad"
    if pair_id in _BOUNDARY_PAIRS:
        return "boundary_pair"
    return "spurious_noise"


def extract_failure_cases(
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    late_mttd_threshold_s: float = 60.0,
) -> pd.DataFrame:
    """Extract FP, MISSED_INCIDENT, and LATE_DETECTION cases with ITS root-cause labels."""
    validate_sensor_data(sensor_df)
    merged = _align_gt_and_pred(gt_df, pred_df)
    model_name = str(merged["model_name"].iloc[0])

    sensor_lookup = sensor_df[
        [
            "scenario_id",
            "timestamp",
            "station_id",
            "flow_vph",
            "speed_kmh",
            "occupancy_pct",
            "emergency_lane_flow_vph",
        ]
    ].rename(
        columns={
            "station_id": "upstream_station",
            "flow_vph": "upstream_flow_vph",
            "speed_kmh": "upstream_speed_kmh",
            "occupancy_pct": "upstream_occ_pct",
            "emergency_lane_flow_vph": "emg_flow_vph",
        }
    )

    joined = merged.merge(
        sensor_lookup,
        on=["scenario_id", "timestamp", "upstream_station"],
        how="left",
    )

    prior_ends = _build_prior_incident_ends(gt_df)
    cases: list[dict[str, object]] = []

    # 1. Interval-level False Positives
    fp_df = joined[(joined["is_incident"] == 0) & (joined["pred_incident"] == 1)]
    for idx in fp_df.index:
        scn_id = str(fp_df.at[idx, "scenario_id"])
        pair_id = str(fp_df.at[idx, "pair_id"])
        ts = int(fp_df.at[idx, "timestamp"])
        is_wave = int(fp_df.at[idx, "is_compression_wave"])
        emg_val = float(fp_df.at[idx, "emg_flow_vph"]) if pd.notna(fp_df.at[idx, "emg_flow_vph"]) else 0.0
        occ_val = (
            float(fp_df.at[idx, "upstream_occ_pct"])
            if pd.notna(fp_df.at[idx, "upstream_occ_pct"])
            else np.nan
        )
        spd_val = (
            float(fp_df.at[idx, "upstream_speed_kmh"])
            if pd.notna(fp_df.at[idx, "upstream_speed_kmh"])
            else np.nan
        )
        cause = _classify_fp_root_cause(
            scenario_id=scn_id,
            pair_id=pair_id,
            timestamp=ts,
            is_compression_wave=is_wave,
            emg_flow_vph=emg_val,
            prior_ends=prior_ends,
        )
        cases.append(
            {
                "model_name": model_name,
                "scenario_id": scn_id,
                "timestamp": ts,
                "pair_id": pair_id,
                "error_type": "FP",
                "root_cause": cause,
                "incident_id": "none",
                "incident_type": "none",
                "score": float(fp_df.at[idx, "score"]),
                "delay_s": np.nan,
                "upstream_occ_pct": occ_val,
                "upstream_speed_kmh": spd_val,
                "emg_flow_vph": emg_val,
            }
        )

    # 2. Incident-level Missed Incidents & Late Detections
    inc_df = joined[joined["is_incident"] == 1]
    if not inc_df.empty:
        for (scn_id_raw, inc_id_raw, pair_id_raw), grp in inc_df.groupby(
            ["scenario_id", "incident_id", "pair_id"], sort=True
        ):
            scn_id = str(scn_id_raw)
            inc_id = str(inc_id_raw)
            pair_id = str(pair_id_raw)
            inc_type = str(grp["incident_type"].iloc[0])
            start_t = int(grp["incident_start_t"].iloc[0])
            end_t = int(grp["incident_end_t"].iloc[0])

            hits = grp[
                (grp["timestamp"] >= start_t) & (grp["timestamp"] <= end_t) & (grp["pred_incident"] == 1)
            ]
            if hits.empty:
                start_rows = grp[grp["timestamp"] == start_t]
                ref_row = start_rows.iloc[0] if not start_rows.empty else grp.iloc[0]
                up_flow = (
                    float(ref_row["upstream_flow_vph"]) if pd.notna(ref_row["upstream_flow_vph"]) else np.nan
                )
                is_low_flow = (
                    (np.isfinite(up_flow) and up_flow < _LOW_FLOW_THRESHOLD_VPH)
                    or ("_low_" in scn_id.lower())
                    or scn_id.lower().endswith("_low")
                )
                cases.append(
                    {
                        "model_name": model_name,
                        "scenario_id": scn_id,
                        "timestamp": start_t,
                        "pair_id": pair_id,
                        "error_type": "MISSED_INCIDENT",
                        "root_cause": "low_flow_regime" if is_low_flow else "insufficient_signal",
                        "incident_id": inc_id,
                        "incident_type": inc_type,
                        "score": float(ref_row["score"]),
                        "delay_s": np.nan,
                        "upstream_occ_pct": (
                            float(ref_row["upstream_occ_pct"])
                            if pd.notna(ref_row["upstream_occ_pct"])
                            else np.nan
                        ),
                        "upstream_speed_kmh": (
                            float(ref_row["upstream_speed_kmh"])
                            if pd.notna(ref_row["upstream_speed_kmh"])
                            else np.nan
                        ),
                        "emg_flow_vph": (
                            float(ref_row["emg_flow_vph"]) if pd.notna(ref_row["emg_flow_vph"]) else 0.0
                        ),
                    }
                )
                continue

            first_hit_t = int(hits["timestamp"].min())
            delay_s = float(first_hit_t - start_t)
            if delay_s > late_mttd_threshold_s:
                hit_row = hits[hits["timestamp"] == first_hit_t].iloc[0]
                up_flow = (
                    float(hit_row["upstream_flow_vph"]) if pd.notna(hit_row["upstream_flow_vph"]) else np.nan
                )
                is_low_flow = (
                    (np.isfinite(up_flow) and up_flow < _LOW_FLOW_THRESHOLD_VPH)
                    or ("_low_" in scn_id.lower())
                    or scn_id.lower().endswith("_low")
                )
                cases.append(
                    {
                        "model_name": model_name,
                        "scenario_id": scn_id,
                        "timestamp": first_hit_t,
                        "pair_id": pair_id,
                        "error_type": "LATE_DETECTION",
                        "root_cause": "low_flow_regime" if is_low_flow else "persistence_lag",
                        "incident_id": inc_id,
                        "incident_type": inc_type,
                        "score": float(hit_row["score"]),
                        "delay_s": delay_s,
                        "upstream_occ_pct": (
                            float(hit_row["upstream_occ_pct"])
                            if pd.notna(hit_row["upstream_occ_pct"])
                            else np.nan
                        ),
                        "upstream_speed_kmh": (
                            float(hit_row["upstream_speed_kmh"])
                            if pd.notna(hit_row["upstream_speed_kmh"])
                            else np.nan
                        ),
                        "emg_flow_vph": (
                            float(hit_row["emg_flow_vph"]) if pd.notna(hit_row["emg_flow_vph"]) else 0.0
                        ),
                    }
                )

    if not cases:
        return pd.DataFrame(columns=FAILURE_CASE_COLUMNS)

    return (
        pd.DataFrame(cases, columns=FAILURE_CASE_COLUMNS)
        .sort_values(["error_type", "scenario_id", "timestamp", "pair_id"], kind="mergesort")
        .reset_index(drop=True)
    )


def summarize_failure_taxonomy(failure_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate failure cases by (model_name, error_type, root_cause)."""
    if failure_df.empty:
        return pd.DataFrame(columns=TAXONOMY_SUMMARY_COLUMNS)

    summary = (
        failure_df.groupby(["model_name", "error_type", "root_cause"], sort=True, as_index=False)
        .agg(
            count=("timestamp", "count"),
            mean_score=("score", "mean"),
            mean_delay_s=("delay_s", "mean"),
        )
        .sort_values(["error_type", "count", "root_cause"], ascending=[True, False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    return summary[TAXONOMY_SUMMARY_COLUMNS]
