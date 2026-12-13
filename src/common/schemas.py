"""Strict Data Contract schemas and validators shared by all 5 modules."""

from __future__ import annotations

import pandas as pd

from src.common.config import PAIR_IDS, STATION_IDS

SENSOR_COLUMNS: list[str] = [
    "scenario_id",
    "timestamp",
    "station_id",
    "position_m",
    "flow_vph",
    "speed_kmh",
    "occupancy_pct",
    "emergency_lane_flow_vph",
    "is_noisy",
]

GROUND_TRUTH_COLUMNS: list[str] = [
    "scenario_id",
    "timestamp",
    "pair_id",
    "upstream_station",
    "downstream_station",
    "is_incident",
    "incident_id",
    "incident_type",
    "incident_start_t",
    "incident_end_t",
    "is_compression_wave",
]

PREDICTION_COLUMNS: list[str] = [
    "scenario_id",
    "timestamp",
    "pair_id",
    "model_name",
    "alarm_state",
    "pred_incident",
    "score",
]

VSL_COMPARISON_COLUMNS: list[str] = [
    "scenario_id",
    "vsl_enabled",
    "timestamp",
    "station_id",
    "posted_speed_kmh",
    "mean_speed_kmh",
    "queue_length_m",
    "total_delay_veh_hr",
    "hard_braking_count",
]

VALID_INCIDENT_TYPES = {"none", "breakdown_1lane", "accident_2lanes"}
VALID_MODEL_NAMES = {"cal_orig", "cal_7", "cal_8", "rf", "mlp"}


def _check_required_columns(df: pd.DataFrame, expected: list[str], name: str) -> None:
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"[{name}] Missing required columns: {missing}")
    if df.empty:
        raise ValueError(f"[{name}] DataFrame must not be empty.")


def validate_sensor_data(df: pd.DataFrame) -> None:
    """Validate TV 2 sensor_data.csv against Data Contract v1.0."""
    _check_required_columns(df, SENSOR_COLUMNS, "sensor_data")

    invalid_stations = set(df["station_id"].unique()) - set(STATION_IDS)
    if invalid_stations:
        raise ValueError(f"[sensor_data] Unknown station_id(s): {sorted(invalid_stations)}")

    if (df["timestamp"] <= 0).any() or (df["timestamp"] % 30 != 0).any():
        raise ValueError("[sensor_data] timestamp must be positive multiples of 30s.")

    if (df["flow_vph"] < 0).any() or (df["emergency_lane_flow_vph"] < 0).any():
        raise ValueError("[sensor_data] flow_vph and emergency_lane_flow_vph must be >= 0.")

    if not df["speed_kmh"].between(0.0, 150.0).all():
        raise ValueError("[sensor_data] speed_kmh must lie within [0, 150].")

    if not df["occupancy_pct"].between(0.0, 100.0).all():
        raise ValueError("[sensor_data] occupancy_pct must lie within [0, 100].")

    if not set(df["is_noisy"].unique()).issubset({0, 1}):
        raise ValueError("[sensor_data] is_noisy must contain only 0 or 1.")


def validate_ground_truth(df: pd.DataFrame) -> None:
    """Validate TV 2 ground_truth.csv against Data Contract v1.0."""
    _check_required_columns(df, GROUND_TRUTH_COLUMNS, "ground_truth")

    invalid_pairs = set(df["pair_id"].unique()) - set(PAIR_IDS)
    if invalid_pairs:
        raise ValueError(f"[ground_truth] Unknown pair_id(s): {sorted(invalid_pairs)}")

    if not set(df["is_incident"].unique()).issubset({0, 1}):
        raise ValueError("[ground_truth] is_incident must contain only 0 or 1.")

    if not set(df["is_compression_wave"].unique()).issubset({0, 1}):
        raise ValueError("[ground_truth] is_compression_wave must contain only 0 or 1.")

    invalid_types = set(df["incident_type"].unique()) - VALID_INCIDENT_TYPES
    if invalid_types:
        raise ValueError(f"[ground_truth] Invalid incident_type(s): {sorted(invalid_types)}")


def validate_predictions(df: pd.DataFrame) -> None:
    """Validate TV 3 & TV 4 predictions_<model>.csv against Data Contract v1.0."""
    _check_required_columns(df, PREDICTION_COLUMNS, "predictions")

    invalid_pairs = set(df["pair_id"].unique()) - set(PAIR_IDS)
    if invalid_pairs:
        raise ValueError(f"[predictions] Unknown pair_id(s): {sorted(invalid_pairs)}")

    if not set(df["alarm_state"].unique()).issubset({0, 1, 2}):
        raise ValueError("[predictions] alarm_state must be in {0, 1, 2}.")

    if not set(df["pred_incident"].unique()).issubset({0, 1}):
        raise ValueError("[predictions] pred_incident must be in {0, 1}.")

    if not df["score"].between(0.0, 1.0).all():
        raise ValueError("[predictions] score must lie within [0.0, 1.0].")


def validate_vsl_comparison(df: pd.DataFrame) -> None:
    """Validate TV 4 vsl_comparison.csv against Data Contract v1.0."""
    _check_required_columns(df, VSL_COMPARISON_COLUMNS, "vsl_comparison")

    if not set(df["vsl_enabled"].unique()).issubset({0, 1}):
        raise ValueError("[vsl_comparison] vsl_enabled must be in {0, 1}.")

    invalid_stations = set(df["station_id"].unique()) - set(STATION_IDS)
    if invalid_stations:
        raise ValueError(f"[vsl_comparison] Unknown station_id(s): {sorted(invalid_stations)}")

    if (df["queue_length_m"] < 0).any() or (df["total_delay_veh_hr"] < 0).any():
        raise ValueError("[vsl_comparison] queue_length_m and total_delay_veh_hr must be >= 0.")

    if (df["hard_braking_count"] < 0).any():
        raise ValueError("[vsl_comparison] hard_braking_count must be >= 0.")
