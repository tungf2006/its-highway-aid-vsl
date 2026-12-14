"""Strict Data Contract v1.0 schema definitions and validators."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.common.config import PAIR_IDS, SAMPLING_INTERVAL_S, STATION_IDS, STATION_PAIRS, STATION_POSITIONS_M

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

VALID_STATION_IDS: frozenset[str] = frozenset(STATION_IDS)
VALID_PAIR_IDS: frozenset[str] = frozenset(PAIR_IDS)
PAIR_STATION_MAP: dict[str, tuple[str, str]] = {
    pair_id: (up_s, down_s) for pair_id, up_s, down_s in STATION_PAIRS
}
VALID_INCIDENT_TYPES: frozenset[str] = frozenset(
    {"none", "breakdown_1lane", "accident_2lanes"}
)
MAX_SPEED_KMH: float = 130.0


def _check_required_structure(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    non_null_columns: Sequence[str],
    pk_columns: Sequence[str],
    table_name: str,
) -> None:
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{table_name}: expected pandas DataFrame, got {type(df).__name__}")

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name}: missing required columns: {missing}")

    if df.empty:
        raise ValueError(f"{table_name}: DataFrame must not be empty")

    null_cols = [col for col in non_null_columns if df[col].isna().any()]
    if null_cols:
        raise ValueError(f"{table_name}: NaN/null values found in required columns: {null_cols}")

    if df.duplicated(subset=list(pk_columns)).any():
        raise ValueError(
            f"{table_name}: duplicate composite primary key rows on {list(pk_columns)}"
        )


def _check_numeric_finite(df: pd.DataFrame, cols: Sequence[str], table_name: str) -> None:
    for col in cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{table_name}: column '{col}' must have a numeric dtype")
        arr = df[col].to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError(f"{table_name}: column '{col}' contains non-finite values")


def _check_timestamps(df: pd.DataFrame, table_name: str) -> None:
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    if ts.isna().any():
        raise ValueError(f"{table_name}: column 'timestamp' must be numeric")
    ts_arr = ts.to_numpy(dtype=float)
    if not np.isfinite(ts_arr).all():
        raise ValueError(f"{table_name}: column 'timestamp' contains non-finite values")
    if not np.all(ts_arr == np.floor(ts_arr)):
        raise ValueError(f"{table_name}: column 'timestamp' must contain integer seconds")
    ts_int = ts_arr.astype(np.int64)
    if (ts_int <= 0).any() or (ts_int % SAMPLING_INTERVAL_S != 0).any():
        raise ValueError(
            f"{table_name}: column 'timestamp' must be positive multiples of {SAMPLING_INTERVAL_S}s"
        )


def _check_int_domain(
    df: pd.DataFrame,
    col: str,
    allowed: set[int],
    table_name: str,
) -> None:
    vals = pd.to_numeric(df[col], errors="coerce")
    if vals.isna().any():
        raise ValueError(f"{table_name}: column '{col}' must be integer-valued")
    arr = vals.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)) or not np.all(arr == np.floor(arr)):
        raise ValueError(f"{table_name}: column '{col}' must contain integer values")
    invalid = set(arr.astype(int).tolist()) - allowed
    if invalid:
        raise ValueError(f"{table_name}: invalid values in '{col}': {sorted(invalid)}; allowed={sorted(allowed)}")


def validate_sensor_data(df: pd.DataFrame) -> None:
    """Validate sensor_data DataFrame against Data Contract v1.0."""
    table = "sensor_data"
    _check_required_structure(
        df,
        required_columns=SENSOR_COLUMNS,
        non_null_columns=SENSOR_COLUMNS,
        pk_columns=("scenario_id", "timestamp", "station_id"),
        table_name=table,
    )
    _check_timestamps(df, table)
    _check_numeric_finite(
        df,
        ("position_m", "flow_vph", "speed_kmh", "occupancy_pct", "emergency_lane_flow_vph"),
        table,
    )

    invalid_stations = set(df["station_id"].astype(str)) - VALID_STATION_IDS
    if invalid_stations:
        raise ValueError(f"{table}: invalid station_id values: {sorted(invalid_stations)}")

    expected_pos = df["station_id"].map(STATION_POSITIONS_M)
    if (df["position_m"].to_numpy(dtype=float) != expected_pos.to_numpy(dtype=float)).any():
        raise ValueError(f"{table}: column 'position_m' does not match configured station positions")

    if (df["flow_vph"] < 0.0).any():
        raise ValueError(f"{table}: column 'flow_vph' must be >= 0")

    if ((df["speed_kmh"] < 0.0) | (df["speed_kmh"] > MAX_SPEED_KMH)).any():
        raise ValueError(f"{table}: column 'speed_kmh' must be within [0.0, {MAX_SPEED_KMH}]")

    if ((df["occupancy_pct"] < 0.0) | (df["occupancy_pct"] > 100.0)).any():
        raise ValueError(f"{table}: column 'occupancy_pct' must be within [0.0, 100.0]")

    if (df["emergency_lane_flow_vph"] < 0.0).any():
        raise ValueError(f"{table}: column 'emergency_lane_flow_vph' must be >= 0")

    _check_int_domain(df, "is_noisy", {0, 1}, table)


def validate_ground_truth(df: pd.DataFrame) -> None:
    """Validate ground_truth DataFrame against Data Contract v1.0."""
    table = "ground_truth"
    # Note: incident_id may deserialize from CSV as NaN when blank on non-incident rows;
    # we enforce non-null & non-empty incident_id on all is_incident == 1 rows below.
    non_null_cols = [col for col in GROUND_TRUTH_COLUMNS if col != "incident_id"]
    _check_required_structure(
        df,
        required_columns=GROUND_TRUTH_COLUMNS,
        non_null_columns=non_null_cols,
        pk_columns=("scenario_id", "timestamp", "pair_id"),
        table_name=table,
    )
    _check_timestamps(df, table)
    _check_numeric_finite(df, ("incident_start_t", "incident_end_t"), table)

    invalid_pairs = set(df["pair_id"].astype(str)) - VALID_PAIR_IDS
    if invalid_pairs:
        raise ValueError(f"{table}: invalid pair_id values: {sorted(invalid_pairs)}")

    expected_up = df["pair_id"].map(lambda pid: PAIR_STATION_MAP[pid][0])
    expected_down = df["pair_id"].map(lambda pid: PAIR_STATION_MAP[pid][1])
    if (df["upstream_station"].astype(str) != expected_up).any():
        raise ValueError(f"{table}: column 'upstream_station' does not match 'pair_id'")
    if (df["downstream_station"].astype(str) != expected_down).any():
        raise ValueError(f"{table}: column 'downstream_station' does not match 'pair_id'")

    _check_int_domain(df, "is_incident", {0, 1}, table)
    _check_int_domain(df, "is_compression_wave", {0, 1}, table)

    invalid_types = set(df["incident_type"].astype(str)) - VALID_INCIDENT_TYPES
    if invalid_types:
        raise ValueError(
            f"{table}: invalid incident_type values: {sorted(invalid_types)}; "
            f"allowed={sorted(VALID_INCIDENT_TYPES)}"
        )

    inc_mask = df["is_incident"] == 1
    if inc_mask.any():
        inc_rows = df.loc[inc_mask]
        missing_id = inc_rows["incident_id"].isna() | (
            inc_rows["incident_id"].astype(str).str.strip() == ""
        )
        if missing_id.any():
            raise ValueError(f"{table}: rows with is_incident == 1 must have non-empty incident_id")
        if (inc_rows["incident_type"] == "none").any():
            raise ValueError(f"{table}: rows with is_incident == 1 cannot have incident_type == 'none'")
        if (inc_rows["incident_start_t"] <= 0).any() or (
            inc_rows["incident_end_t"] < inc_rows["incident_start_t"]
        ).any():
            raise ValueError(
                f"{table}: rows with is_incident == 1 must have 0 < incident_start_t <= incident_end_t"
            )


def validate_predictions(df: pd.DataFrame) -> None:
    """Validate predictions DataFrame against Data Contract v1.0."""
    table = "predictions"
    _check_required_structure(
        df,
        required_columns=PREDICTION_COLUMNS,
        non_null_columns=PREDICTION_COLUMNS,
        pk_columns=("scenario_id", "timestamp", "pair_id", "model_name"),
        table_name=table,
    )
    _check_timestamps(df, table)
    _check_numeric_finite(df, ("score",), table)

    invalid_pairs = set(df["pair_id"].astype(str)) - VALID_PAIR_IDS
    if invalid_pairs:
        raise ValueError(f"{table}: invalid pair_id values: {sorted(invalid_pairs)}")

    if (df["model_name"].astype(str).str.strip() == "").any():
        raise ValueError(f"{table}: column 'model_name' must be non-empty")

    _check_int_domain(df, "alarm_state", {0, 1, 2}, table)
    _check_int_domain(df, "pred_incident", {0, 1}, table)

    if ((df["alarm_state"] == 2) != (df["pred_incident"] == 1)).any():
        raise ValueError(
            f"{table}: invariant violated — pred_incident == 1 must hold if and only if alarm_state == 2"
        )

    if ((df["score"] < 0.0) | (df["score"] > 1.0)).any():
        raise ValueError(f"{table}: column 'score' must be within [0.0, 1.0]")


def validate_vsl_comparison(df: pd.DataFrame) -> None:
    """Validate vsl_comparison DataFrame against Data Contract v1.0."""
    table = "vsl_comparison"
    _check_required_structure(
        df,
        required_columns=VSL_COMPARISON_COLUMNS,
        non_null_columns=VSL_COMPARISON_COLUMNS,
        pk_columns=("scenario_id", "vsl_enabled", "timestamp", "station_id"),
        table_name=table,
    )
    _check_timestamps(df, table)
    _check_int_domain(df, "vsl_enabled", {0, 1}, table)
    _check_numeric_finite(
        df,
        (
            "posted_speed_kmh",
            "mean_speed_kmh",
            "queue_length_m",
            "total_delay_veh_hr",
            "hard_braking_count",
        ),
        table,
    )

    invalid_stations = set(df["station_id"].astype(str)) - VALID_STATION_IDS
    if invalid_stations:
        raise ValueError(f"{table}: invalid station_id values: {sorted(invalid_stations)}")

    if ((df["posted_speed_kmh"] < 0.0) | (df["posted_speed_kmh"] > MAX_SPEED_KMH)).any():
        raise ValueError(f"{table}: column 'posted_speed_kmh' must be within [0.0, {MAX_SPEED_KMH}]")

    if ((df["mean_speed_kmh"] < 0.0) | (df["mean_speed_kmh"] > MAX_SPEED_KMH)).any():
        raise ValueError(f"{table}: column 'mean_speed_kmh' must be within [0.0, {MAX_SPEED_KMH}]")

    if (df["queue_length_m"] < 0.0).any():
        raise ValueError(f"{table}: column 'queue_length_m' must be >= 0")

    if (df["total_delay_veh_hr"] < 0.0).any():
        raise ValueError(f"{table}: column 'total_delay_veh_hr' must be >= 0")

    hb = pd.to_numeric(df["hard_braking_count"], errors="coerce").to_numpy(dtype=float)
    if (hb < 0).any() or not np.all(hb == np.floor(hb)):
        raise ValueError(f"{table}: column 'hard_braking_count' must be non-negative integers")
