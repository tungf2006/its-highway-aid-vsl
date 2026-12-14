"""Pair-level ground-truth label generator complying with Data Contract v1.0."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import PAIR_IDS, SENSOR_SPACING_M, SENSOR_START_M, STATION_PAIRS
from src.common.schemas import (
    GROUND_TRUTH_COLUMNS,
    VALID_PAIR_IDS,
    validate_ground_truth,
    validate_sensor_data,
)

_CORRIDOR_START_M: float = float(SENSOR_START_M)
_CORRIDOR_END_M: float = float(SENSOR_START_M + len(PAIR_IDS) * SENSOR_SPACING_M)


def locate_pair_for_position(position_m: float) -> str:
    """Map longitudinal position (meters) to its enclosing station pair ('P00'..'P09').

    Valid half-open corridor domain is [500.0, 5500.0):
    [500, 1000) -> P00, ..., [5000, 5500) -> P09.
    Raises ValueError outside [500.0, 5500.0).
    """
    pos = float(position_m)
    if not np.isfinite(pos) or pos < _CORRIDOR_START_M or pos >= _CORRIDOR_END_M:
        raise ValueError(
            f"position_m={position_m} is outside valid study corridor "
            f"[{_CORRIDOR_START_M}, {_CORRIDOR_END_M})"
        )
    idx = int((pos - _CORRIDOR_START_M) // SENSOR_SPACING_M)
    return PAIR_IDS[idx]


def _resolve_event_pair_id(event: Mapping[str, Any]) -> str:
    """Resolve pair_id directly from event['pair_id'] or via event['position_m']."""
    if event.get("pair_id") is not None:
        pair_id = str(event["pair_id"])
        if pair_id not in VALID_PAIR_IDS:
            raise ValueError(f"Invalid pair_id: {pair_id!r}")
        return pair_id
    if event.get("position_m") is not None:
        return locate_pair_for_position(float(event["position_m"]))
    raise ValueError("Event must specify either 'pair_id' or 'position_m'")


def build_ground_truth(
    sensor_df: pd.DataFrame,
    incident_events: Sequence[Mapping[str, Any]],
    wave_events: Sequence[Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Build exact pair-level ground_truth DataFrame for all (scenario_id, timestamp, pair_id).

    Sets is_incident == 1 strictly on the matching pair_id during [start_t, end_t].
    Optional wave_events (each specifying scenario_id, pair_id or position_m, start_t, end_t)
    set is_compression_wave == 1 on matching rows; defaults to 0 when omitted.
    """
    validate_sensor_data(sensor_df)

    scenario_ts = (
        sensor_df[["scenario_id", "timestamp"]]
        .drop_duplicates()
        .sort_values(["scenario_id", "timestamp"], kind="mergesort")
        .reset_index(drop=True)
    )

    pair_frame = pd.DataFrame(
        STATION_PAIRS,
        columns=["pair_id", "upstream_station", "downstream_station"],
    )

    gt_df = scenario_ts.merge(pair_frame, how="cross")
    gt_df["is_incident"] = 0
    gt_df["incident_id"] = ""
    gt_df["incident_type"] = "none"
    gt_df["incident_start_t"] = -1
    gt_df["incident_end_t"] = -1
    gt_df["is_compression_wave"] = 0

    for event in incident_events:
        scenario_id = str(event["scenario_id"])
        pair_id = _resolve_event_pair_id(event)
        start_t = int(event["start_t"])
        end_t = int(event["end_t"])
        if start_t > end_t:
            raise ValueError(
                f"Incident event {event.get('incident_id')!r} has start_t ({start_t}) > end_t ({end_t})"
            )

        mask = (
            (gt_df["scenario_id"] == scenario_id)
            & (gt_df["pair_id"] == pair_id)
            & (gt_df["timestamp"] >= start_t)
            & (gt_df["timestamp"] <= end_t)
        )
        gt_df.loc[mask, "is_incident"] = 1
        gt_df.loc[mask, "incident_id"] = str(event["incident_id"])
        gt_df.loc[mask, "incident_type"] = str(event["incident_type"])
        gt_df.loc[mask, "incident_start_t"] = start_t
        gt_df.loc[mask, "incident_end_t"] = end_t

    if wave_events is not None:
        for event in wave_events:
            scenario_id = str(event["scenario_id"])
            pair_id = _resolve_event_pair_id(event)
            start_t = int(event["start_t"])
            end_t = int(event["end_t"])
            if start_t > end_t:
                raise ValueError(
                    f"Wave event has start_t ({start_t}) > end_t ({end_t})"
                )

            mask = (
                (gt_df["scenario_id"] == scenario_id)
                & (gt_df["pair_id"] == pair_id)
                & (gt_df["timestamp"] >= start_t)
                & (gt_df["timestamp"] <= end_t)
            )
            gt_df.loc[mask, "is_compression_wave"] = 1

    gt_df = (
        gt_df[GROUND_TRUTH_COLUMNS]
        .sort_values(["scenario_id", "timestamp", "pair_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    validate_ground_truth(gt_df)
    return gt_df
