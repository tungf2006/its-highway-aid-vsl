"""Strictly causal spatial-temporal feature extraction for ML-based AID."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

import pandas as pd

from src.common.config import STATION_PAIRS
from src.common.schemas import validate_sensor_data

FEATURE_COLUMNS: list[str] = [
    "occ_up",
    "occ_down",
    "occ_diff",
    "occ_rel_diff",
    "speed_up",
    "speed_down",
    "speed_diff",
    "flow_up",
    "flow_down",
    "emg_flow_up",
    "occ_up_lag1",
    "occ_up_lag2",
    "occ_down_lag1",
    "occ_down_lag2",
    "occ_diff_delta",
]

_EPS: float = 1e-6


def build_pair_feature_dict(
    up_now: Mapping[str, float],
    down_now: Mapping[str, float],
    up_lag1: Mapping[str, float] | None = None,
    up_lag2: Mapping[str, float] | None = None,
    down_lag1: Mapping[str, float] | None = None,
    down_lag2: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Compute the 15 strictly causal features for one upstream/downstream station pair.

    When lag snapshots are unavailable (at the beginning of a scenario), lags fall back
    causally to the earliest available current/prior reading within the same scenario.
    """
    occ_up = float(up_now["occupancy_pct"])
    occ_down = float(down_now["occupancy_pct"])
    occ_diff = occ_up - occ_down
    occ_rel_diff = occ_diff / occ_up if occ_up > _EPS else 0.0

    speed_up = float(up_now["speed_kmh"])
    speed_down = float(down_now["speed_kmh"])
    speed_diff = speed_up - speed_down

    flow_up = float(up_now["flow_vph"])
    flow_down = float(down_now["flow_vph"])
    emg_flow_up = float(up_now.get("emergency_lane_flow_vph", 0.0))

    occ_up_l1 = float(up_lag1["occupancy_pct"]) if up_lag1 is not None else occ_up
    occ_up_l2 = float(up_lag2["occupancy_pct"]) if up_lag2 is not None else occ_up_l1

    occ_down_l1 = float(down_lag1["occupancy_pct"]) if down_lag1 is not None else occ_down
    occ_down_l2 = float(down_lag2["occupancy_pct"]) if down_lag2 is not None else occ_down_l1

    prev_occ_diff = occ_up_l1 - occ_down_l1
    occ_diff_delta = occ_diff - prev_occ_diff

    return {
        "occ_up": occ_up,
        "occ_down": occ_down,
        "occ_diff": occ_diff,
        "occ_rel_diff": occ_rel_diff,
        "speed_up": speed_up,
        "speed_down": speed_down,
        "speed_diff": speed_diff,
        "flow_up": flow_up,
        "flow_down": flow_down,
        "emg_flow_up": emg_flow_up,
        "occ_up_lag1": occ_up_l1,
        "occ_up_lag2": occ_up_l2,
        "occ_down_lag1": occ_down_l1,
        "occ_down_lag2": occ_down_l2,
        "occ_diff_delta": occ_diff_delta,
    }


def extract_pair_features(sensor_df: pd.DataFrame) -> pd.DataFrame:
    """Extract strictly causal pair-level features from multi-scenario sensor_data.

    Station lag histories are strictly isolated per scenario_id to guarantee zero
    cross-scenario bleeding and zero future lookahead.
    """
    validate_sensor_data(sensor_df)

    ordered = sensor_df.sort_values(
        by=["scenario_id", "timestamp", "station_id"], kind="mergesort"
    )
    rows: list[dict[str, object]] = []

    for scenario_id, scenario_df in ordered.groupby("scenario_id", sort=True):
        # Strictly isolate temporal lag history within each scenario
        station_history: dict[str, deque[dict[str, float]]] = {}

        for timestamp, ts_df in scenario_df.groupby("timestamp", sort=True):
            ts_int = int(timestamp)
            snapshot: dict[str, dict[str, float]] = {}
            for row in ts_df.itertuples(index=False):
                sid = str(row.station_id)
                reading = {
                    "flow_vph": float(row.flow_vph),
                    "speed_kmh": float(row.speed_kmh),
                    "occupancy_pct": float(row.occupancy_pct),
                    "emergency_lane_flow_vph": float(row.emergency_lane_flow_vph),
                }
                snapshot[sid] = reading
                hist = station_history.setdefault(sid, deque(maxlen=3))
                hist.append(reading)

            for pair_id, up_s, down_s in STATION_PAIRS:
                if up_s not in snapshot or down_s not in snapshot:
                    continue
                up_hist = station_history[up_s]
                down_hist = station_history[down_s]

                up_now = up_hist[-1]
                up_lag1 = up_hist[-2] if len(up_hist) >= 2 else None
                up_lag2 = up_hist[-3] if len(up_hist) >= 3 else None

                down_now = down_hist[-1]
                down_lag1 = down_hist[-2] if len(down_hist) >= 2 else None
                down_lag2 = down_hist[-3] if len(down_hist) >= 3 else None

                feat = build_pair_feature_dict(
                    up_now=up_now,
                    down_now=down_now,
                    up_lag1=up_lag1,
                    up_lag2=up_lag2,
                    down_lag1=down_lag1,
                    down_lag2=down_lag2,
                )
                rows.append(
                    {
                        "scenario_id": str(scenario_id),
                        "timestamp": ts_int,
                        "pair_id": pair_id,
                        **feat,
                    }
                )

    columns = ["scenario_id", "timestamp", "pair_id", *FEATURE_COLUMNS]
    return pd.DataFrame(rows, columns=columns)
