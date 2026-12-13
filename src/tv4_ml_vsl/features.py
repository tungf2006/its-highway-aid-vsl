"""TV 4: Causal Spatial-Temporal Feature Engineering for ML Incident Detection.

Strictly uses current and past (lag-1, lag-2) station readings so the exact same feature vector
can be computed online inside the live SUMO/TraCI VSL loop with zero future leakage.
"""

from __future__ import annotations

import pandas as pd

from src.common.config import STATION_PAIRS

EPS = 1e-6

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


def build_pair_feature_dict(
    up_now: dict[str, float],
    down_now: dict[str, float],
    up_lag1: dict[str, float],
    up_lag2: dict[str, float],
    down_lag1: dict[str, float],
    down_lag2: dict[str, float],
) -> dict[str, float]:
    """Compute one causal feature vector for a single station pair at time t."""
    occ_up = float(up_now["occupancy_pct"])
    occ_down = float(down_now["occupancy_pct"])
    occ_diff = occ_up - occ_down
    occ_diff_prev = float(up_lag1["occupancy_pct"]) - float(down_lag1["occupancy_pct"])

    return {
        "occ_up": occ_up,
        "occ_down": occ_down,
        "occ_diff": occ_diff,
        "occ_rel_diff": occ_diff / max(occ_up, EPS),
        "speed_up": float(up_now["speed_kmh"]),
        "speed_down": float(down_now["speed_kmh"]),
        "speed_diff": float(down_now["speed_kmh"]) - float(up_now["speed_kmh"]),
        "flow_up": float(up_now["flow_vph"]),
        "flow_down": float(down_now["flow_vph"]),
        "emg_flow_up": float(up_now.get("emergency_lane_flow_vph", 0.0)),
        "occ_up_lag1": float(up_lag1["occupancy_pct"]),
        "occ_up_lag2": float(up_lag2["occupancy_pct"]),
        "occ_down_lag1": float(down_lag1["occupancy_pct"]),
        "occ_down_lag2": float(down_lag2["occupancy_pct"]),
        "occ_diff_delta": occ_diff - occ_diff_prev,
    }


def extract_pair_features(sensor_df: pd.DataFrame) -> pd.DataFrame:
    """Transform `sensor_data.csv` into pair-level ML feature table."""
    rows: list[dict] = []
    for scenario_id, sc_df in sensor_df.groupby("scenario_id", sort=False):
        history: list[dict[str, dict[str, float]]] = []
        for ts, ts_df in sc_df.sort_values("timestamp").groupby("timestamp", sort=True):
            snap: dict[str, dict[str, float]] = {}
            for rec in ts_df.itertuples(index=False):
                snap[str(rec.station_id)] = {
                    "flow_vph": float(rec.flow_vph),
                    "speed_kmh": float(rec.speed_kmh),
                    "occupancy_pct": float(rec.occupancy_pct),
                    "emergency_lane_flow_vph": float(rec.emergency_lane_flow_vph),
                }

            lag1 = history[-1] if len(history) >= 1 else snap
            lag2 = history[-2] if len(history) >= 2 else lag1
            history.append(snap)

            for pair_id, up_s, down_s in STATION_PAIRS:
                feats = build_pair_feature_dict(
                    snap[up_s], snap[down_s], lag1[up_s], lag2[up_s], lag1[down_s], lag2[down_s]
                )
                rows.append({"scenario_id": str(scenario_id), "timestamp": int(ts), "pair_id": pair_id, **feats})

    return pd.DataFrame(rows)
