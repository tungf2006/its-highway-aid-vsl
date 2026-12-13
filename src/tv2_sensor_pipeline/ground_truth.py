"""TV 2: Build station-pair Ground Truth table (`ground_truth.csv`) from TV 1 incident metadata."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.common.config import STATION_PAIRS, STATION_POSITIONS_M
from src.common.schemas import GROUND_TRUTH_COLUMNS, validate_ground_truth


def locate_pair_for_position(position_m: float) -> str:
    """Return the station pair `P00..P09` enclosing `position_m`."""
    for pair_id, up_s, down_s in STATION_PAIRS:
        if STATION_POSITIONS_M[up_s] <= position_m < STATION_POSITIONS_M[down_s]:
            return pair_id
    raise ValueError(f"Incident position_m={position_m} is outside study corridor [500, 5500).")


def build_ground_truth(
    sensor_df: pd.DataFrame,
    incident_events: list[dict[str, Any]],
) -> pd.DataFrame:
    """Create schema-compliant `ground_truth.csv` matching all timestamps in `sensor_df`."""
    events_by_scenario: dict[str, list[dict[str, Any]]] = {}
    for ev in incident_events:
        ev_copy = dict(ev)
        ev_copy["pair_id"] = locate_pair_for_position(float(ev["position_m"]))
        events_by_scenario.setdefault(str(ev["scenario_id"]), []).append(ev_copy)

    rows: list[dict[str, Any]] = []
    for scenario_id, sc_df in sensor_df.groupby("scenario_id", sort=False):
        sc_events = events_by_scenario.get(str(scenario_id), [])
        for ts in sorted(sc_df["timestamp"].unique()):
            t = int(ts)
            for pair_id, up_s, down_s in STATION_PAIRS:
                matched = None
                for ev in sc_events:
                    if ev["pair_id"] == pair_id and int(ev["start_t"]) <= t <= int(ev["end_t"]):
                        matched = ev
                        break

                rows.append(
                    {
                        "scenario_id": str(scenario_id),
                        "timestamp": t,
                        "pair_id": pair_id,
                        "upstream_station": up_s,
                        "downstream_station": down_s,
                        "is_incident": 1 if matched else 0,
                        "incident_id": str(matched["incident_id"]) if matched else "",
                        "incident_type": str(matched["incident_type"]) if matched else "none",
                        "incident_start_t": int(matched["start_t"]) if matched else -1,
                        "incident_end_t": int(matched["end_t"]) if matched else -1,
                        "is_compression_wave": 0,
                    }
                )

    gt_df = pd.DataFrame(rows, columns=GROUND_TRUTH_COLUMNS)
    validate_ground_truth(gt_df)
    return gt_df
