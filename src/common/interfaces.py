"""Common Python Interfaces connecting Offline Benchmark and Closed-loop TraCI VSL."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from src.common.schemas import PREDICTION_COLUMNS, validate_predictions, validate_sensor_data


class BaseIncidentDetector(ABC):
    """Unified interface for both California algorithms (TV 3) and ML models (TV 4).

    Implementing `detect_step()` enables seamless reuse inside:
    1. Offline CSV evaluation (`detect_batch()`), and
    2. Live SUMO/TraCI Closed-loop VSL control (TV 4).
    """

    name: str = "base_detector"

    @abstractmethod
    def reset(self) -> None:
        """Clear all internal rolling buffers / state machines before a new scenario."""

    @abstractmethod
    def detect_step(
        self,
        timestamp: int,
        station_snapshot: dict[str, dict[str, float]],
    ) -> list[dict[str, Any]]:
        """Process one 30-second snapshot of all stations S00..S10.

        Args:
            timestamp: Current simulation time in seconds (multiple of 30).
            station_snapshot: Mapping `station_id -> {flow_vph, speed_kmh, occupancy_pct, emergency_lane_flow_vph}`.

        Returns:
            List of dicts (one per pair P00..P09) with keys:
            `pair_id`, `alarm_state` (0/1/2), `pred_incident` (0/1), `score` (0..1).
        """

    def detect_batch(self, sensor_df: pd.DataFrame) -> pd.DataFrame:
        """Run detector sequentially across all scenarios in `sensor_data.csv`."""
        validate_sensor_data(sensor_df)
        rows: list[dict[str, Any]] = []

        for scenario_id, sc_df in sensor_df.groupby("scenario_id", sort=False):
            self.reset()
            for ts, ts_df in sc_df.sort_values("timestamp").groupby("timestamp", sort=True):
                snapshot: dict[str, dict[str, float]] = {}
                for rec in ts_df.itertuples(index=False):
                    snapshot[str(rec.station_id)] = {
                        "flow_vph": float(rec.flow_vph),
                        "speed_kmh": float(rec.speed_kmh),
                        "occupancy_pct": float(rec.occupancy_pct),
                        "emergency_lane_flow_vph": float(rec.emergency_lane_flow_vph),
                    }

                pair_outputs = self.detect_step(int(ts), snapshot)
                for out in pair_outputs:
                    rows.append(
                        {
                            "scenario_id": str(scenario_id),
                            "timestamp": int(ts),
                            "pair_id": str(out["pair_id"]),
                            "model_name": self.name,
                            "alarm_state": int(out["alarm_state"]),
                            "pred_incident": int(out["pred_incident"]),
                            "score": float(min(max(out["score"], 0.0), 1.0)),
                        }
                    )

        result_df = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
        validate_predictions(result_df)
        return result_df


class BaseVSLController(ABC):
    """Unified interface for Variable Speed Limit controllers (TV 4)."""

    @abstractmethod
    def reset(self) -> None:
        """Reset hysteresis timers and current posted speed limits."""

    @abstractmethod
    def compute_speed_limits(
        self,
        timestamp: int,
        pair_alarms: list[dict[str, Any]],
        station_snapshot: dict[str, dict[str, float]],
    ) -> dict[str, float]:
        """Return target posted speed limit (km/h) for each station S00..S10."""
