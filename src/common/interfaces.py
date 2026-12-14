"""Dual-mode abstract interfaces for AID detectors and VSL controllers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Any

import pandas as pd

from src.common.schemas import (
    PREDICTION_COLUMNS,
    validate_predictions,
    validate_sensor_data,
)


class BaseIncidentDetector(ABC):
    """Abstract base class for both Offline CSV Benchmark and Online TraCI AID."""

    name: str = "base"

    @abstractmethod
    def reset(self) -> None:
        """Reset all internal temporal state (histories, timers, state machines)."""

    @abstractmethod
    def detect_step(
        self,
        timestamp: int,
        station_snapshot: dict[str, dict[str, float]],
    ) -> list[dict[str, Any]]:
        """Process one 30-second sensor snapshot across stations and return pair predictions.

        Each returned dict must contain at least:
        ``pair_id``, ``alarm_state`` (0/1/2), ``score`` (float), and optionally ``pred_incident``.
        """

    def detect_batch(self, sensor_df: pd.DataFrame) -> pd.DataFrame:
        """Run the detector offline over a multi-scenario sensor_data DataFrame."""
        validate_sensor_data(sensor_df)

        ordered = sensor_df.sort_values(
            by=["scenario_id", "timestamp", "station_id"], kind="mergesort"
        )
        rows: list[dict[str, Any]] = []

        for scenario_id, scenario_df in ordered.groupby("scenario_id", sort=True):
            self.reset()
            for timestamp, ts_df in scenario_df.groupby("timestamp", sort=True):
                ts_int = int(timestamp)
                station_snapshot: dict[str, dict[str, float]] = {}
                for row in ts_df.itertuples(index=False):
                    station_snapshot[str(row.station_id)] = {
                        "position_m": float(row.position_m),
                        "flow_vph": float(row.flow_vph),
                        "speed_kmh": float(row.speed_kmh),
                        "occupancy_pct": float(row.occupancy_pct),
                        "emergency_lane_flow_vph": float(row.emergency_lane_flow_vph),
                        "is_noisy": float(row.is_noisy),
                    }

                step_preds = self.detect_step(ts_int, station_snapshot)
                for pred in step_preds:
                    alarm_state = int(pred["alarm_state"])
                    pred_incident = (
                        int(pred["pred_incident"])
                        if "pred_incident" in pred
                        else int(alarm_state == 2)
                    )
                    raw_score = float(pred["score"])
                    if not math.isfinite(raw_score):
                        raise ValueError(
                            f"Detector '{self.name}' returned non-finite score {raw_score!r} "
                            f"at scenario='{scenario_id}', t={ts_int}, pair='{pred['pair_id']}'."
                        )
                    clamped_score = min(1.0, max(0.0, raw_score))
                    rows.append(
                        {
                            "scenario_id": str(scenario_id),
                            "timestamp": ts_int,
                            "pair_id": str(pred["pair_id"]),
                            "model_name": str(self.name),
                            "alarm_state": alarm_state,
                            "pred_incident": pred_incident,
                            "score": clamped_score,
                        }
                    )

        pred_df = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
        validate_predictions(pred_df)
        return pred_df


class BaseVSLController(ABC):
    """Abstract base class for Variable Speed Limit (VSL) controllers."""

    @abstractmethod
    def reset(self) -> None:
        """Reset controller speed states and hysteresis counters."""

    @abstractmethod
    def compute_speed_limits(
        self,
        timestamp: int,
        pair_alarms: list[dict[str, Any]],
        station_snapshot: dict[str, dict[str, float]],
    ) -> dict[str, float]:
        """Return target posted speed limits (km/h) keyed by station_id (S00..S10)."""
