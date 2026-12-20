"""Safety-limited, hysteresis-guarded Variable Speed Limit (VSL) controller."""

from __future__ import annotations

from typing import Any

from src.common.config import STATION_IDS, STATION_PAIRS, load_config
from src.common.interfaces import BaseVSLController

PAIR_TO_UPSTREAM_IDX: dict[str, int] = {
    pair_id: idx for idx, (pair_id, _up_s, _down_s) in enumerate(STATION_PAIRS)
}


class RuleBasedVSLController(BaseVSLController):
    """Upstream speed-harmonization VSL controller with safety rate-limit & hysteresis.

    When a confirmed incident occurs at pair ``P_k``:
    - Target posted speeds are ``S_k -> 60``, ``S_{k-1} -> 80``, ``S_{k-2} -> 80``
      (all other stations ``100 km/h``), taking ``min()`` across overlapping incidents
      and ignoring out-of-bounds indices (never wrapping negative station indices).
    - Note on downstream release boundary: ``S_{k+1}`` intentionally remains ``100 km/h``
      (``release_mode="immediate"`` contract verified by ``tests/test_tv4_ml_vsl.py``),
      which produces a benign ``+40 km/h`` exit jump flagged under
      ``downstream_release_violations`` in ``compute_vsl_safety_metrics()`` while keeping
      ``upstream_decel_violations == 0``. Opt-in ``release_mode="gradual_downstream"``
      (``S_{k+1} -> 80 km/h``) is planned in ``docs/FUTURE_DEVELOPMENT_PLAN.md``.
    - Speed drops and restorations are capped at ``max_step_change_kmh`` (default ``20 km/h``)
      per 30-second control step.
    - After an incident clears (target > current), each affected station holds its current
      speed for ``min_hold_steps`` (default ``2`` steps = 60s) before ramping back up.
    """

    def __init__(
        self,
        normal_speed_kmh: float | None = None,
        upstream_1_speed_kmh: float | None = None,
        upstream_2_speed_kmh: float | None = None,
        upstream_3_speed_kmh: float | None = None,
        max_step_change_kmh: float | None = None,
        min_hold_steps: int | None = None,
    ) -> None:
        vsl_cfg = load_config()["vsl"]
        self.normal_speed_kmh: float = float(
            vsl_cfg["normal_speed_kmh"] if normal_speed_kmh is None else normal_speed_kmh
        )
        self.upstream_1_speed_kmh: float = float(
            vsl_cfg["upstream_1_speed_kmh"] if upstream_1_speed_kmh is None else upstream_1_speed_kmh
        )
        self.upstream_2_speed_kmh: float = float(
            vsl_cfg["upstream_2_speed_kmh"] if upstream_2_speed_kmh is None else upstream_2_speed_kmh
        )
        self.upstream_3_speed_kmh: float = float(
            vsl_cfg["upstream_3_speed_kmh"] if upstream_3_speed_kmh is None else upstream_3_speed_kmh
        )
        self.max_step_change_kmh: float = float(
            vsl_cfg["max_step_change_kmh"] if max_step_change_kmh is None else max_step_change_kmh
        )
        self.min_hold_steps: int = int(
            vsl_cfg["min_hold_steps"] if min_hold_steps is None else min_hold_steps
        )

        if self.max_step_change_kmh <= 0.0:
            raise ValueError(f"max_step_change_kmh must be > 0, got {self.max_step_change_kmh}")
        if self.min_hold_steps < 0:
            raise ValueError(f"min_hold_steps must be >= 0, got {self.min_hold_steps}")

        self._current_speeds: dict[str, float] = {}
        self._hold_counters: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        """Restore all stations to normal speed limit and zero all hold counters."""
        self._current_speeds = {sid: self.normal_speed_kmh for sid in STATION_IDS}
        self._hold_counters = {sid: 0 for sid in STATION_IDS}

    def _compute_target_speeds(self, pair_alarms: list[dict[str, Any]]) -> dict[str, float]:
        targets: dict[str, float] = {sid: self.normal_speed_kmh for sid in STATION_IDS}
        # Upstream-only deceleration cascade (S_k=60, S_{k-1}=80, S_{k-2}=80); S_{k+1} stays 100 km/h
        # (immediate downstream release — see class docstring & docs/FUTURE_DEVELOPMENT_PLAN.md).
        cascade_offsets: tuple[tuple[int, float], ...] = (
            (0, self.upstream_1_speed_kmh),
            (1, self.upstream_2_speed_kmh),
            (2, self.upstream_3_speed_kmh),
        )

        for alarm in pair_alarms:
            is_confirmed = int(alarm.get("alarm_state", 0)) == 2 or int(alarm.get("pred_incident", 0)) == 1
            if not is_confirmed:
                continue

            pair_id = str(alarm.get("pair_id", ""))
            inc_idx = PAIR_TO_UPSTREAM_IDX.get(pair_id)
            if inc_idx is None:
                continue

            for offset, target_speed in cascade_offsets:
                station_idx = inc_idx - offset
                # Guard strictly against negative wrap-around (e.g. P00 -> S10)
                if 0 <= station_idx < len(STATION_IDS):
                    sid = STATION_IDS[station_idx]
                    targets[sid] = min(targets[sid], target_speed)

        return targets

    def compute_speed_limits(
        self,
        timestamp: int,
        pair_alarms: list[dict[str, Any]],
        station_snapshot: dict[str, dict[str, float]],
    ) -> dict[str, float]:
        """Compute rate-limited and hysteresis-guarded speed limits for S00..S10."""
        _ = (timestamp, station_snapshot)
        targets = self._compute_target_speeds(pair_alarms)

        for sid in STATION_IDS:
            curr = self._current_speeds[sid]
            target = targets[sid]

            if target < curr:
                # Safety step-down: never drop more than max_step_change_kmh per step
                self._current_speeds[sid] = max(target, curr - self.max_step_change_kmh)
                self._hold_counters[sid] = 0
            elif target == curr:
                # Stable at target (either holding active incident speed or normal limit)
                self._hold_counters[sid] = 0
            else:
                # Target > current: enforce min_hold_steps before ramping up +20 km/h/step
                if self._hold_counters[sid] < self.min_hold_steps:
                    self._hold_counters[sid] += 1
                else:
                    new_speed = min(target, curr + self.max_step_change_kmh)
                    self._current_speeds[sid] = new_speed
                    if new_speed >= target:
                        self._hold_counters[sid] = 0

        return dict(self._current_speeds)
