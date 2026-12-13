"""TV 4: Variable Speed Limit (VSL) Controller (100 -> 80 -> 60 km/h) + TraCI Closed-loop Hook."""

from __future__ import annotations

from typing import Any

from src.common.config import PAIR_IDS, STATION_IDS, load_config
from src.common.interfaces import BaseVSLController


class RuleBasedVSLController(BaseVSLController):
    """Cascaded upstream VSL controller with safety rate-limit & anti-oscillation hysteresis.

    When an incident is confirmed at pair `P_k` (between `S_k` and `S_{k+1}`):
    - Station `S_k` (500 m upstream of bottleneck): target 60 km/h
    - Station `S_{k-1}` and `S_{k-2}` (1000–1500 m upstream): target 80 km/h
    - All other stations: 100 km/h
    Safety rule: posted speed changes at most `max_step_change_kmh` (20 km/h) per 30s control step.
    """

    def __init__(self) -> None:
        cfg = load_config()["vsl"]
        self.normal_speed = float(cfg["normal_speed_kmh"])
        self.up1_speed = float(cfg["upstream_1_speed_kmh"])
        self.up2_speed = float(cfg["upstream_2_speed_kmh"])
        self.up3_speed = float(cfg["upstream_3_speed_kmh"])
        self.max_step_change = float(cfg["max_step_change_kmh"])
        self.min_hold_steps = int(cfg["min_hold_steps"])
        self._current_limits: dict[str, float] = {}
        self._hold_counters: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self._current_limits = {sid: self.normal_speed for sid in STATION_IDS}
        self._hold_counters = {sid: 0 for sid in STATION_IDS}

    def compute_speed_limits(
        self,
        timestamp: int,
        pair_alarms: list[dict[str, Any]],
        station_snapshot: dict[str, dict[str, float]],
    ) -> dict[str, float]:
        targets = {sid: self.normal_speed for sid in STATION_IDS}

        # Apply cascaded upstream speed reductions for every confirmed incident pair
        for alarm in pair_alarms:
            if int(alarm["pred_incident"]) == 1:
                p_idx = PAIR_IDS.index(str(alarm["pair_id"]))
                if p_idx >= 0:
                    targets[STATION_IDS[p_idx]] = min(targets[STATION_IDS[p_idx]], self.up1_speed)
                if p_idx - 1 >= 0:
                    targets[STATION_IDS[p_idx - 1]] = min(targets[STATION_IDS[p_idx - 1]], self.up2_speed)
                if p_idx - 2 >= 0:
                    targets[STATION_IDS[p_idx - 2]] = min(targets[STATION_IDS[p_idx - 2]], self.up3_speed)

        # Enforce safety step-change limit and hold hysteresis
        updated: dict[str, float] = {}
        for sid in STATION_IDS:
            curr = self._current_limits[sid]
            tgt = targets[sid]

            if tgt < curr:
                next_spd = max(tgt, curr - self.max_step_change)
                self._hold_counters[sid] = self.min_hold_steps
            elif tgt > curr:
                if self._hold_counters[sid] > 0:
                    self._hold_counters[sid] -= 1
                    next_spd = curr
                else:
                    next_spd = min(tgt, curr + self.max_step_change)
            else:
                if self._hold_counters[sid] > 0 and curr < self.normal_speed:
                    self._hold_counters[sid] -= 1
                next_spd = curr

            self._current_limits[sid] = next_spd
            updated[sid] = next_spd

        return updated
