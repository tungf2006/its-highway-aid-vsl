"""TV 3: California Automatic Incident Detection (AID) Family.

Implements three progressively enhanced detectors sharing `BaseIncidentDetector`:
1. `CaliforniaOriginalDetector` (`cal_orig`): Classic 3-feature test (OCCDF, OCCRDF, DOCCTD).
2. `California7Detector` (`cal_7`): Replaces DOCCTD with downstream occupancy ceiling + persistence
   check to suppress single-interval sensor spikes and recurrent bottlenecks.
3. `California8Detector` (`cal_8`): Adds compression-wave detection & 5-minute suppression window
   to prevent false alarms caused by slow left-lane trucks on Vietnam expressways.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any

from src.common.config import PAIR_IDS, STATION_PAIRS, load_config
from src.common.interfaces import BaseIncidentDetector

EPS = 1e-6


def _compute_continuous_score(occ_df: float, occ_rdf: float, t1: float, t2: float, state: int) -> float:
    """Map California features into a monotonic [0, 1] confidence score for ROC analysis."""
    r1 = occ_df / max(t1, EPS)
    r2 = occ_rdf / max(t2, EPS)
    raw = 0.55 * r1 + 0.45 * r2 - 1.0
    prob = 1.0 / (1.0 + math.exp(-2.2 * raw))
    if state == 2:
        prob = max(prob, 0.75)
    elif state == 0:
        prob = min(prob, 0.49)
    return round(float(min(max(prob, 0.0), 1.0)), 4)


class CaliforniaOriginalDetector(BaseIncidentDetector):
    """Classic California Algorithm (Payne et al.) using OCCDF, OCCRDF, and DOCCTD."""

    name = "cal_orig"

    def __init__(self, t1: float | None = None, t2: float | None = None, t3: float | None = None) -> None:
        cfg = load_config()["california"]["original"]
        self.t1 = float(cfg["T1"] if t1 is None else t1)
        self.t2 = float(cfg["T2"] if t2 is None else t2)
        self.t3 = float(cfg["T3"] if t3 is None else t3)
        self._down_occ_hist: dict[str, deque[float]] = {}
        self._state: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self._down_occ_hist = {pid: deque(maxlen=3) for pid in PAIR_IDS}
        self._state = {pid: 0 for pid in PAIR_IDS}

    def detect_step(
        self, timestamp: int, station_snapshot: dict[str, dict[str, float]]
    ) -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []
        for pair_id, up_s, down_s in STATION_PAIRS:
            occ_up = float(station_snapshot[up_s]["occupancy_pct"])
            occ_down = float(station_snapshot[down_s]["occupancy_pct"])
            hist = self._down_occ_hist[pair_id]
            occ_down_prev2 = hist[0] if len(hist) >= 2 else occ_down
            hist.append(occ_down)

            occ_df = occ_up - occ_down
            occ_rdf = occ_df / max(occ_up, EPS)
            docctd = (occ_down_prev2 - occ_down) / max(occ_down_prev2, EPS)

            prev_state = self._state[pair_id]
            if prev_state == 0:
                if occ_df >= self.t1 and occ_rdf >= self.t2 and docctd >= self.t3:
                    new_state = 2  # Classic California triggers directly on 3-test pass
                elif occ_df >= self.t1 and occ_rdf >= self.t2:
                    new_state = 1
                else:
                    new_state = 0
            else:
                # Stay confirmed while relative occupancy difference remains elevated
                if occ_rdf >= self.t2 and occ_df >= self.t1 * 0.7:
                    new_state = 2
                else:
                    new_state = 0

            self._state[pair_id] = new_state
            outputs.append(
                {
                    "pair_id": pair_id,
                    "alarm_state": new_state,
                    "pred_incident": 1 if new_state == 2 else 0,
                    "score": _compute_continuous_score(occ_df, occ_rdf, self.t1, self.t2, new_state),
                }
            )
        return outputs


class California7Detector(BaseIncidentDetector):
    """California Algorithm #7: Downstream occupancy ceiling + persistence check (reduces FAR)."""

    name = "cal_7"

    def __init__(
        self,
        t1: float | None = None,
        t2: float | None = None,
        t3: float | None = None,
        persistence_steps: int | None = None,
    ) -> None:
        cfg = load_config()["california"]["algo7"]
        self.t1 = float(cfg["T1"] if t1 is None else t1)
        self.t2 = float(cfg["T2"] if t2 is None else t2)
        self.t3 = float(cfg["T3"] if t3 is None else t3)
        self.persistence_steps = int(
            cfg["persistence_steps"] if persistence_steps is None else persistence_steps
        )
        self._state: dict[str, int] = {}
        self._tentative_count: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self._state = {pid: 0 for pid in PAIR_IDS}
        self._tentative_count = {pid: 0 for pid in PAIR_IDS}

    def detect_step(
        self, timestamp: int, station_snapshot: dict[str, dict[str, float]]
    ) -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []
        for pair_id, up_s, down_s in STATION_PAIRS:
            occ_up = float(station_snapshot[up_s]["occupancy_pct"])
            occ_down = float(station_snapshot[down_s]["occupancy_pct"])

            occ_df = occ_up - occ_down
            occ_rdf = occ_df / max(occ_up, EPS)
            cond_incident = (occ_df >= self.t1) and (occ_rdf >= self.t2) and (occ_down <= self.t3)

            prev_state = self._state[pair_id]
            if prev_state == 0:
                if cond_incident:
                    self._tentative_count[pair_id] = 1
                    new_state = 2 if self.persistence_steps <= 1 else 1
                else:
                    self._tentative_count[pair_id] = 0
                    new_state = 0
            elif prev_state == 1:
                if cond_incident:
                    self._tentative_count[pair_id] += 1
                    new_state = 2 if self._tentative_count[pair_id] >= self.persistence_steps else 1
                else:
                    self._tentative_count[pair_id] = 0
                    new_state = 0
            else:  # Confirmed (state == 2)
                if occ_rdf >= self.t2:
                    new_state = 2
                else:
                    self._tentative_count[pair_id] = 0
                    new_state = 0

            self._state[pair_id] = new_state
            outputs.append(
                {
                    "pair_id": pair_id,
                    "alarm_state": new_state,
                    "pred_incident": 1 if new_state == 2 else 0,
                    "score": _compute_continuous_score(occ_df, occ_rdf, self.t1, self.t2, new_state),
                }
            )
        return outputs


class California8Detector(BaseIncidentDetector):
    """California Algorithm #8: Compression-wave suppression for slow-truck shockwaves."""

    name = "cal_8"

    def __init__(
        self,
        t1: float | None = None,
        t2: float | None = None,
        t3: float | None = None,
        t4: float | None = None,
        t5: float | None = None,
        suppression_steps: int | None = None,
    ) -> None:
        cfg = load_config()["california"]["algo8"]
        self.t1 = float(cfg["T1"] if t1 is None else t1)
        self.t2 = float(cfg["T2"] if t2 is None else t2)
        self.t3 = float(cfg["T3"] if t3 is None else t3)
        self.t4 = float(cfg["T4"] if t4 is None else t4)
        self.t5 = float(cfg["T5"] if t5 is None else t5)
        self.suppression_steps = int(
            cfg["suppression_steps"] if suppression_steps is None else suppression_steps
        )
        self._down_occ_hist: dict[str, deque[float]] = {}
        self._state: dict[str, int] = {}
        self._suppress_timer: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self._down_occ_hist = {pid: deque(maxlen=4) for pid in PAIR_IDS}
        self._state = {pid: 0 for pid in PAIR_IDS}
        self._suppress_timer = {pid: 0 for pid in PAIR_IDS}

    def detect_step(
        self, timestamp: int, station_snapshot: dict[str, dict[str, float]]
    ) -> list[dict[str, Any]]:
        """Execute one 30s step of California #8.

        TODO(TV3):
        - Calibrate (T1..T5) and suppression_steps via `grid_search.py` on SUMO `vn_bad` datasets.
        - Analyze trade-off between compression-wave suppression (lower FAR) vs MTTD increase.
        """
        outputs: list[dict[str, Any]] = []
        for pair_id, up_s, down_s in STATION_PAIRS:
            occ_up = float(station_snapshot[up_s]["occupancy_pct"])
            occ_down = float(station_snapshot[down_s]["occupancy_pct"])

            hist = self._down_occ_hist[pair_id]
            prev2 = hist[-2] if len(hist) >= 2 else occ_down
            hist.append(occ_down)

            # Relative change at downstream station: a sharp rise then retreat signals a compression wave
            docctd = (prev2 - occ_down) / max(prev2, EPS)
            wave_detected = (occ_down >= self.t5 and docctd <= -self.t4) or (
                prev2 >= self.t5 and occ_down < prev2 and docctd >= self.t4
            )
            if wave_detected and self._state[pair_id] == 0:
                self._suppress_timer[pair_id] = self.suppression_steps

            occ_df = occ_up - occ_down
            occ_rdf = occ_df / max(occ_up, EPS)
            cond_incident = (occ_df >= self.t1) and (occ_rdf >= self.t2) and (occ_down <= self.t3)

            prev_state = self._state[pair_id]
            suppressed = self._suppress_timer[pair_id] > 0

            if suppressed and prev_state == 0:
                self._suppress_timer[pair_id] -= 1
                new_state = 0
            elif prev_state == 0:
                new_state = 1 if cond_incident else 0
            elif prev_state == 1:
                new_state = 2 if cond_incident else 0
            else:  # Confirmed (state == 2)
                new_state = 2 if (occ_rdf >= self.t2 and occ_df >= self.t1 * 0.6) else 0

            self._state[pair_id] = new_state
            score = _compute_continuous_score(occ_df, occ_rdf, self.t1, self.t2, new_state)
            if suppressed and new_state == 0:
                score = round(min(score, 0.25), 4)

            outputs.append(
                {
                    "pair_id": pair_id,
                    "alarm_state": new_state,
                    "pred_incident": 1 if new_state == 2 else 0,
                    "score": score,
                }
            )
        return outputs
