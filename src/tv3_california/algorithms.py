"""California AID detector family: Original, Algorithm #7, and Algorithm #8 (Spec §5.4)."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

from src.common.config import PAIR_IDS, STATION_PAIRS, load_config
from src.common.interfaces import BaseIncidentDetector

_EPS: float = 1e-6


def _compute_occ_metrics(
    occ_up: float,
    occ_down: float,
    occ_down_prev2: float,
) -> tuple[float, float, float]:
    """Compute (OCCDF, OCCRDF, DOCCTD) safely guarding against zero occupancy."""
    occdf = occ_up - occ_down
    occrdf = (occdf / occ_up) if occ_up > _EPS else 0.0
    if occ_down_prev2 > _EPS:
        docctd = (occ_down_prev2 - occ_down) / occ_down_prev2
    elif occ_down > _EPS:
        docctd = -1.0
    else:
        docctd = 0.0
    return occdf, occrdf, docctd


def _compute_continuous_score(
    occdf: float,
    occrdf: float,
    t1: float,
    t2: float,
    alarm_state: int,
    suppressed: bool = False,
) -> float:
    """Map spatial contrast and state machine output into a monotonic [0.0, 1.0] ROC score."""
    occdf_norm = min(1.0, max(0.0, occdf / max(2.0 * t1, 1.0)))
    occrdf_norm = min(1.0, max(0.0, occrdf / max(2.0 * t2, _EPS)))
    base = 0.5 * occdf_norm + 0.5 * occrdf_norm

    if suppressed:
        raw = 0.15 * base
    elif alarm_state == 0:
        raw = 0.45 * base
    elif alarm_state == 1:
        raw = 0.45 + 0.25 * base
    else:
        raw = 0.75 + 0.25 * base

    return float(min(1.0, max(0.0, raw)))


class CaliforniaOriginalDetector(BaseIncidentDetector):
    """Original 3-test California AID algorithm (OCCDF, OCCRDF, DOCCTD)."""

    name: str = "cal_orig"

    def __init__(
        self,
        t1: float | None = None,
        t2: float | None = None,
        t3: float | None = None,
    ) -> None:
        cfg = load_config()["california"]["original"]
        self.t1: float = float(cfg["T1"] if t1 is None else t1)
        self.t2: float = float(cfg["T2"] if t2 is None else t2)
        self.t3: float = float(cfg["T3"] if t3 is None else t3)
        self._down_occ_hist: dict[str, deque[float]] = {}
        self._state: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self._down_occ_hist = {pair_id: deque(maxlen=3) for pair_id in PAIR_IDS}
        self._state = {pair_id: 0 for pair_id in PAIR_IDS}

    def detect_step(
        self,
        timestamp: int,
        station_snapshot: dict[str, dict[str, float]],
    ) -> list[dict[str, Any]]:
        del timestamp
        outputs: list[dict[str, Any]] = []

        for pair_id, up_s, down_s in STATION_PAIRS:
            if up_s not in station_snapshot or down_s not in station_snapshot:
                continue

            occ_up = float(station_snapshot[up_s]["occupancy_pct"])
            occ_down = float(station_snapshot[down_s]["occupancy_pct"])

            hist = self._down_occ_hist[pair_id]
            hist.append(occ_down)
            occ_down_prev2 = hist[0]

            occdf, occrdf, docctd = _compute_occ_metrics(occ_up, occ_down, occ_down_prev2)
            state = self._state[pair_id]

            if state == 0:
                if occdf >= self.t1 and occrdf >= self.t2 and docctd >= self.t3:
                    new_state = 2
                elif occdf >= self.t1 and occrdf >= self.t2:
                    new_state = 1
                else:
                    new_state = 0
            else:
                if occrdf >= self.t2 and occdf >= 0.7 * self.t1:
                    new_state = 2
                else:
                    new_state = 0

            self._state[pair_id] = new_state
            score = _compute_continuous_score(occdf, occrdf, self.t1, self.t2, new_state)
            outputs.append(
                {
                    "pair_id": pair_id,
                    "alarm_state": new_state,
                    "pred_incident": int(new_state == 2),
                    "score": score,
                }
            )

        return outputs


class California7Detector(BaseIncidentDetector):
    """California Algorithm #7 with downstream occupancy cap and persistence filtering."""

    name: str = "cal_7"

    def __init__(
        self,
        t1: float | None = None,
        t2: float | None = None,
        t3: float | None = None,
        persistence_steps: int | None = None,
    ) -> None:
        cfg = load_config()["california"]["algo7"]
        self.t1: float = float(cfg["T1"] if t1 is None else t1)
        self.t2: float = float(cfg["T2"] if t2 is None else t2)
        self.t3: float = float(cfg["T3"] if t3 is None else t3)
        self.persistence_steps: int = int(
            cfg["persistence_steps"] if persistence_steps is None else persistence_steps
        )
        if self.persistence_steps < 1:
            raise ValueError(f"persistence_steps must be >= 1; got {self.persistence_steps}")

        self._tentative_count: dict[str, int] = {}
        self._state: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self._tentative_count = {pair_id: 0 for pair_id in PAIR_IDS}
        self._state = {pair_id: 0 for pair_id in PAIR_IDS}

    def save_thresholds(self, path: str | Path) -> Path:
        """Persist tuned California #7 thresholds to JSON for Sim-to-Real inference."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.name,
            "t1": self.t1,
            "t2": self.t2,
            "t3": self.t3,
            "persistence_steps": self.persistence_steps,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_thresholds(cls, path: str | Path) -> California7Detector:
        """Restore a California7Detector from a saved JSON threshold file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            t1=payload["t1"],
            t2=payload["t2"],
            t3=payload["t3"],
            persistence_steps=payload["persistence_steps"],
        )

    def detect_step(
        self,
        timestamp: int,
        station_snapshot: dict[str, dict[str, float]],
    ) -> list[dict[str, Any]]:
        del timestamp
        outputs: list[dict[str, Any]] = []

        for pair_id, up_s, down_s in STATION_PAIRS:
            if up_s not in station_snapshot or down_s not in station_snapshot:
                continue

            occ_up = float(station_snapshot[up_s]["occupancy_pct"])
            occ_down = float(station_snapshot[down_s]["occupancy_pct"])
            occdf, occrdf, _docctd = _compute_occ_metrics(occ_up, occ_down, occ_down)

            cond = (occdf >= self.t1) and (occrdf >= self.t2) and (occ_down <= self.t3)
            state = self._state[pair_id]

            if state == 2:
                if occrdf >= self.t2:
                    new_state = 2
                else:
                    new_state = 0
                    self._tentative_count[pair_id] = 0
            else:
                if cond:
                    count = self._tentative_count[pair_id] + 1
                    self._tentative_count[pair_id] = count
                    new_state = 2 if count >= self.persistence_steps else 1
                else:
                    self._tentative_count[pair_id] = 0
                    new_state = 0

            self._state[pair_id] = new_state
            score = _compute_continuous_score(occdf, occrdf, self.t1, self.t2, new_state)
            outputs.append(
                {
                    "pair_id": pair_id,
                    "alarm_state": new_state,
                    "pred_incident": int(new_state == 2),
                    "score": score,
                }
            )

        return outputs


class California8Detector(BaseIncidentDetector):
    """California Algorithm #8 with compression-wave suppression window and persistence."""

    name: str = "cal_8"

    def __init__(
        self,
        t1: float | None = None,
        t2: float | None = None,
        t3: float | None = None,
        t4: float | None = None,
        t5: float | None = None,
        persistence_steps: int | None = None,
        suppression_steps: int | None = None,
    ) -> None:
        cfg = load_config()["california"]["algo8"]
        self.t1: float = float(cfg["T1"] if t1 is None else t1)
        self.t2: float = float(cfg["T2"] if t2 is None else t2)
        self.t3: float = float(cfg["T3"] if t3 is None else t3)
        self.t4: float = float(cfg["T4"] if t4 is None else t4)
        self.t5: float = float(cfg["T5"] if t5 is None else t5)
        self.persistence_steps: int = int(
            cfg.get("persistence_steps", 2)
            if persistence_steps is None
            else persistence_steps
        )
        self.suppression_steps: int = int(
            cfg["suppression_steps"] if suppression_steps is None else suppression_steps
        )
        if self.persistence_steps < 1:
            raise ValueError(f"persistence_steps must be >= 1; got {self.persistence_steps}")
        if self.suppression_steps < 0:
            raise ValueError(f"suppression_steps must be >= 0; got {self.suppression_steps}")

        self._down_occ_hist: dict[str, deque[float]] = {}
        self._suppress_timer: dict[str, int] = {}
        self._tentative_count: dict[str, int] = {}
        self._state: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self._down_occ_hist = {pair_id: deque(maxlen=3) for pair_id in PAIR_IDS}
        self._suppress_timer = {pair_id: 0 for pair_id in PAIR_IDS}
        self._tentative_count = {pair_id: 0 for pair_id in PAIR_IDS}
        self._state = {pair_id: 0 for pair_id in PAIR_IDS}

    def save_thresholds(self, path: str | Path) -> Path:
        """Persist tuned California #8 thresholds to JSON for Sim-to-Real inference."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.name,
            "t1": self.t1,
            "t2": self.t2,
            "t3": self.t3,
            "t4": self.t4,
            "t5": self.t5,
            "persistence_steps": self.persistence_steps,
            "suppression_steps": self.suppression_steps,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_thresholds(cls, path: str | Path) -> California8Detector:
        """Restore a California8Detector from a saved JSON threshold file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            t1=payload["t1"],
            t2=payload["t2"],
            t3=payload["t3"],
            t4=payload["t4"],
            t5=payload["t5"],
            persistence_steps=payload["persistence_steps"],
            suppression_steps=payload["suppression_steps"],
        )

    def detect_step(
        self,
        timestamp: int,
        station_snapshot: dict[str, dict[str, float]],
    ) -> list[dict[str, Any]]:
        del timestamp
        outputs: list[dict[str, Any]] = []

        for pair_id, up_s, down_s in STATION_PAIRS:
            if up_s not in station_snapshot or down_s not in station_snapshot:
                continue

            occ_up = float(station_snapshot[up_s]["occupancy_pct"])
            occ_down = float(station_snapshot[down_s]["occupancy_pct"])

            hist = self._down_occ_hist[pair_id]
            hist.append(occ_down)
            occ_down_prev2 = hist[0]

            occdf, occrdf, docctd = _compute_occ_metrics(occ_up, occ_down, occ_down_prev2)
            cond = (occdf >= self.t1) and (occrdf >= self.t2) and (occ_down <= self.t3)
            # Suppression engages ONLY on a downstream occupancy surge (compression wave arriving from downstream),
            # never on a downstream occupancy drop (which is the physical signature of a real upstream incident).
            wave_detected = occ_down >= self.t5 and docctd <= -self.t4

            state = self._state[pair_id]
            suppressed = False

            if state == 2:
                if occrdf >= self.t2 and occdf >= 0.6 * self.t1:
                    new_state = 2
                else:
                    new_state = 0
                    self._tentative_count[pair_id] = 0
            elif state == 1:
                if cond:
                    count = self._tentative_count[pair_id] + 1
                    self._tentative_count[pair_id] = count
                    new_state = 2 if count >= self.persistence_steps else 1
                else:
                    self._tentative_count[pair_id] = 0
                    new_state = 0
            else:
                if self._suppress_timer[pair_id] > 0:
                    # Countdown active window without resetting on subsequent wave steps
                    self._suppress_timer[pair_id] -= 1
                    self._tentative_count[pair_id] = 0
                    new_state = 0
                    suppressed = True
                elif self.suppression_steps > 0 and wave_detected:
                    # Engage suppression for exactly suppression_steps intervals (including current)
                    self._suppress_timer[pair_id] = self.suppression_steps - 1
                    self._tentative_count[pair_id] = 0
                    new_state = 0
                    suppressed = True
                elif cond:
                    count = self._tentative_count[pair_id] + 1
                    self._tentative_count[pair_id] = count
                    new_state = 2 if count >= self.persistence_steps else 1
                else:
                    self._tentative_count[pair_id] = 0
                    new_state = 0

            self._state[pair_id] = new_state
            score = _compute_continuous_score(
                occdf,
                occrdf,
                self.t1,
                self.t2,
                new_state,
                suppressed=suppressed,
            )
            outputs.append(
                {
                    "pair_id": pair_id,
                    "alarm_state": new_state,
                    "pred_incident": int(new_state == 2),
                    "score": score,
                }
            )

        return outputs
