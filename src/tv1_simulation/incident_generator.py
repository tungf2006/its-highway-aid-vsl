"""TraCI incident event specification and scenario runner for the 12-segment highway."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common.config import load_config

VALID_INCIDENT_EVENT_TYPES: frozenset[str] = frozenset(
    {"breakdown_1lane", "accident_2lanes"}
)
VALID_MAIN_LANES: frozenset[int] = frozenset({1, 2, 3})


def position_to_edge_offset(position_m: float) -> tuple[str, float]:
    """Map a study-corridor position in [500, 5500) m to (edge_id, local_offset_m)."""
    if isinstance(position_m, bool) or not isinstance(position_m, (int, float)):
        raise ValueError(f"position_m must be a finite number, got {position_m!r}.")
    pos = float(position_m)
    if not math.isfinite(pos):
        raise ValueError(f"position_m must be finite, got {position_m!r}.")

    sensors_cfg = load_config()["sensors"]
    start_m = float(sensors_cfg["start_m"])
    end_m = float(sensors_cfg["end_m"])
    spacing_m = float(sensors_cfg["spacing_m"])

    if not (start_m <= pos < end_m):
        raise ValueError(
            f"position_m={pos} is outside the study corridor [{start_m}, {end_m})."
        )

    seg_idx = int(pos // spacing_m)
    local_offset = float(pos % spacing_m)
    return f"seg_{seg_idx:02d}", local_offset


@dataclass(frozen=True)
class IncidentEvent:
    """Validated highway incident specification for TraCI obstacle injection."""

    scenario_id: str
    incident_id: str
    incident_type: str
    position_m: float
    blocked_lanes: tuple[int, ...]
    start_t: int
    end_t: int

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("scenario_id must be a non-empty string.")
        if not isinstance(self.incident_id, str) or not self.incident_id.strip():
            raise ValueError("incident_id must be a non-empty string.")
        if self.incident_type not in VALID_INCIDENT_EVENT_TYPES:
            raise ValueError(
                f"Invalid incident_type '{self.incident_type}'. "
                f"Expected one of {sorted(VALID_INCIDENT_EVENT_TYPES)}."
            )

        # Validates 500 <= position_m < 5500 and finite numeric type.
        position_to_edge_offset(self.position_m)

        if (
            isinstance(self.start_t, bool)
            or isinstance(self.end_t, bool)
            or not isinstance(self.start_t, int)
            or not isinstance(self.end_t, int)
        ):
            raise ValueError("start_t and end_t must be integers.")
        if self.start_t < 0 or self.start_t >= self.end_t:
            raise ValueError(
                f"Invalid incident time window: require 0 <= start_t < end_t, "
                f"got start_t={self.start_t}, end_t={self.end_t}."
            )

        if isinstance(self.blocked_lanes, (str, bytes)):
            raise ValueError("blocked_lanes must be a sequence of main lane indices in {1, 2, 3}.")
        try:
            lanes_tuple = tuple(self.blocked_lanes)
        except TypeError as exc:
            raise ValueError("blocked_lanes must be an iterable of lane indices.") from exc

        if not lanes_tuple:
            raise ValueError("blocked_lanes must be non-empty.")

        seen: set[int] = set()
        for lane in lanes_tuple:
            if isinstance(lane, bool) or not isinstance(lane, int) or lane not in VALID_MAIN_LANES:
                raise ValueError(
                    f"Invalid blocked lane {lane!r}; must be an integer in {sorted(VALID_MAIN_LANES)}."
                )
            if lane in seen:
                raise ValueError(f"Duplicate lane index {lane} in blocked_lanes.")
            seen.add(lane)

        object.__setattr__(self, "blocked_lanes", lanes_tuple)
        object.__setattr__(self, "position_m", float(self.position_m))


def _load_traci(traci_module: Any | None) -> Any:
    if traci_module is not None:
        return traci_module
    try:
        import traci  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "SUMO/TraCI is unavailable. Install Eclipse SUMO and the 'traci' Python package "
            "or pass a traci_module instance."
        ) from exc
    return traci


def run_sumo_incident_scenario(
    sumocfg_path: Path | str,
    event: IncidentEvent,
    use_gui: bool = False,
    metadata_out: Path | str | None = None,
    traci_module: Any | None = None,
) -> Path:
    """Run a SUMO scenario via TraCI, injecting stopped obstacle vehicles during [start_t, end_t]."""
    if not isinstance(event, IncidentEvent):
        raise ValueError(f"event must be an IncidentEvent, got {type(event).__name__}.")

    cfg_path = Path(sumocfg_path)
    edge_id, local_pos = position_to_edge_offset(event.position_m)
    sim_cfg = load_config()["simulation"]
    duration_s = int(sim_cfg["duration_s"])
    total_steps = max(duration_s, event.end_t + 1)

    traci = _load_traci(traci_module)
    sumo_binary = "sumo-gui" if use_gui else "sumo"

    obstacle_ids: list[str] = []
    traci.start([sumo_binary, "-c", str(cfg_path)])
    try:
        for step in range(total_steps):
            if step == event.start_t:
                for lane_idx in event.blocked_lanes:
                    veh_id = f"obstacle_{event.incident_id}_L{lane_idx}"
                    lane_id = f"{edge_id}_{lane_idx}"
                    traci.vehicle.add(
                        vehID=veh_id,
                        routeID="r_main",
                        typeID="obstacle",
                        departLane=str(lane_idx),
                        departPos=str(local_pos),
                        departSpeed="0",
                    )
                    traci.vehicle.moveTo(veh_id, lane_id, local_pos)
                    traci.vehicle.setSpeed(veh_id, 0.0)
                    obstacle_ids.append(veh_id)

            if step == event.end_t and obstacle_ids:
                for veh_id in obstacle_ids:
                    traci.vehicle.remove(veh_id)
                obstacle_ids.clear()

            traci.simulationStep()
    finally:
        traci.close()

    out_path = (
        Path(metadata_out)
        if metadata_out is not None
        else cfg_path.parent / f"{event.scenario_id}_incident_metadata.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "scenario_id": event.scenario_id,
        "incident_id": event.incident_id,
        "incident_type": event.incident_type,
        "position_m": event.position_m,
        "edge_id": edge_id,
        "local_pos_m": local_pos,
        "blocked_lanes": list(event.blocked_lanes),
        "blocked_lane_ids": [f"{edge_id}_{lane_idx}" for lane_idx in event.blocked_lanes],
        "start_t": event.start_t,
        "end_t": event.end_t,
        "sumocfg_path": str(cfg_path),
    }
    out_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_path
