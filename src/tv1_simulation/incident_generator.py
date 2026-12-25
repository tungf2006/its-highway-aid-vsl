"""TraCI incident event specification and scenario runner for the 12-segment highway."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common.config import SAMPLING_INTERVAL_S, load_config
from src.tv1_simulation.network_builder import ensure_sumo_home, resolve_sumo_binary

VALID_INCIDENT_EVENT_TYPES: frozenset[str] = frozenset({"breakdown_1lane", "accident_2lanes"})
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
        raise ValueError(f"position_m={pos} is outside the study corridor [{start_m}, {end_m}).")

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
        import traci
    except ImportError as exc:
        raise RuntimeError(
            "SUMO/TraCI is unavailable. Install Eclipse SUMO and the 'traci' Python package "
            "or pass a traci_module instance."
        ) from exc
    return traci


def run_sumo_incident_scenario(
    sumocfg_path: Path | str,
    event: IncidentEvent | None = None,
    use_gui: bool = False,
    metadata_out: Path | str | None = None,
    traci_module: Any | None = None,
    scenario_id: str | None = None,
    output_prefix: str | None = None,
    behavior: str | None = None,
    demand_level: str | None = None,
    random_seed: int | None = None,
) -> Path:
    """Run a SUMO scenario via TraCI, optionally injecting stopped obstacle vehicles during [start_t, end_t]."""
    if event is not None and not isinstance(event, IncidentEvent):
        raise ValueError(f"event must be an IncidentEvent or None, got {type(event).__name__}.")

    if event is not None:
        resolved_scenario_id = event.scenario_id
        edge_id: str | None
        local_pos: float | None
        edge_id, local_pos = position_to_edge_offset(event.position_m)
    else:
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            raise ValueError("scenario_id must be a non-empty string when event is None.")
        resolved_scenario_id = scenario_id.strip()
        edge_id = None
        local_pos = None

    cfg_path = Path(sumocfg_path)
    sim_cfg = load_config()["simulation"]
    duration_s = int(sim_cfg["duration_s"])
    if event is not None and event.end_t > duration_s:
        rem = event.end_t % SAMPLING_INTERVAL_S
        total_steps = event.end_t if rem == 0 else event.end_t + (SAMPLING_INTERVAL_S - rem)
    else:
        total_steps = duration_s

    traci = _load_traci(traci_module)
    sumo_binary = "sumo-gui" if use_gui else "sumo"
    sumocfg_arg = str(cfg_path)
    if traci_module is None:
        ensure_sumo_home()
        sumo_binary = resolve_sumo_binary(sumo_binary)
        try:
            rel_cfg = cfg_path.resolve().relative_to(Path.cwd().resolve())
            sumocfg_arg = str(rel_cfg)
        except ValueError:
            pass
    sumo_cmd = [sumo_binary, "-c", sumocfg_arg]
    if output_prefix:
        sumo_cmd.extend(["--output-prefix", output_prefix])

    obstacle_ids: list[str] = []
    traci.start(sumo_cmd)
    try:
        for step in range(total_steps):
            if event is not None and step == event.start_t:
                assert edge_id is not None and local_pos is not None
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
                    if hasattr(traci.vehicle, "setSpeedMode"):
                        traci.vehicle.setSpeedMode(veh_id, 0)
                    if hasattr(traci.vehicle, "setLaneChangeMode"):
                        traci.vehicle.setLaneChangeMode(veh_id, 0)
                    traci.vehicle.setSpeed(veh_id, 0.0)
                    obstacle_ids.append(veh_id)

            if event is not None and step == event.end_t and obstacle_ids:
                active_ids = set(traci.vehicle.getIDList()) if hasattr(traci.vehicle, "getIDList") else None
                for veh_id in obstacle_ids:
                    if active_ids is None or veh_id in active_ids:
                        traci.vehicle.remove(veh_id)
                obstacle_ids.clear()

            traci.simulationStep()
    finally:
        traci.close()

    out_path = (
        Path(metadata_out)
        if metadata_out is not None
        else cfg_path.parent / f"{resolved_scenario_id}_incident_metadata.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "scenario_id": resolved_scenario_id,
        "incident_id": event.incident_id if event is not None else "",
        "incident_type": event.incident_type if event is not None else "none",
        "position_m": event.position_m if event is not None else None,
        "edge_id": edge_id,
        "local_pos_m": local_pos,
        "blocked_lanes": list(event.blocked_lanes) if event is not None else [],
        "blocked_lane_ids": (
            [f"{edge_id}_{lane_idx}" for lane_idx in event.blocked_lanes]
            if event is not None and edge_id is not None
            else []
        ),
        "start_t": event.start_t if event is not None else -1,
        "end_t": event.end_t if event is not None else -1,
        "output_prefix": output_prefix,
        "behavior": behavior,
        "demand_level": demand_level,
        "random_seed": int(sim_cfg["random_seed"]) if random_seed is None else int(random_seed),
        "sumocfg_path": str(cfg_path),
    }
    out_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_path
