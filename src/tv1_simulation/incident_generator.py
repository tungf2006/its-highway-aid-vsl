"""TV 1: TraCI Incident Generator for Vietnam Expressway Scenarios.

Injects realistic incidents into a live SUMO run:
- `breakdown_1lane`: Blocks 1 main lane (`main_hwy_1`)
- `accident_2lanes`: Blocks 2 main lanes (`main_hwy_1` and `main_hwy_2`)

Exports `incident_metadata.json` so TV 2 can build exact pair-level `ground_truth.csv`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from src.common.config import RAW_DATA_DIR, load_config


@dataclass(frozen=True)
class IncidentEvent:
    scenario_id: str
    incident_id: str
    incident_type: str  # "breakdown_1lane" | "accident_2lanes"
    position_m: float   # Between 500 m and 5500 m
    blocked_lanes: tuple[int, ...]
    start_t: int
    end_t: int


def run_sumo_incident_scenario(
    sumocfg_path: Path,
    event: IncidentEvent,
    use_gui: bool = False,
    metadata_out: Path | None = None,
) -> Path:
    """Run one SUMO scenario via TraCI and inject the specified incident event.

    TODO(TV1):
    - Expand into batch runner covering all 12 scenarios (2 behaviors x 3 demands x 2 incident types).
    - Optionally inject an explicit stopped obstacle vehicle via `traci.vehicle.add()` + `setStop()`
      in addition to lane-closure rules for even more realistic car-following shockwaves.
    """
    try:
        import traci  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "TraCI / Eclipse SUMO is required to run live simulations. "
            "Install SUMO and `pip install traci`, or use `python -m src.common.mock_data`."
        ) from exc

    cfg = load_config()
    duration_s = int(cfg["simulation"]["duration_s"])
    sumo_bin = "sumo-gui" if use_gui else "sumo"

    traci.start([sumo_bin, "-c", str(sumocfg_path), "--seed", str(cfg["simulation"]["random_seed"])])
    incident_active = False

    try:
        for step in range(duration_s):
            traci.simulationStep()

            if step == event.start_t and not incident_active:
                for lane_idx in event.blocked_lanes:
                    veh_id = f"inc_{event.incident_id}_L{lane_idx}"
                    traci.vehicle.add(veh_id, routeID="r_main", typeID="car", departLane=str(lane_idx))
                    traci.vehicle.moveTo(veh_id, f"main_hwy_{lane_idx}", event.position_m)
                    traci.vehicle.setSpeed(veh_id, 0.0)
                    traci.vehicle.setColor(veh_id, (255, 0, 0, 255))
                incident_active = True

            if step == event.end_t and incident_active:
                for lane_idx in event.blocked_lanes:
                    veh_id = f"inc_{event.incident_id}_L{lane_idx}"
                    if veh_id in traci.vehicle.getIDList():
                        traci.vehicle.remove(veh_id)
                incident_active = False
    finally:
        traci.close()

    out_path = metadata_out or (RAW_DATA_DIR / f"{event.scenario_id}_metadata.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(event), indent=2), encoding="utf-8")
    return out_path
