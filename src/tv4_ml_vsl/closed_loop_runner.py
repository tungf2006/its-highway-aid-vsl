"""Closed-loop TraCI VSL runner connecting SUMO, AID detectors, and VSL control."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import (
    SAMPLING_INTERVAL_S,
    SPEED_LIMIT_KMH,
    STATION_IDS,
    STATION_POSITIONS_M,
    load_config,
)
from src.common.interfaces import BaseIncidentDetector, BaseVSLController
from src.common.schemas import (
    MAX_SPEED_KMH,
    VSL_COMPARISON_COLUMNS,
    validate_vsl_comparison,
)
from src.tv1_simulation.incident_generator import IncidentEvent, position_to_edge_offset
from src.tv1_simulation.network_builder import station_to_vsl_edge
from src.tv4_ml_vsl.vsl_controller import RuleBasedVSLController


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


def _collect_station_snapshot(
    traci: Any,
    free_flow_speed_kmh: float,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Query edge/lane state from TraCI to build a Data-Contract station snapshot and queue lengths."""
    snapshot: dict[str, dict[str, float]] = {}
    queue_lengths: dict[str, float] = {}

    for idx, sid in enumerate(STATION_IDS):
        det_edge = f"seg_{idx + 1:02d}"
        mean_speed_ms = float(traci.edge.getLastStepMeanSpeed(det_edge))
        occ_pct = float(np.clip(float(traci.edge.getLastStepOccupancy(det_edge)), 0.0, 100.0))
        veh_count = float(max(0, int(traci.edge.getLastStepVehicleNumber(det_edge))))
        halting_count = float(max(0, int(traci.edge.getLastStepHaltingNumber(det_edge))))

        speed_kmh = (
            free_flow_speed_kmh
            if mean_speed_ms < 0.0
            else float(np.clip(mean_speed_ms * 3.6, 0.0, MAX_SPEED_KMH))
        )
        # Approximate 30s flow (veh/h) from edge occupancy count & speed over 500 m segment
        est_flow_vph = max(0.0, (veh_count / 0.5) * speed_kmh)

        emg_lane = f"{det_edge}_0"
        emg_flow_vph = 0.0
        if hasattr(traci, "lane") and hasattr(traci.lane, "getLastStepVehicleNumber"):
            emg_count = float(max(0, int(traci.lane.getLastStepVehicleNumber(emg_lane))))
            emg_speed_ms = float(traci.lane.getLastStepMeanSpeed(emg_lane))
            emg_speed_kmh = max(0.0, emg_speed_ms * 3.6) if emg_speed_ms >= 0.0 else 0.0
            emg_flow_vph = max(0.0, (emg_count / 0.5) * emg_speed_kmh)

        snapshot[sid] = {
            "position_m": float(STATION_POSITIONS_M[sid]),
            "flow_vph": float(est_flow_vph),
            "speed_kmh": float(speed_kmh),
            "occupancy_pct": float(occ_pct),
            "emergency_lane_flow_vph": float(emg_flow_vph),
            "is_noisy": 0.0,
        }
        # Approximate queue length per station from halting vehicle count (7.5 m avg spacing)
        queue_lengths[sid] = float(halting_count * 7.5)

    return snapshot, queue_lengths


def run_closed_loop_vsl_scenario(
    sumocfg_path: Path | str,
    scenario_id: str,
    detector: BaseIncidentDetector,
    vsl_controller: BaseVSLController | None = None,
    vsl_enabled: bool = True,
    event: IncidentEvent | None = None,
    use_gui: bool = False,
    traci_module: Any | None = None,
    output_csv: Path | str | None = None,
) -> pd.DataFrame:
    """Run a closed-loop SUMO TraCI simulation with 30s AID + VSL speed-limit actuation.

    Records ``vsl_comparison.csv`` rows every 30s obeying Data Contract v1.0, where
    ``total_delay_veh_hr`` is cumulative corridor-wide delay from ``t=0`` repeated
    across stations at each timestamp (matching ``compute_vsl_kpi_summary``).
    """
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError("scenario_id must be a non-empty string.")
    if not isinstance(detector, BaseIncidentDetector):
        raise ValueError("detector must implement BaseIncidentDetector.")

    cfg = load_config()
    sim_cfg = cfg["simulation"]
    vsl_cfg = cfg["vsl"]
    duration_s = int(sim_cfg["duration_s"])
    hard_braking_decel = float(vsl_cfg["hard_braking_decel_ms2"])
    normal_speed_kmh = float(vsl_cfg["normal_speed_kmh"])

    controller: BaseVSLController = (
        vsl_controller if vsl_controller is not None else RuleBasedVSLController()
    )
    detector.reset()
    controller.reset()

    if event is not None and event.end_t > duration_s:
        rem = event.end_t % SAMPLING_INTERVAL_S
        total_steps = event.end_t if rem == 0 else event.end_t + (SAMPLING_INTERVAL_S - rem)
    else:
        total_steps = duration_s

    edge_id: str | None = None
    local_pos: float | None = None
    if event is not None:
        edge_id, local_pos = position_to_edge_offset(event.position_m)

    traci = _load_traci(traci_module)
    sumo_binary = "sumo-gui" if use_gui else "sumo"

    obstacle_ids: list[str] = []
    current_posted_speeds: dict[str, float] = {sid: normal_speed_kmh for sid in STATION_IDS}
    cumulative_delay_veh_hr = 0.0
    interval_hard_braking = 0
    rows: list[dict[str, Any]] = []

    traci.start([sumo_binary, "-c", str(Path(sumocfg_path))])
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
                active_ids = set(traci.vehicle.getIDList())
                for veh_id in obstacle_ids:
                    if veh_id in active_ids:
                        traci.vehicle.remove(veh_id)
                obstacle_ids.clear()

            traci.simulationStep()
            sim_t = step + 1

            # Per-step safety & delay accumulation across active non-obstacle vehicles
            active_vehs = [
                vid for vid in traci.vehicle.getIDList() if not str(vid).startswith("obstacle_")
            ]
            free_flow_ms = SPEED_LIMIT_KMH / 3.6
            for vid in active_vehs:
                if hasattr(traci.vehicle, "getAcceleration"):
                    accel = float(traci.vehicle.getAcceleration(vid))
                    if accel <= hard_braking_decel:
                        interval_hard_braking += 1
                if hasattr(traci.vehicle, "getSpeed"):
                    v_ms = max(0.0, float(traci.vehicle.getSpeed(vid)))
                    if v_ms < free_flow_ms:
                        cumulative_delay_veh_hr += (free_flow_ms - v_ms) / free_flow_ms / 3600.0

            if sim_t % SAMPLING_INTERVAL_S == 0:
                snapshot, queue_lengths = _collect_station_snapshot(traci, SPEED_LIMIT_KMH)
                pair_alarms = detector.detect_step(sim_t, snapshot)

                if vsl_enabled:
                    current_posted_speeds = controller.compute_speed_limits(
                        sim_t, pair_alarms, snapshot
                    )
                    for sid, target_kmh in current_posted_speeds.items():
                        traci.edge.setMaxSpeed(station_to_vsl_edge(sid), float(target_kmh) / 3.6)

                for sid in STATION_IDS:
                    rows.append(
                        {
                            "scenario_id": scenario_id.strip(),
                            "vsl_enabled": int(bool(vsl_enabled)),
                            "timestamp": int(sim_t),
                            "station_id": sid,
                            "posted_speed_kmh": float(current_posted_speeds[sid]),
                            "mean_speed_kmh": float(snapshot[sid]["speed_kmh"]),
                            "queue_length_m": float(queue_lengths[sid]),
                            "total_delay_veh_hr": float(cumulative_delay_veh_hr),
                            "hard_braking_count": int(interval_hard_braking) if sid == STATION_IDS[0] else 0,
                        }
                    )
                interval_hard_braking = 0
    finally:
        traci.close()

    df = pd.DataFrame(rows, columns=VSL_COMPARISON_COLUMNS)
    validate_vsl_comparison(df)
    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
    return df
