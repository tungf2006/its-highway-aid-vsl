"""Strict TDD unit tests for TV 1 SUMO 12-segment network builder and TraCI incident generator."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from src.tv1_simulation import (
    SUMO_FILES_DIR,
    IncidentEvent,
    ScenarioSpec,
    build_default_scenario_matrix,
    build_sumo_xml_files,
    compile_sumo_network,
    position_to_edge_offset,
    run_batch_scenarios,
    run_sumo_incident_scenario,
    station_to_vsl_edge,
)
from src.tv1_simulation.batch_runner import main as batch_main
from src.tv1_simulation.network_builder import EMERGENCY_SHOULDER_SPEED_KMH


class _FakeVehicleAPI:
    def __init__(self, clock: list[int]) -> None:
        self._clock = clock
        self.added: list[tuple[int, str, dict[str, Any]]] = []
        self.moved: list[tuple[int, str, str, float]] = []
        self.speed_modes: list[tuple[int, str, int]] = []
        self.lc_modes: list[tuple[int, str, int]] = []
        self.speeds: list[tuple[int, str, float]] = []
        self.removed: list[tuple[int, str]] = []
        self._active_ids: set[str] = set()

    def add(self, vehID: str, routeID: str, **kwargs: Any) -> None:
        self.added.append((self._clock[0], vehID, {"routeID": routeID, **kwargs}))
        self._active_ids.add(vehID)

    def moveTo(self, vehID: str, laneID: str, pos: float) -> None:
        self.moved.append((self._clock[0], vehID, laneID, pos))

    def setSpeedMode(self, vehID: str, sm: int) -> None:
        self.speed_modes.append((self._clock[0], vehID, sm))

    def setLaneChangeMode(self, vehID: str, lcm: int) -> None:
        self.lc_modes.append((self._clock[0], vehID, lcm))

    def setSpeed(self, vehID: str, speed: float) -> None:
        self.speeds.append((self._clock[0], vehID, speed))

    def getIDList(self) -> list[str]:
        return sorted(self._active_ids)

    def remove(self, vehID: str) -> None:
        self.removed.append((self._clock[0], vehID))
        self._active_ids.discard(vehID)


class _FakeTraCI:
    def __init__(self, fail_at_step: int | None = None) -> None:
        self._clock: list[int] = [0]
        self._fail_at_step = fail_at_step
        self.started_cmd: list[str] | None = None
        self.close_calls: int = 0
        self.steps_executed: int = 0
        self.vehicle = _FakeVehicleAPI(self._clock)

    def start(self, cmd: list[str]) -> None:
        self.started_cmd = list(cmd)

    def simulationStep(self) -> None:
        if self._fail_at_step is not None and self._clock[0] == self._fail_at_step:
            raise RuntimeError("Simulated TraCI step failure")
        self.steps_executed += 1
        self._clock[0] += 1

    def close(self) -> None:
        self.close_calls += 1


def test_build_sumo_xml_12_segment_topology(tmp_path: Path) -> None:
    paths = build_sumo_xml_files(output_dir=tmp_path, behavior="vn_bad", demand_level="medium")
    assert set(paths.keys()) == {"nodes", "edges", "routes", "detectors", "sumocfg"}
    for file_path in paths.values():
        assert file_path.is_file()

    # 1. Verify 13 nodes n_00..n_12 at 0..6000m
    nodes_root = ET.parse(paths["nodes"]).getroot()
    nodes = nodes_root.findall("node")
    assert len(nodes) == 13
    for idx, node in enumerate(nodes):
        assert node.attrib["id"] == f"n_{idx:02d}"
        assert float(node.attrib["x"]) == pytest.approx(idx * 500.0)
        assert float(node.attrib["y"]) == pytest.approx(0.0)
        assert node.attrib["type"] == "priority"

    # 2. Verify 12 edges seg_00..seg_11, each with 4 lanes and emergency lane 0
    edges_root = ET.parse(paths["edges"]).getroot()
    edges = edges_root.findall("edge")
    assert len(edges) == 12
    for idx, edge in enumerate(edges):
        assert edge.attrib["id"] == f"seg_{idx:02d}"
        assert edge.attrib["from"] == f"n_{idx:02d}"
        assert edge.attrib["to"] == f"n_{idx + 1:02d}"
        assert edge.attrib["numLanes"] == "4"
        lanes = edge.findall("lane")
        assert len(lanes) == 4
        assert [lane.attrib["index"] for lane in lanes] == ["0", "1", "2", "3"]
        assert lanes[0].attrib.get("allow") == "emergency custom1"
        for main_lane in lanes[1:]:
            assert float(main_lane.attrib["speed"]) == pytest.approx(100.0 / 3.6, rel=1e-3)

    # 3. Verify route r_main spans all 12 segments
    routes_root = ET.parse(paths["routes"]).getroot()
    route_el = routes_root.find("route[@id='r_main']")
    assert route_el is not None
    expected_edges = " ".join(f"seg_{idx:02d}" for idx in range(12))
    assert route_el.attrib["edges"] == expected_edges

    # 4. Verify 44 E1 induction loops S{k:02d}_L{0..3} at pos="5.0" on seg_{k+1:02d}, period 30
    det_root = ET.parse(paths["detectors"]).getroot()
    loops = det_root.findall("inductionLoop")
    assert len(loops) == 44
    loops_by_id = {loop.attrib["id"]: loop for loop in loops}
    for k in range(11):
        for lane_idx in range(4):
            loop_id = f"S{k:02d}_L{lane_idx}"
            assert loop_id in loops_by_id
            loop = loops_by_id[loop_id]
            assert loop.attrib["lane"] == f"seg_{k + 1:02d}_{lane_idx}"
            assert float(loop.attrib["pos"]) == pytest.approx(5.0)
            assert int(loop.attrib["period"]) == 30

    # 5. Verify sumocfg XML parses cleanly and disables vehicle teleporting
    cfg_root = ET.parse(paths["sumocfg"]).getroot()
    assert cfg_root.tag == "configuration"
    teleport_el = cfg_root.find("./processing/time-to-teleport")
    assert teleport_el is not None
    assert teleport_el.attrib["value"] == "-1"


def test_network_builder_profiles_and_validation(tmp_path: Path) -> None:
    std_paths = build_sumo_xml_files(output_dir=tmp_path / "std", behavior="vn_standard", demand_level="low")
    std_routes = ET.parse(std_paths["routes"]).getroot()
    std_flow_ids = {fl.attrib["id"] for fl in std_routes.findall("flow")}
    assert "f_car" in std_flow_ids
    assert "f_truck" in std_flow_ids
    assert "f_truck_slow_left" not in std_flow_ids
    assert "f_vn_violator" not in std_flow_ids

    bad_paths = build_sumo_xml_files(output_dir=tmp_path / "bad", behavior="vn_bad", demand_level="high")
    bad_routes = ET.parse(bad_paths["routes"]).getroot()
    bad_flows = {fl.attrib["id"]: fl for fl in bad_routes.findall("flow")}
    bad_vtypes = {vt.attrib["id"]: vt for vt in bad_routes.findall("vType")}
    assert "f_truck_slow_left" in bad_flows
    assert bad_flows["f_truck_slow_left"].attrib["departLane"] == "3"
    assert "f_vn_violator" in bad_flows
    assert bad_vtypes["vn_violator"].attrib["vClass"] == "custom1"

    with pytest.raises(ValueError, match="behavior"):
        build_sumo_xml_files(output_dir=tmp_path / "err1", behavior="unknown_behavior")

    with pytest.raises(ValueError, match="demand"):
        build_sumo_xml_files(output_dir=tmp_path / "err2", demand_level="extreme")


def test_station_to_vsl_edge_and_position_mapping() -> None:
    assert station_to_vsl_edge("S00") == "seg_00"
    assert station_to_vsl_edge("S04") == "seg_04"
    assert station_to_vsl_edge("S10") == "seg_10"

    for bad_station in ("S11", "P00", "seg_00", ""):
        with pytest.raises(ValueError):
            station_to_vsl_edge(bad_station)

    assert position_to_edge_offset(500.0) == ("seg_01", 0.0)
    assert position_to_edge_offset(2750.0) == ("seg_05", 250.0)
    assert position_to_edge_offset(5499.5) == ("seg_10", 499.5)

    for bad_pos in (-10.0, 0.0, 499.9, 5500.0, 6000.0):
        with pytest.raises(ValueError):
            position_to_edge_offset(bad_pos)


def test_incident_event_validation_and_mocked_traci_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert SUMO_FILES_DIR.name == "sumo_files"

    # 1. Validation failures
    with pytest.raises(ValueError):
        IncidentEvent("sc1", "INC01", "accident_2lanes", 499.0, (1, 2), 60, 120)
    with pytest.raises(ValueError):
        IncidentEvent("sc1", "INC01", "accident_2lanes", 5500.0, (1, 2), 60, 120)
    with pytest.raises(ValueError):
        IncidentEvent("sc1", "INC01", "accident_2lanes", 2750.0, (1, 2), 120, 120)
    with pytest.raises(ValueError):
        IncidentEvent("sc1", "INC01", "accident_2lanes", 2750.0, (1, 2), 200, 120)
    with pytest.raises(ValueError):
        IncidentEvent("sc1", "INC01", "accident_2lanes", 2750.0, (), 60, 120)
    with pytest.raises(ValueError):
        IncidentEvent("sc1", "INC01", "accident_2lanes", 2750.0, (0,), 60, 120)
    with pytest.raises(ValueError):
        IncidentEvent("sc1", "INC01", "accident_2lanes", 2750.0, (1, 4), 60, 120)
    with pytest.raises(ValueError):
        IncidentEvent("sc1", "INC01", "none", 2750.0, (1,), 60, 120)
    with pytest.raises(ValueError):
        IncidentEvent("sc1", "INC01", "pileup", 2750.0, (1, 2), 60, 120)

    # 2. Mocked TraCI happy-path lifecycle
    sumocfg_path = tmp_path / "highway.sumocfg"
    sumocfg_path.write_text("<configuration/>", encoding="utf-8")
    meta_path = tmp_path / "meta" / "incident.json"
    event = IncidentEvent(
        scenario_id="vn_bad_high_acc2",
        incident_id="INC01",
        incident_type="accident_2lanes",
        position_m=2750.0,
        blocked_lanes=(1, 2),
        start_t=60,
        end_t=120,
    )

    fake_traci = _FakeTraCI()
    returned_path = run_sumo_incident_scenario(
        sumocfg_path=sumocfg_path,
        event=event,
        use_gui=False,
        metadata_out=meta_path,
        traci_module=fake_traci,
    )

    assert returned_path == meta_path
    assert meta_path.is_file()
    assert fake_traci.started_cmd is not None
    assert fake_traci.started_cmd[0] == "sumo"
    assert str(sumocfg_path) in fake_traci.started_cmd
    assert fake_traci.close_calls == 1

    # Obstacles added at start_t == 60 on seg_05_1 & seg_05_2 at pos 250.0
    assert len(fake_traci.vehicle.added) == 2
    assert {step for step, _, _ in fake_traci.vehicle.added} == {60}
    moved_summary = [(step, lane_id, pos) for step, _, lane_id, pos in fake_traci.vehicle.moved]
    assert moved_summary == [
        (60, "seg_05_1", 250.0),
        (60, "seg_05_2", 250.0),
    ]
    assert all(spd == 0.0 for _, _, spd in fake_traci.vehicle.speeds)

    # Obstacles removed at end_t == 120
    added_ids = [veh_id for _, veh_id, _ in fake_traci.vehicle.added]
    assert [(step, veh_id) for step, veh_id in fake_traci.vehicle.removed] == [
        (120, added_ids[0]),
        (120, added_ids[1]),
    ]

    # Verify JSON metadata written accurately
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["scenario_id"] == "vn_bad_high_acc2"
    assert meta["incident_id"] == "INC01"
    assert meta["incident_type"] == "accident_2lanes"
    assert meta["position_m"] == 2750.0
    assert meta["edge_id"] == "seg_05"
    assert meta["local_pos_m"] == 250.0
    assert meta["blocked_lanes"] == [1, 2]
    assert meta["blocked_lane_ids"] == ["seg_05_1", "seg_05_2"]
    assert meta["start_t"] == 60
    assert meta["end_t"] == 120

    # 3. Mocked TraCI exception path: traci.close() MUST still be called
    failing_traci = _FakeTraCI(fail_at_step=15)
    with pytest.raises(RuntimeError, match="Simulated TraCI step failure"):
        run_sumo_incident_scenario(
            sumocfg_path=sumocfg_path,
            event=event,
            use_gui=True,
            metadata_out=tmp_path / "should_not_exist.json",
            traci_module=failing_traci,
        )
    assert failing_traci.started_cmd is not None
    assert failing_traci.started_cmd[0] == "sumo-gui"
    assert failing_traci.close_calls == 1
    assert not (tmp_path / "should_not_exist.json").exists()

    # 4. Default metadata_out path when omitted
    default_traci = _FakeTraCI()
    default_meta_path = run_sumo_incident_scenario(
        sumocfg_path=sumocfg_path,
        event=event,
        traci_module=default_traci,
    )
    assert default_meta_path == sumocfg_path.parent / "vn_bad_high_acc2_incident_metadata.json"
    assert default_meta_path.is_file()

    # 5. Missing traci module raises a clear RuntimeError
    monkeypatch.setitem(sys.modules, "traci", None)
    with pytest.raises(RuntimeError, match="SUMO/TraCI"):
        run_sumo_incident_scenario(sumocfg_path=sumocfg_path, event=event)

    # 6. Obstacle speed/lane-change modes locked, output_prefix passed, baseline event=None supported
    assert len(fake_traci.vehicle.speed_modes) == 2
    assert all(mode == 0 for _, _, mode in fake_traci.vehicle.speed_modes)
    assert len(fake_traci.vehicle.lc_modes) == 2
    assert all(mode == 0 for _, _, mode in fake_traci.vehicle.lc_modes)

    baseline_traci = _FakeTraCI()
    baseline_meta = run_sumo_incident_scenario(
        sumocfg_path=sumocfg_path,
        event=None,
        scenario_id="vn_bad_high_none",
        output_prefix="vn_bad_high_none_",
        metadata_out=tmp_path / "baseline_meta.json",
        traci_module=baseline_traci,
    )
    assert baseline_traci.started_cmd is not None
    assert "--output-prefix" in baseline_traci.started_cmd
    assert "vn_bad_high_none_" in baseline_traci.started_cmd
    assert baseline_traci.steps_executed == 3600
    assert baseline_traci.vehicle.added == []
    b_meta = json.loads(baseline_meta.read_text(encoding="utf-8"))
    assert b_meta["scenario_id"] == "vn_bad_high_none"
    assert b_meta["incident_type"] == "none"

    # 7. compile_sumo_network raises clear RuntimeError when netconvert binary is missing
    paths = build_sumo_xml_files(output_dir=tmp_path / "net_build")
    with pytest.raises(RuntimeError, match="netconvert"):
        compile_sumo_network(
            paths["nodes"],
            paths["edges"],
            netconvert_binary="__missing_netconvert__",
        )


def test_calibrated_shoulder_and_violator_parameters(tmp_path: Path) -> None:
    paths = build_sumo_xml_files(output_dir=tmp_path / "calib", behavior="vn_bad", demand_level="high")
    edges_root = ET.parse(paths["edges"]).getroot()
    for edge in edges_root.findall("edge"):
        shoulder = edge.find("lane[@index='0']")
        assert shoulder is not None
        assert float(shoulder.attrib["speed"]) == pytest.approx(EMERGENCY_SHOULDER_SPEED_KMH / 3.6, rel=1e-3)

    routes_root = ET.parse(paths["routes"]).getroot()
    violator = routes_root.find("vType[@id='vn_violator']")
    assert violator is not None
    assert violator.attrib["lcKeepRight"] == "0.0"
    assert violator.attrib["lcOvertakeRight"] == "1.0"
    violator_flow = routes_root.find("flow[@id='f_vn_violator']")
    assert violator_flow is not None
    assert violator_flow.attrib["departLane"] == "1"

    cfg_root = ET.parse(paths["sumocfg"]).getroot()
    collision_el = cfg_root.find("./processing/collision.action")
    assert collision_el is not None
    assert collision_el.attrib["value"] == "warn"


def test_batch_runner_matrix_and_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    matrix = build_default_scenario_matrix()
    assert len(matrix) == 15
    assert len({spec.scenario_id for spec in matrix}) == 15

    incident_specs = [spec for spec in matrix if spec.event is not None]
    baseline_specs = [spec for spec in matrix if spec.event is None]
    assert len(incident_specs) == 12
    assert len(baseline_specs) == 3

    class _BatchFakeTraCI(_FakeTraCI):
        def start(self, cmd: list[str]) -> None:
            super().start(cmd)
            cfg_idx = cmd.index("-c") + 1
            cfg_dir = Path(cmd[cfg_idx]).parent
            prefix = ""
            if "--output-prefix" in cmd:
                prefix = cmd[cmd.index("--output-prefix") + 1]
            (cfg_dir / f"{prefix}e1_output.xml").write_text("<detector/>", encoding="utf-8")

    subset = [
        ScenarioSpec("vn_standard_low_brk1", "vn_standard", "low", incident_specs[0].event),
        baseline_specs[0],
    ]
    out_root = tmp_path / "batch_out"
    handoff_dir = tmp_path / "handoff"
    fake_traci = _BatchFakeTraCI()
    summary = run_batch_scenarios(
        output_root=out_root,
        scenarios=subset,
        compile_network=False,
        traci_module=fake_traci,
        handoff_dir=handoff_dir,
        random_seed=77,
    )

    assert len(summary) == 2
    assert (out_root / "batch_manifest.json").is_file()
    for row in summary:
        sid = row["scenario_id"]
        assert row["random_seed"] == 77
        assert (handoff_dir / f"{sid}_e1_output.xml").is_file()
        meta_file = handoff_dir / f"{sid}_incident_metadata.json"
        assert meta_file.is_file()
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        assert meta["behavior"] == row["behavior"]
        assert meta["demand_level"] == row["demand_level"]
        assert meta["random_seed"] == 77

    with pytest.raises(FileNotFoundError, match="e1_output.xml"):
        run_batch_scenarios(
            output_root=tmp_path / "missing_xml",
            scenarios=subset[:1],
            compile_network=False,
            traci_module=_FakeTraCI(),
            handoff_dir=tmp_path / "missing_handoff",
        )

    with pytest.raises(ValueError, match="at least one"):
        run_batch_scenarios(output_root=tmp_path / "empty", scenarios=[], compile_network=False)

    captured_seeds: list[int | None] = []

    def _fake_batch(**kwargs: Any) -> list[dict[str, Any]]:
        captured_seeds.append(kwargs.get("random_seed"))
        return [{"scenario_id": s.scenario_id} for s in kwargs["scenarios"]]

    monkeypatch.setattr("src.tv1_simulation.batch_runner.run_batch_scenarios", _fake_batch)
    assert (
        batch_main(
            [
                "--output-dir",
                str(tmp_path / "cli"),
                "--no-compile",
                "--only",
                "vn_bad_high_none",
                "--seed",
                "99",
            ]
        )
        == 0
    )
    assert captured_seeds == [99]
    with pytest.raises(ValueError, match="No matching scenarios"):
        batch_main(["--only", "nonexistent_scenario"])
