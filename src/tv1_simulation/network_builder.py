"""SUMO 12-segment Vietnam expressway network, route, and E1 detector XML builder."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from src.common.config import RAW_DATA_DIR, STATION_IDS, load_config

SUMO_FILES_DIR: Path = RAW_DATA_DIR / "sumo_files"
EMERGENCY_SHOULDER_SPEED_KMH: float = 45.0


def ensure_sumo_home() -> None:
    """Populate SUMO_HOME from the eclipse-sumo Python package when unset."""
    if os.environ.get("SUMO_HOME"):
        return
    try:
        import sumo
    except ImportError:
        return
    sumo_home = getattr(sumo, "SUMO_HOME", None)
    if sumo_home:
        os.environ["SUMO_HOME"] = str(sumo_home)


def resolve_sumo_binary(binary_name: str) -> str:
    """Resolve a SUMO executable from PATH, active venv Scripts/bin, or SUMO_HOME/bin."""
    found = shutil.which(binary_name)
    if found:
        return found
    if binary_name not in {"sumo", "sumo-gui", "netconvert"}:
        return binary_name
    candidates: list[Path] = []
    scripts_dir = Path(sys.executable).resolve().parent
    candidates.extend([scripts_dir / f"{binary_name}.exe", scripts_dir / binary_name])
    ensure_sumo_home()
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        bin_dir = Path(sumo_home) / "bin"
        candidates.extend([bin_dir / f"{binary_name}.exe", bin_dir / binary_name])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return binary_name


_STATION_TO_VSL_EDGE: dict[str, str] = {
    station_id: f"seg_{idx:02d}" for idx, station_id in enumerate(STATION_IDS)
}


def station_to_vsl_edge(station_id: str) -> str:
    """Map sensor station S{k:02d} to its upstream 500 m approach edge seg_{k:02d}."""
    if station_id not in _STATION_TO_VSL_EDGE:
        raise ValueError(f"Unknown station_id '{station_id}'. Expected one of {STATION_IDS}.")
    return _STATION_TO_VSL_EDGE[station_id]


def _write_xml(root: ET.Element, target_path: Path) -> Path:
    ET.indent(root, space="  ")
    tree = ET.ElementTree(root)
    tree.write(target_path, encoding="utf-8", xml_declaration=True)
    return target_path


def build_sumo_xml_files(
    output_dir: Path | str = SUMO_FILES_DIR,
    behavior: str = "vn_bad",
    demand_level: str = "medium",
    random_seed: int | None = None,
) -> dict[str, Path]:
    """Generate SUMO XML assets for the 12-segment 6 km Vietnam expressway.

    Topology:
      - 13 priority nodes: n_00 (0 m) .. n_12 (6000 m), spaced every 500 m
      - 12 edges: seg_00 (warm-up 0-500 m), seg_01..seg_10 (study corridor 500-5500 m),
        seg_11 (exit buffer 5500-6000 m), each with 4 lanes (lane 0 emergency shoulder,
        lanes 1..3 main lanes at 100 km/h)
      - Route r_main traversing seg_00 .. seg_11
      - 44 E1 induction loops: S{k:02d}_L{0..3} at pos=5.0 on seg_{k+1:02d}, period 30s
    """
    cfg = load_config()
    highway_cfg = cfg["highway"]
    sensors_cfg = cfg["sensors"]
    sim_cfg = cfg["simulation"]

    behaviors = sim_cfg["behaviors"]
    if behavior not in behaviors:
        raise ValueError(f"Unknown behavior '{behavior}'. Expected one of {sorted(behaviors)}.")

    demand_levels = sim_cfg["demand_levels_vph"]
    if demand_level not in demand_levels:
        raise ValueError(f"Unknown demand_level '{demand_level}'. Expected one of {sorted(demand_levels)}.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_length_m = int(highway_cfg["total_length_m"])
    spacing_m = int(sensors_cfg["spacing_m"])
    num_segments = total_length_m // spacing_m
    num_main_lanes = int(highway_cfg["num_main_lanes"])
    has_emergency = bool(highway_cfg["has_emergency_lane"])
    num_lanes = num_main_lanes + (1 if has_emergency else 0)
    speed_limit_ms = float(highway_cfg["speed_limit_kmh"]) / 3.6
    sampling_interval_s = int(sensors_cfg["sampling_interval_s"])

    duration_s = int(sim_cfg["duration_s"])
    step_length_s = float(sim_cfg["step_length_s"])
    resolved_seed = int(sim_cfg["random_seed"]) if random_seed is None else int(random_seed)

    behavior_cfg = behaviors[behavior]
    demand_vph = float(demand_levels[demand_level])
    truck_left_ratio = float(behavior_cfg["truck_left_lane_ratio"])
    violator_ratio = float(behavior_cfg["emergency_violator_ratio"])
    lc_pushy = float(behavior_cfg["lc_pushy"])
    sigma = float(behavior_cfg["sigma"])

    # 1. highway.nod.xml (13 nodes: n_00..n_12)
    nodes_root = ET.Element("nodes")
    for idx in range(num_segments + 1):
        ET.SubElement(
            nodes_root,
            "node",
            {
                "id": f"n_{idx:02d}",
                "x": f"{idx * spacing_m:.1f}",
                "y": "0.0",
                "type": "priority",
            },
        )
    nodes_path = _write_xml(nodes_root, out_dir / "highway.nod.xml")

    # 2. highway.edg.xml (12 edges: seg_00..seg_11, 4 lanes each)
    edges_root = ET.Element("edges")
    for idx in range(num_segments):
        edge_el = ET.SubElement(
            edges_root,
            "edge",
            {
                "id": f"seg_{idx:02d}",
                "from": f"n_{idx:02d}",
                "to": f"n_{idx + 1:02d}",
                "numLanes": str(num_lanes),
                "speed": f"{speed_limit_ms:.4f}",
            },
        )
        if has_emergency:
            ET.SubElement(
                edge_el,
                "lane",
                {
                    "index": "0",
                    "allow": "emergency custom1",
                    "speed": f"{EMERGENCY_SHOULDER_SPEED_KMH / 3.6:.4f}",
                },
            )
            start_main = 1
        else:
            start_main = 0
        for lane_idx in range(start_main, num_lanes):
            ET.SubElement(
                edge_el,
                "lane",
                {
                    "index": str(lane_idx),
                    "speed": f"{speed_limit_ms:.4f}",
                },
            )
    edges_path = _write_xml(edges_root, out_dir / "highway.edg.xml")

    # 3. highway.rou.xml (vTypes, r_main, and profile-specific traffic flows)
    routes_root = ET.Element("routes")
    ET.SubElement(
        routes_root,
        "vType",
        {
            "id": "car",
            "vClass": "passenger",
            "length": "4.5",
            "maxSpeed": f"{speed_limit_ms:.4f}",
            "accel": "2.6",
            "decel": "4.5",
            "sigma": f"{sigma:.2f}",
            "lcPushy": f"{lc_pushy:.2f}",
        },
    )
    ET.SubElement(
        routes_root,
        "vType",
        {
            "id": "truck",
            "vClass": "truck",
            "length": "10.0",
            "maxSpeed": f"{80.0 / 3.6:.4f}",
            "accel": "1.3",
            "decel": "4.0",
            "sigma": f"{sigma:.2f}",
            "lcPushy": f"{lc_pushy:.2f}",
        },
    )
    ET.SubElement(
        routes_root,
        "vType",
        {
            "id": "obstacle",
            "vClass": "passenger",
            "length": "5.0",
            "maxSpeed": "0.01",
            "color": "1,0,0",
        },
    )
    if truck_left_ratio > 0.0:
        ET.SubElement(
            routes_root,
            "vType",
            {
                "id": "truck_slow_left",
                "vClass": "truck",
                "length": "10.0",
                "maxSpeed": f"{60.0 / 3.6:.4f}",
                "accel": "1.2",
                "decel": "4.0",
                "sigma": f"{sigma:.2f}",
                "lcKeepRight": "0.0",
                "lcStrategic": "0.0",
                "color": "1,0.5,0",
            },
        )
    if violator_ratio > 0.0:
        ET.SubElement(
            routes_root,
            "vType",
            {
                "id": "vn_violator",
                "vClass": "custom1",
                "length": "4.5",
                "maxSpeed": f"{speed_limit_ms:.4f}",
                "accel": "2.8",
                "decel": "4.5",
                "sigma": f"{sigma:.2f}",
                "lcPushy": f"{lc_pushy:.2f}",
                "lcKeepRight": "0.0",
                "lcSpeedGain": "5.0",
                "lcOvertakeRight": "1.0",
                "lcAssertive": "1.5",
                "color": "1,0,1",
            },
        )

    ET.SubElement(
        routes_root,
        "route",
        {
            "id": "r_main",
            "edges": " ".join(f"seg_{idx:02d}" for idx in range(num_segments)),
        },
    )

    base_truck_ratio = 0.20
    car_ratio = max(0.05, 1.0 - base_truck_ratio - truck_left_ratio - violator_ratio)

    ET.SubElement(
        routes_root,
        "flow",
        {
            "id": "f_car",
            "type": "car",
            "route": "r_main",
            "begin": "0",
            "end": str(duration_s),
            "vehsPerHour": f"{demand_vph * car_ratio:.1f}",
            "departLane": "free",
            "departSpeed": "max",
        },
    )
    ET.SubElement(
        routes_root,
        "flow",
        {
            "id": "f_truck",
            "type": "truck",
            "route": "r_main",
            "begin": "0",
            "end": str(duration_s),
            "vehsPerHour": f"{demand_vph * base_truck_ratio:.1f}",
            "departLane": "1",
            "departSpeed": "max",
        },
    )
    if truck_left_ratio > 0.0:
        ET.SubElement(
            routes_root,
            "flow",
            {
                "id": "f_truck_slow_left",
                "type": "truck_slow_left",
                "route": "r_main",
                "begin": "0",
                "end": str(duration_s),
                "vehsPerHour": f"{demand_vph * truck_left_ratio:.1f}",
                "departLane": "3",
                "departSpeed": "max",
            },
        )
    if violator_ratio > 0.0:
        ET.SubElement(
            routes_root,
            "flow",
            {
                "id": "f_vn_violator",
                "type": "vn_violator",
                "route": "r_main",
                "begin": "0",
                "end": str(duration_s),
                "vehsPerHour": f"{demand_vph * violator_ratio:.1f}",
                "departLane": "1",
                "departSpeed": "max",
            },
        )
    routes_path = _write_xml(routes_root, out_dir / "highway.rou.xml")

    # 4. detectors.add.xml (44 E1 loops: S00_L0..S10_L3 at pos=5.0 on seg_{k+1:02d})
    det_root = ET.Element("additional")
    for k, station_id in enumerate(STATION_IDS):
        edge_id = f"seg_{k + 1:02d}"
        for lane_idx in range(num_lanes):
            ET.SubElement(
                det_root,
                "inductionLoop",
                {
                    "id": f"{station_id}_L{lane_idx}",
                    "lane": f"{edge_id}_{lane_idx}",
                    "pos": "5.0",
                    "period": str(sampling_interval_s),
                    "file": "e1_output.xml",
                },
            )
    detectors_path = _write_xml(det_root, out_dir / "detectors.add.xml")

    # 5. highway.sumocfg
    cfg_root = ET.Element("configuration")
    input_el = ET.SubElement(cfg_root, "input")
    ET.SubElement(input_el, "net-file", {"value": "highway.net.xml"})
    ET.SubElement(input_el, "route-files", {"value": "highway.rou.xml"})
    ET.SubElement(input_el, "additional-files", {"value": "detectors.add.xml"})

    time_el = ET.SubElement(cfg_root, "time")
    ET.SubElement(time_el, "begin", {"value": "0"})
    ET.SubElement(time_el, "end", {"value": str(duration_s)})
    ET.SubElement(time_el, "step-length", {"value": f"{step_length_s:.1f}"})

    rng_el = ET.SubElement(cfg_root, "random_number")
    ET.SubElement(rng_el, "seed", {"value": str(resolved_seed)})

    proc_el = ET.SubElement(cfg_root, "processing")
    ET.SubElement(proc_el, "time-to-teleport", {"value": "-1"})
    ET.SubElement(proc_el, "collision.action", {"value": "warn"})

    sumocfg_path = _write_xml(cfg_root, out_dir / "highway.sumocfg")

    return {
        "nodes": nodes_path,
        "edges": edges_path,
        "routes": routes_path,
        "detectors": detectors_path,
        "sumocfg": sumocfg_path,
    }


def compile_sumo_network(
    nodes_path: Path | str,
    edges_path: Path | str,
    output_net_path: Path | str | None = None,
    netconvert_binary: str = "netconvert",
) -> Path:
    """Compile SUMO node & edge XML files into a binary-free .net.xml using netconvert."""
    nodes = Path(nodes_path)
    edges = Path(edges_path)
    if not nodes.is_file():
        raise FileNotFoundError(f"Nodes XML file not found: {nodes}")
    if not edges.is_file():
        raise FileNotFoundError(f"Edges XML file not found: {edges}")

    net_out = Path(output_net_path) if output_net_path is not None else nodes.parent / "highway.net.xml"
    net_out.parent.mkdir(parents=True, exist_ok=True)

    ensure_sumo_home()
    resolved_netconvert = resolve_sumo_binary(netconvert_binary)
    same_dir = nodes.resolve().parent == edges.resolve().parent == net_out.resolve().parent
    cmd = [
        resolved_netconvert,
        "--node-files",
        nodes.name if same_dir else str(nodes),
        "--edge-files",
        edges.name if same_dir else str(edges),
        "-o",
        net_out.name if same_dir else str(net_out),
    ]
    run_cwd = str(nodes.resolve().parent) if same_dir else None
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=run_cwd)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"SUMO '{netconvert_binary}' binary not found. Install Eclipse SUMO and add it to PATH."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"netconvert failed with exit code {exc.returncode}: {exc.stderr.strip()}"
        ) from exc
    return net_out
