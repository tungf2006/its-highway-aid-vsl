"""TV 1: Build SUMO XML definition files for the 5 km Vietnam Expressway (6 km with buffers).

Geometry (from configs/highway_config.yaml):
- Total length: 6000 m = 500 m warm-up + 5000 m study corridor + 500 m exit buffer
- 4 lanes (SUMO index 0 = rightmost):
    - lane_0: Emergency shoulder (allow="emergency custom1")
    - lane_1: Outer main lane (100 km/h)
    - lane_2: Middle main lane (100 km/h)
    - lane_3: Left passing lane (100 km/h; slow VN trucks may hog this lane)
- 11 E1 induction-loop stations (S00..S10) spaced every 500 m (x = 500..5500 m), 30s period.

Usage:
    python -m src.tv1_simulation.network_builder
Then compile network with SUMO's netconvert:
    netconvert -n src/tv1_simulation/sumo_files/highway.nod.xml \
               -e src/tv1_simulation/sumo_files/highway.edg.xml \
               -o src/tv1_simulation/sumo_files/highway.net.xml
"""

from __future__ import annotations

from pathlib import Path

from src.common.config import STATION_IDS, STATION_POSITIONS_M, load_config

SUMO_FILES_DIR = Path(__file__).resolve().parent / "sumo_files"


def build_sumo_xml_files(
    output_dir: Path = SUMO_FILES_DIR,
    behavior: str = "vn_bad",
    demand_level: str = "medium",
) -> dict[str, Path]:
    """Generate SUMO node, edge, route, E1 detector, and sumocfg XML files."""
    cfg = load_config()
    output_dir.mkdir(parents=True, exist_ok=True)

    total_len = int(cfg["highway"]["total_length_m"])
    speed_ms = round(float(cfg["highway"]["speed_limit_kmh"]) / 3.6, 2)
    sampling_s = int(cfg["sensors"]["sampling_interval_s"])
    duration_s = int(cfg["simulation"]["duration_s"])
    demand_vph = float(cfg["simulation"]["demand_levels_vph"][demand_level])
    beh = cfg["simulation"]["behaviors"][behavior]

    # 1. Nodes XML
    nod_path = output_dir / "highway.nod.xml"
    nod_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<nodes>\n"
        '    <node id="n_start" x="0.0" y="0.0" type="priority"/>\n'
        f'    <node id="n_end" x="{float(total_len):.1f}" y="0.0" type="priority"/>\n'
        "</nodes>\n",
        encoding="utf-8",
    )

    # 2. Edges XML (3 main lanes + 1 emergency lane at index 0)
    edg_path = output_dir / "highway.edg.xml"
    edg_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<edges>\n"
        f'    <edge id="main_hwy" from="n_start" to="n_end" numLanes="4" speed="{speed_ms}">\n'
        f'        <lane index="0" speed="{round(80.0 / 3.6, 2)}" width="3.0" allow="emergency custom1"/>\n'
        f'        <lane index="1" speed="{speed_ms}" width="3.75" disallow="emergency"/>\n'
        f'        <lane index="2" speed="{speed_ms}" width="3.75" disallow="emergency"/>\n'
        f'        <lane index="3" speed="{speed_ms}" width="3.75" disallow="emergency"/>\n'
        "    </edge>\n"
        "</edges>\n",
        encoding="utf-8",
    )

    # 3. Routes & Vehicle Profiles XML (vn_standard vs vn_bad)
    truck_slow_ratio = float(beh["truck_left_lane_ratio"])
    violator_ratio = float(beh["emergency_violator_ratio"])
    car_ratio = max(0.1, 1.0 - 0.15 - truck_slow_ratio - violator_ratio)
    lc_pushy = float(beh["lc_pushy"])
    sigma = float(beh["sigma"])

    rou_path = output_dir / f"highway_{behavior}_{demand_level}.rou.xml"
    rou_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        f'    <vType id="car" vClass="passenger" length="4.5" maxSpeed="{speed_ms}" accel="2.6" decel="4.5" sigma="{sigma}" lcPushy="{lc_pushy}" color="0.2,0.6,1.0"/>',
        f'    <vType id="truck_std" vClass="truck" length="11.0" maxSpeed="{round(80.0 / 3.6, 2)}" accel="1.3" decel="3.5" sigma="{sigma}" lcKeepRight="1.5" color="0.9,0.6,0.1"/>',
        f'    <vType id="truck_slow_left" vClass="truck" length="12.0" maxSpeed="{round(60.0 / 3.6, 2)}" accel="1.1" decel="3.2" sigma="{sigma}" lcKeepRight="0.0" lcCooperative="0.2" color="0.95,0.25,0.2"/>',
        f'    <vType id="vn_violator" vClass="custom1" length="4.7" maxSpeed="{round(110.0 / 3.6, 2)}" accel="2.8" decel="4.8" sigma="{sigma}" lcPushy="0.95" lcSpeedGain="2.5" color="0.85,0.2,0.85"/>',
        '    <route id="r_main" edges="main_hwy"/>',
        f'    <flow id="f_car" type="car" route="r_main" begin="0" end="{duration_s}" vehsPerHour="{round(demand_vph * car_ratio, 1)}" departLane="best" departSpeed="max"/>',
        f'    <flow id="f_truck_std" type="truck_std" route="r_main" begin="0" end="{duration_s}" vehsPerHour="{round(demand_vph * 0.15, 1)}" departLane="1" departSpeed="max"/>',
    ]
    if truck_slow_ratio > 0:
        rou_lines.append(
            f'    <flow id="f_truck_slow_left" type="truck_slow_left" route="r_main" begin="0" end="{duration_s}" vehsPerHour="{round(demand_vph * truck_slow_ratio, 1)}" departLane="3" departSpeed="max"/>'
        )
    if violator_ratio > 0:
        rou_lines.append(
            f'    <flow id="f_vn_violator" type="vn_violator" route="r_main" begin="0" end="{duration_s}" vehsPerHour="{round(demand_vph * violator_ratio, 1)}" departLane="random" departSpeed="max"/>'
        )
    rou_lines.append("</routes>\n")
    rou_path.write_text("\n".join(rou_lines), encoding="utf-8")

    # 4. E1 Induction Loop Detectors (11 stations x 4 lanes)
    det_path = output_dir / "e1_detectors.add.xml"
    det_lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<additional>"]
    for station_id in STATION_IDS:
        pos_m = STATION_POSITIONS_M[station_id]
        for lane_idx in range(4):
            det_id = f"{station_id}_L{lane_idx}"
            det_lines.append(
                f'    <inductionLoop id="{det_id}" lane="main_hwy_{lane_idx}" '
                f'pos="{pos_m}" period="{sampling_s}" file="e1_output.xml"/>'
            )
    det_lines.append("</additional>\n")
    det_path.write_text("\n".join(det_lines), encoding="utf-8")

    # 5. SUMO Config file
    cfg_path = output_dir / f"highway_{behavior}_{demand_level}.sumocfg"
    cfg_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<configuration>\n"
        "    <input>\n"
        '        <net-file value="highway.net.xml"/>\n'
        f'        <route-files value="{rou_path.name}"/>\n'
        '        <additional-files value="e1_detectors.add.xml"/>\n'
        "    </input>\n"
        "    <time>\n"
        '        <begin value="0"/>\n'
        f'        <end value="{duration_s}"/>\n'
        '        <step-length value="1.0"/>\n'
        "    </time>\n"
        "</configuration>\n",
        encoding="utf-8",
    )

    return {
        "nodes": nod_path,
        "edges": edg_path,
        "routes": rou_path,
        "detectors": det_path,
        "sumocfg": cfg_path,
    }


if __name__ == "__main__":
    paths = build_sumo_xml_files(behavior="vn_bad", demand_level="medium")
    for k, v in paths.items():
        print(f"[TV 1] Generated {k}: {v}")
