"""TV 2: Parse SUMO E1 Induction Loop XML output into Data Contract `sensor_data.csv`."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd

from src.common.config import STATION_POSITIONS_M
from src.common.schemas import SENSOR_COLUMNS, validate_sensor_data


def parse_e1_xml(xml_path: Path, scenario_id: str) -> pd.DataFrame:
    """Aggregate 4-lane SUMO E1 XML intervals into per-station 30s DataFrame.

    - Main lanes (`L1`, `L2`, `L3`) are aggregated into `flow_vph`, `speed_kmh`, `occupancy_pct`.
    - Emergency lane (`L0`) flow is captured separately in `emergency_lane_flow_vph`.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Key: (timestamp_end_int, station_id) -> bucket of lane readings
    buckets: dict[tuple[int, str], dict[str, list[float] | float]] = defaultdict(
        lambda: {"flows": [], "speeds": [], "occs": [], "emg_flow": 0.0}
    )

    for elem in root.findall("interval"):
        det_id = elem.attrib["id"]  # Expected format: S00_L0 .. S10_L3
        station_id, lane_tag = det_id.split("_")
        ts_end = int(round(float(elem.attrib["end"])))
        flow_vph = float(elem.attrib.get("flow", 0.0))
        speed_ms = float(elem.attrib.get("speed", -1.0))
        occ_pct = float(elem.attrib.get("occupancy", 0.0))

        key = (ts_end, station_id)
        if lane_tag == "L0":
            buckets[key]["emg_flow"] = flow_vph
        else:
            buckets[key]["flows"].append(flow_vph)  # type: ignore[union-attr]
            buckets[key]["occs"].append(occ_pct)  # type: ignore[union-attr]
            if speed_ms >= 0.0:
                buckets[key]["speeds"].append(speed_ms * 3.6)  # type: ignore[union-attr]

    rows: list[dict] = []
    for (ts, station_id), vals in sorted(buckets.items()):
        flows: list[float] = vals["flows"]  # type: ignore[assignment]
        speeds: list[float] = vals["speeds"]  # type: ignore[assignment]
        occs: list[float] = vals["occs"]  # type: ignore[assignment]
        total_flow = float(sum(flows))
        avg_occ = float(sum(occs) / len(occs)) if occs else 0.0
        avg_speed = float(sum(speeds) / len(speeds)) if speeds else 100.0

        rows.append(
            {
                "scenario_id": scenario_id,
                "timestamp": ts,
                "station_id": station_id,
                "position_m": STATION_POSITIONS_M[station_id],
                "flow_vph": round(max(0.0, total_flow), 2),
                "speed_kmh": round(min(max(avg_speed, 0.0), 130.0), 2),
                "occupancy_pct": round(min(max(avg_occ, 0.0), 100.0), 2),
                "emergency_lane_flow_vph": round(max(0.0, float(vals["emg_flow"])), 2),
                "is_noisy": 0,
            }
        )

    df = pd.DataFrame(rows, columns=SENSOR_COLUMNS)
    validate_sensor_data(df)
    return df
