"""SUMO E1 induction-loop XML parser complying with Data Contract v1.0."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from src.common.config import SAMPLING_INTERVAL_S, SPEED_LIMIT_KMH, STATION_POSITIONS_M
from src.common.schemas import MAX_SPEED_KMH, SENSOR_COLUMNS, VALID_STATION_IDS, validate_sensor_data


def _parse_detector_id(detector_id: str) -> tuple[str, int] | None:
    """Split a SUMO E1 detector ID (e.g. 'S00_L1') into (station_id, lane_index)."""
    if "_" not in detector_id:
        return None
    station_id, lane_tag = detector_id.rsplit("_", 1)
    if station_id not in VALID_STATION_IDS:
        return None
    if not lane_tag.startswith("L") or not lane_tag[1:].isdigit():
        return None
    return station_id, int(lane_tag[1:])


def parse_e1_xml(xml_path: Path | str, scenario_id: str) -> pd.DataFrame:
    """Parse SUMO E1 induction-loop XML output into a validated sensor_data DataFrame.

    Aggregates main lanes (L1..L3): sums flow, averages occupancy, computes flow-weighted
    mean speed (m/s -> km/h, defaulting to SPEED_LIMIT_KMH when all main lanes are empty
    with speed < 0), and extracts shoulder lane (L0) flow into emergency_lane_flow_vph.
    Ignores warm-up ticks where end == 0.
    """
    path = Path(xml_path)
    if not path.is_file():
        raise FileNotFoundError(f"SUMO E1 XML file not found: {path}")
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError("scenario_id must be a non-empty string")

    tree = ET.parse(path)
    root = tree.getroot()

    grouped: dict[tuple[int, str], dict[str, list[tuple[float, float, float]]]] = defaultdict(
        lambda: {"main": [], "emergency": []}
    )

    for elem in root.iter("interval"):
        end_raw = elem.attrib.get("end")
        det_id = elem.attrib.get("id", "")
        if end_raw is None:
            continue

        timestamp = int(round(float(end_raw)))
        if timestamp <= 0 or timestamp % SAMPLING_INTERVAL_S != 0:
            continue

        parsed_id = _parse_detector_id(det_id)
        if parsed_id is None:
            continue
        station_id, lane_idx = parsed_id

        flow = max(0.0, float(elem.attrib.get("flow", 0.0)))
        speed_ms = float(elem.attrib.get("speed", -1.0))
        occupancy = float(elem.attrib.get("occupancy", 0.0))

        bucket = "emergency" if lane_idx == 0 else "main"
        grouped[(timestamp, station_id)][bucket].append((flow, speed_ms, occupancy))

    records: list[dict[str, object]] = []
    for (timestamp, station_id) in sorted(grouped.keys()):
        buckets = grouped[(timestamp, station_id)]
        main_entries = buckets["main"]
        emg_entries = buckets["emergency"]

        emergency_flow = float(sum(entry[0] for entry in emg_entries))
        main_flow = float(sum(entry[0] for entry in main_entries))
        main_occ = (
            float(np.clip(np.mean([entry[2] for entry in main_entries]), 0.0, 100.0))
            if main_entries
            else 0.0
        )

        valid_speed_entries = [(f, s) for f, s, _occ in main_entries if s >= 0.0]
        if not valid_speed_entries:
            speed_kmh = float(SPEED_LIMIT_KMH)
        else:
            valid_flow_sum = sum(f for f, _s in valid_speed_entries)
            if valid_flow_sum > 0.0:
                mean_speed_ms = sum(f * s for f, s in valid_speed_entries) / valid_flow_sum
            else:
                mean_speed_ms = sum(s for _f, s in valid_speed_entries) / len(valid_speed_entries)
            speed_kmh = float(np.clip(mean_speed_ms * 3.6, 0.0, MAX_SPEED_KMH))

        records.append(
            {
                "scenario_id": scenario_id,
                "timestamp": int(timestamp),
                "station_id": station_id,
                "position_m": int(STATION_POSITIONS_M[station_id]),
                "flow_vph": max(0.0, main_flow),
                "speed_kmh": speed_kmh,
                "occupancy_pct": main_occ,
                "emergency_lane_flow_vph": max(0.0, emergency_flow),
                "is_noisy": 0,
            }
        )

    df = pd.DataFrame(records, columns=SENSOR_COLUMNS)
    validate_sensor_data(df)
    return df
