"""Strict TDD unit tests for TV 2 Sensor Pipeline (parser, noise_injector, ground_truth)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.config import PAIR_IDS, STATION_POSITIONS_M
from src.common.schemas import validate_ground_truth, validate_sensor_data
from src.tv2_sensor_pipeline.ground_truth import build_ground_truth, locate_pair_for_position
from src.tv2_sensor_pipeline.noise_injector import NOISE_PROFILES, inject_sensor_noise
from src.tv2_sensor_pipeline.parser import parse_e1_xml


def test_parse_e1_xml_aggregates_lanes_and_emergency_flow(tmp_path: Path) -> None:
    """Sums L1..L3 flow, averages occupancy, computes flow-weighted speed (km/h), extracts L0."""
    xml_content = """<?xml version="1.0" encoding="UTF-8"?>
<detector>
    <!-- Station S00 at t=30s -->
    <interval begin="0.00" end="30.00" id="S00_L0" flow="240.00" occupancy="4.00" speed="15.00"/>
    <interval begin="0.00" end="30.00" id="S00_L1" flow="1000.00" occupancy="10.00" speed="20.00"/>
    <interval begin="0.00" end="30.00" id="S00_L2" flow="2000.00" occupancy="20.00" speed="25.00"/>
    <interval begin="0.00" end="30.00" id="S00_L3" flow="1000.00" occupancy="30.00" speed="30.00"/>
    <!-- Station S01 at t=30s (no L0 violators) -->
    <interval begin="0.00" end="30.00" id="S01_L0" flow="0.00" occupancy="0.00" speed="-1.00"/>
    <interval begin="0.00" end="30.00" id="S01_L1" flow="600.00" occupancy="6.00" speed="25.00"/>
    <interval begin="0.00" end="30.00" id="S01_L2" flow="600.00" occupancy="9.00" speed="25.00"/>
    <interval begin="0.00" end="30.00" id="S01_L3" flow="600.00" occupancy="12.00" speed="25.00"/>
    <!-- Station S00 at t=60s -->
    <interval begin="30.00" end="60.00" id="S00_L0" flow="120.00" occupancy="2.00" speed="18.00"/>
    <interval begin="30.00" end="60.00" id="S00_L1" flow="1200.00" occupancy="15.00" speed="20.00"/>
    <interval begin="30.00" end="60.00" id="S00_L2" flow="1200.00" occupancy="15.00" speed="20.00"/>
    <interval begin="30.00" end="60.00" id="S00_L3" flow="1200.00" occupancy="15.00" speed="20.00"/>
</detector>
"""
    xml_file = tmp_path / "e1_output.xml"
    xml_file.write_text(xml_content, encoding="utf-8")

    df = parse_e1_xml(xml_file, scenario_id="vn_bad_high_acc2")
    validate_sensor_data(df)

    assert len(df) == 3
    assert (df["is_noisy"] == 0).all()
    assert (df["scenario_id"] == "vn_bad_high_acc2").all()

    row_s00_30 = df[(df["station_id"] == "S00") & (df["timestamp"] == 30)].iloc[0]
    assert row_s00_30["position_m"] == STATION_POSITIONS_M["S00"]
    assert row_s00_30["flow_vph"] == pytest.approx(4000.0)
    assert row_s00_30["occupancy_pct"] == pytest.approx(20.0)
    # Flow-weighted speed: (1000*20 + 2000*25 + 1000*30) / 4000 = 25.0 m/s -> 90.0 km/h
    assert row_s00_30["speed_kmh"] == pytest.approx(90.0)
    assert row_s00_30["emergency_lane_flow_vph"] == pytest.approx(240.0)

    row_s01_30 = df[(df["station_id"] == "S01") & (df["timestamp"] == 30)].iloc[0]
    assert row_s01_30["position_m"] == STATION_POSITIONS_M["S01"]
    assert row_s01_30["flow_vph"] == pytest.approx(1800.0)
    assert row_s01_30["occupancy_pct"] == pytest.approx(9.0)
    assert row_s01_30["speed_kmh"] == pytest.approx(90.0)
    assert row_s01_30["emergency_lane_flow_vph"] == pytest.approx(0.0)


def test_parse_e1_xml_handles_empty_interval_and_zero_end(tmp_path: Path) -> None:
    """Review Focus #1: ignores end='0' warm-up ticks and defaults speed=-1.0 empty intervals to 100.0 km/h."""
    xml_content = """<?xml version="1.0" encoding="UTF-8"?>
<detector>
    <!-- Warm-up zero-end ticks MUST be ignored -->
    <interval begin="0.00" end="0" id="S00_L0" flow="0.00" occupancy="0.00" speed="-1.00"/>
    <interval begin="0.00" end="0.00" id="S00_L1" flow="0.00" occupancy="0.00" speed="-1.00"/>
    <interval begin="0.00" end="0.00" id="S00_L2" flow="0.00" occupancy="0.00" speed="-1.00"/>
    <interval begin="0.00" end="0.00" id="S00_L3" flow="0.00" occupancy="0.00" speed="-1.00"/>
    <!-- Empty main-lane interval at t=30s (all speed=-1.0, flow=0.0) -->
    <interval begin="0.00" end="30.00" id="S00_L0" flow="0.00" occupancy="0.00" speed="-1.00"/>
    <interval begin="0.00" end="30.00" id="S00_L1" flow="0.00" occupancy="0.00" speed="-1.00"/>
    <interval begin="0.00" end="30.00" id="S00_L2" flow="0.00" occupancy="0.00" speed="-1.00"/>
    <interval begin="0.00" end="30.00" id="S00_L3" flow="0.00" occupancy="0.00" speed="-1.00"/>
    <!-- Partially empty interval at t=60s: L1 empty, L2 & L3 active -->
    <interval begin="30.00" end="60.00" id="S00_L1" flow="0.00" occupancy="0.00" speed="-1.00"/>
    <interval begin="30.00" end="60.00" id="S00_L2" flow="1000.00" occupancy="12.00" speed="20.00"/>
    <interval begin="30.00" end="60.00" id="S00_L3" flow="3000.00" occupancy="18.00" speed="28.00"/>
</detector>
"""
    xml_file = tmp_path / "e1_empty.xml"
    xml_file.write_text(xml_content, encoding="utf-8")

    df = parse_e1_xml(xml_file, scenario_id="vn_standard_low_brk1")
    validate_sensor_data(df)

    assert (df["timestamp"] == 0).sum() == 0
    assert list(df["timestamp"]) == [30, 60]

    row_30 = df[df["timestamp"] == 30].iloc[0]
    assert np.isfinite(row_30["speed_kmh"])
    assert row_30["speed_kmh"] == pytest.approx(100.0)
    assert row_30["flow_vph"] == pytest.approx(0.0)
    assert row_30["occupancy_pct"] == pytest.approx(0.0)
    assert row_30["emergency_lane_flow_vph"] == pytest.approx(0.0)

    row_60 = df[df["timestamp"] == 60].iloc[0]
    # Only valid lanes L2 & L3 contribute to flow-weighted speed:
    # (1000*20 + 3000*28) / 4000 = 26.0 m/s -> 93.6 km/h
    assert row_60["speed_kmh"] == pytest.approx(93.6)
    assert row_60["flow_vph"] == pytest.approx(4000.0)
    assert row_60["occupancy_pct"] == pytest.approx(10.0)


def test_parse_e1_xml_ignores_trailing_partial_interval(tmp_path: Path) -> None:
    """Trailing partial SUMO intervals (e.g. end='3601.00') must be skipped cleanly."""
    xml_content = """<?xml version="1.0" encoding="UTF-8"?>
<detector>
    <interval begin="0.00" end="30.00" id="S00_L1" flow="1200.00" occupancy="12.00" speed="25.00"/>
    <interval begin="30.00" end="31.00" id="S00_L1" flow="0.00" occupancy="0.00" speed="-1.00"/>
</detector>
"""
    xml_file = tmp_path / "e1_partial.xml"
    xml_file.write_text(xml_content, encoding="utf-8")

    df = parse_e1_xml(xml_file, scenario_id="vn_standard_low_none")
    validate_sensor_data(df)
    assert list(df["timestamp"]) == [30]


def test_noise_dropout_does_not_bleed_across_stations() -> None:
    """Review Focus #3: per-(scenario_id, station_id) dropout imputation, physical clipping, determinism, level validation."""
    rows: list[dict[str, object]] = []
    # Deliberately interleave scenarios and stations with drastically separated base values
    profiles = {
        ("sc_alpha", "S00"): (400.0, 126.0, 2.0, 0.0),
        ("sc_alpha", "S01"): (5600.0, 14.0, 95.0, 600.0),
        ("sc_beta", "S00"): (3000.0, 72.0, 48.0, 220.0),
        ("sc_beta", "S01"): (120.0, 129.0, 0.5, 0.0),
    }
    for ts in range(30, 30 * 80 + 1, 30):
        for (sc_id, st_id), (flow, speed, occ, emg) in profiles.items():
            rows.append(
                {
                    "scenario_id": sc_id,
                    "timestamp": ts,
                    "station_id": st_id,
                    "position_m": STATION_POSITIONS_M[st_id],
                    "flow_vph": flow,
                    "speed_kmh": speed,
                    "occupancy_pct": occ,
                    "emergency_lane_flow_vph": emg,
                    "is_noisy": 0,
                }
            )
    clean_df = pd.DataFrame(rows)
    validate_sensor_data(clean_df)

    assert {"low", "medium", "high"}.issubset(NOISE_PROFILES.keys())

    noisy_1 = inject_sensor_noise(clean_df, level="high", seed=2026)
    noisy_2 = inject_sensor_noise(clean_df, level="high", seed=2026)
    pd.testing.assert_frame_equal(noisy_1, noisy_2)

    # Original input must not be mutated
    assert (clean_df["is_noisy"] == 0).all()

    validate_sensor_data(noisy_1)
    assert (noisy_1["is_noisy"] == 1).all()
    assert ((noisy_1["speed_kmh"] >= 0.0) & (noisy_1["speed_kmh"] <= 130.0)).all()
    assert ((noisy_1["occupancy_pct"] >= 0.0) & (noisy_1["occupancy_pct"] <= 100.0)).all()
    assert (noisy_1["flow_vph"] >= 0.0).all()
    assert (noisy_1["emergency_lane_flow_vph"] >= 0.0).all()

    # Check strict isolation across (scenario_id, station_id) groups (no bleeding during dropout ffill/bfill)
    a_s00 = noisy_1[(noisy_1["scenario_id"] == "sc_alpha") & (noisy_1["station_id"] == "S00")]
    a_s01 = noisy_1[(noisy_1["scenario_id"] == "sc_alpha") & (noisy_1["station_id"] == "S01")]
    b_s00 = noisy_1[(noisy_1["scenario_id"] == "sc_beta") & (noisy_1["station_id"] == "S00")]
    b_s01 = noisy_1[(noisy_1["scenario_id"] == "sc_beta") & (noisy_1["station_id"] == "S01")]

    assert (a_s00["flow_vph"] < 1200.0).all()
    assert (a_s00["speed_kmh"] > 90.0).all()

    assert (a_s01["flow_vph"] > 3500.0).all()
    assert (a_s01["speed_kmh"] < 45.0).all()

    assert ((b_s00["flow_vph"] > 1500.0) & (b_s00["flow_vph"] < 4500.0)).all()
    assert ((b_s00["speed_kmh"] > 45.0) & (b_s00["speed_kmh"] < 100.0)).all()

    assert (b_s01["flow_vph"] < 500.0).all()
    assert (b_s01["speed_kmh"] > 95.0).all()

    # Also verify single-row-per-group edge case never produces NaN
    single_row_df = clean_df[clean_df["timestamp"] == 30].reset_index(drop=True)
    noisy_single = inject_sensor_noise(single_row_df, level="high", seed=7)
    validate_sensor_data(noisy_single)

    # Low and medium levels work cleanly
    validate_sensor_data(inject_sensor_noise(single_row_df, level="low", seed=1))
    validate_sensor_data(inject_sensor_noise(single_row_df, level="medium", seed=1))

    # Unknown level raises ValueError
    with pytest.raises(ValueError, match="noise level"):
        inject_sensor_noise(clean_df, level="extreme", seed=42)


def test_ground_truth_pair_mapping_and_wave_events() -> None:
    """Verifies locate_pair_for_position boundaries and build_ground_truth incident & compression-wave labels."""
    assert locate_pair_for_position(500.0) == "P00"
    assert locate_pair_for_position(999.9) == "P00"
    assert locate_pair_for_position(1000.0) == "P01"
    assert locate_pair_for_position(5499.9) == "P09"

    with pytest.raises(ValueError):
        locate_pair_for_position(499.9)
    with pytest.raises(ValueError):
        locate_pair_for_position(5500.0)

    sensor_rows: list[dict[str, object]] = []
    for sc_id in ("sc_1", "sc_2"):
        for ts in (30, 60, 90, 120, 150):
            sensor_rows.append(
                {
                    "scenario_id": sc_id,
                    "timestamp": ts,
                    "station_id": "S00",
                    "position_m": STATION_POSITIONS_M["S00"],
                    "flow_vph": 2400.0,
                    "speed_kmh": 95.0,
                    "occupancy_pct": 12.0,
                    "emergency_lane_flow_vph": 0.0,
                    "is_noisy": 0,
                }
            )
    sensor_df = pd.DataFrame(sensor_rows)
    validate_sensor_data(sensor_df)

    incident_events = [
        {
            "scenario_id": "sc_1",
            "incident_id": "INC_001",
            "incident_type": "accident_2lanes",
            "position_m": 2250.0,  # maps to P03 ([2000, 2500))
            "start_t": 60,
            "end_t": 120,
        }
    ]

    # Case 1: wave_events=None -> is_compression_wave defaults to 0 everywhere
    gt_no_wave = build_ground_truth(sensor_df, incident_events, wave_events=None)
    validate_ground_truth(gt_no_wave)
    assert len(gt_no_wave) == 2 * 5 * len(PAIR_IDS)
    assert (gt_no_wave["is_compression_wave"] == 0).all()

    inc_rows = gt_no_wave[gt_no_wave["is_incident"] == 1]
    assert len(inc_rows) == 3
    assert set(inc_rows["scenario_id"]) == {"sc_1"}
    assert set(inc_rows["pair_id"]) == {"P03"}
    assert set(inc_rows["timestamp"]) == {60, 90, 120}
    assert set(inc_rows["incident_id"]) == {"INC_001"}
    assert set(inc_rows["incident_type"]) == {"accident_2lanes"}
    assert set(inc_rows["incident_start_t"]) == {60}
    assert set(inc_rows["incident_end_t"]) == {120}

    non_inc = gt_no_wave[gt_no_wave["is_incident"] == 0]
    assert (non_inc["incident_id"] == "").all()
    assert (non_inc["incident_type"] == "none").all()
    assert (non_inc["incident_start_t"] == -1).all()
    assert (non_inc["incident_end_t"] == -1).all()

    # Case 2: wave_events provided (supporting both pair_id and position_m)
    wave_events = [
        {
            "scenario_id": "sc_1",
            "pair_id": "P07",
            "start_t": 30,
            "end_t": 60,
        },
        {
            "scenario_id": "sc_2",
            "position_m": 1200.0,  # maps to P01
            "start_t": 90,
            "end_t": 120,
        },
    ]
    gt_with_wave = build_ground_truth(sensor_df, incident_events, wave_events=wave_events)
    validate_ground_truth(gt_with_wave)

    wave_rows = gt_with_wave[gt_with_wave["is_compression_wave"] == 1]
    expected_wave_keys = {
        ("sc_1", 30, "P07"),
        ("sc_1", 60, "P07"),
        ("sc_2", 90, "P01"),
        ("sc_2", 120, "P01"),
    }
    actual_wave_keys = set(
        zip(wave_rows["scenario_id"], wave_rows["timestamp"], wave_rows["pair_id"], strict=True)
    )
    assert actual_wave_keys == expected_wave_keys
    # Incident rows unchanged
    assert (gt_with_wave["is_incident"] == gt_no_wave["is_incident"]).all()
