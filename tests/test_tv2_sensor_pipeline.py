"""Strict TDD unit tests for TV 2 Sensor Pipeline (parser, noise_injector, ground_truth)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.config import PAIR_IDS, STATION_POSITIONS_M
from src.common.schemas import validate_ground_truth, validate_sensor_data
from src.tv2_sensor_pipeline.batch_processor import (
    detect_compression_wave_events,
    discover_sumo_handoff_pairs,
    main as batch_processor_main,
    process_sumo_batch,
)
from src.tv2_sensor_pipeline.ground_truth import build_ground_truth, locate_pair_for_position
from src.tv2_sensor_pipeline.noise_injector import (
    NOISE_PROFILES,
    SMOOTH_METHODS,
    inject_sensor_noise,
    smooth_sensor_data,
)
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


def test_smooth_sensor_data_reduces_high_level_spike_noise() -> None:
    """Proves Median, EMA, and Median+EMA filters suppress high-level spikes and jitter."""
    rows: list[dict[str, object]] = []
    for ts in range(30, 30 * 120 + 1, 30):
        for st_id, base_flow, base_speed, base_occ in (
            ("S00", 3200.0, 88.0, 18.0),
            ("S01", 3100.0, 92.0, 16.0),
            ("S02", 3300.0, 85.0, 20.0),
            ("S03", 3000.0, 90.0, 17.0),
            ("S04", 3150.0, 89.0, 19.0),
        ):
            rows.append(
                {
                    "scenario_id": "vn_bad_high_none",
                    "timestamp": ts,
                    "station_id": st_id,
                    "position_m": STATION_POSITIONS_M[st_id],
                    "flow_vph": base_flow,
                    "speed_kmh": base_speed,
                    "occupancy_pct": base_occ,
                    "emergency_lane_flow_vph": 40.0,
                    "is_noisy": 0,
                }
            )
    clean_df = pd.DataFrame(rows)
    noisy_high = inject_sensor_noise(clean_df, level="high", seed=42)

    raw_occ_err = (noisy_high["occupancy_pct"] - clean_df["occupancy_pct"]).abs()
    raw_speed_err = (noisy_high["speed_kmh"] - clean_df["speed_kmh"]).abs()
    raw_occ_mae = float(raw_occ_err.mean())
    raw_occ_p99 = float(raw_occ_err.quantile(0.99))
    raw_occ_max = float(raw_occ_err.max())
    raw_speed_mae = float(raw_speed_err.mean())

    # Sanity check: high noise actually injected significant spikes (> 18% occ error)
    assert raw_occ_p99 > 18.0
    assert raw_occ_max > 20.0

    assert set(SMOOTH_METHODS) == {"median", "ema", "median_ema"}
    for method in SMOOTH_METHODS:
        filtered = smooth_sensor_data(noisy_high, method=method, window=5, alpha=0.35)
        validate_sensor_data(filtered)
        assert list(filtered["timestamp"]) == list(noisy_high["timestamp"])
        assert list(filtered["station_id"]) == list(noisy_high["station_id"])
        assert (filtered["is_noisy"] == 1).all()

        filt_occ_err = (filtered["occupancy_pct"] - clean_df["occupancy_pct"]).abs()
        filt_speed_err = (filtered["speed_kmh"] - clean_df["speed_kmh"]).abs()
        assert float(filt_occ_err.mean()) < raw_occ_mae * 0.65
        assert float(filt_occ_err.quantile(0.99)) < raw_occ_p99 * 0.50
        assert float(filt_occ_err.max()) < raw_occ_max * 0.80
        assert float(filt_speed_err.mean()) < raw_speed_mae * 0.65

    # Isolated +25% spike must be eliminated completely by causal median(window=3)
    spike_df = clean_df[clean_df["station_id"] == "S00"].head(10).copy().reset_index(drop=True)
    spike_df["is_noisy"] = 1
    spike_df.loc[5, "occupancy_pct"] = 43.0  # +25% isolated spike over 18.0% baseline
    med_df = smooth_sensor_data(spike_df, method="median", window=3)
    assert med_df.loc[5, "occupancy_pct"] == pytest.approx(18.0)


def test_smooth_sensor_data_isolation_causality_and_validation() -> None:
    """Verifies per-station isolation, strict causality, immutability, and parameter validation."""
    rows: list[dict[str, object]] = []
    for ts in (30, 60, 90, 120, 150, 180):
        rows.append(
            {
                "scenario_id": "sc_a",
                "timestamp": ts,
                "station_id": "S00",
                "position_m": STATION_POSITIONS_M["S00"],
                "flow_vph": 1000.0,
                "speed_kmh": 95.0,
                "occupancy_pct": 10.0,
                "emergency_lane_flow_vph": 0.0,
                "is_noisy": 1,
            }
        )
        rows.append(
            {
                "scenario_id": "sc_a",
                "timestamp": ts,
                "station_id": "S01",
                "position_m": STATION_POSITIONS_M["S01"],
                "flow_vph": 5000.0,
                "speed_kmh": 20.0,
                "occupancy_pct": 85.0,
                "emergency_lane_flow_vph": 300.0,
                "is_noisy": 1,
            }
        )
    df = pd.DataFrame(rows)
    df_copy = df.copy()

    smoothed = smooth_sensor_data(df, method="median_ema", window=3, alpha=0.4)
    pd.testing.assert_frame_equal(df, df_copy)  # input not mutated

    # Strict station isolation: constant series per station remain exact constants
    s00 = smoothed[smoothed["station_id"] == "S00"]
    s01 = smoothed[smoothed["station_id"] == "S01"]
    assert np.allclose(s00["occupancy_pct"], 10.0)
    assert np.allclose(s01["occupancy_pct"], 85.0)

    # Strict causality: perturbing future tick t=180 cannot alter t <= 150
    df_future = df.copy()
    future_mask = (df_future["station_id"] == "S00") & (df_future["timestamp"] == 180)
    df_future.loc[future_mask, "occupancy_pct"] = 99.0
    smoothed_future = smooth_sensor_data(df_future, method="median_ema", window=3, alpha=0.4)
    past_mask = smoothed["timestamp"] <= 150
    pd.testing.assert_frame_equal(
        smoothed.loc[past_mask].reset_index(drop=True),
        smoothed_future.loc[past_mask].reset_index(drop=True),
    )

    with pytest.raises(ValueError, match="smooth method"):
        smooth_sensor_data(df, method="kalman")
    with pytest.raises(ValueError, match="window"):
        smooth_sensor_data(df, method="median", window=0)
    with pytest.raises(ValueError, match="alpha"):
        smooth_sensor_data(df, method="ema", alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        smooth_sensor_data(df, method="ema", alpha=1.5)


def test_parser_and_ground_truth_edge_cases(tmp_path: Path) -> None:
    """Covers parser input/clipping guards and ground-truth invalid event validation."""
    with pytest.raises(FileNotFoundError):
        parse_e1_xml(tmp_path / "missing.xml", scenario_id="sc_missing")

    xml_file = tmp_path / "edge.xml"
    xml_file.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<detector>
    <interval begin="0.00" end="30.00" id="UNKNOWN_L1" flow="500.0" occupancy="5.0" speed="20.0"/>
    <interval begin="0.00" end="30.00" id="S99_L1" flow="500.0" occupancy="5.0" speed="20.0"/>
    <interval begin="0.00" end="30.00" id="S00_bad" flow="500.0" occupancy="5.0" speed="20.0"/>
    <interval begin="0.00" end="30.00" id="S00_L1" flow="1200.0" occupancy="10.0" speed="45.0"/>
</detector>
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="scenario_id"):
        parse_e1_xml(xml_file, scenario_id="   ")

    df = parse_e1_xml(xml_file, scenario_id="sc_edge")
    assert len(df) == 1
    assert df.loc[0, "speed_kmh"] == pytest.approx(130.0)  # 45 m/s = 162 km/h clipped to MAX_SPEED_KMH

    with pytest.raises(ValueError):
        locate_pair_for_position(float("nan"))
    with pytest.raises(ValueError):
        locate_pair_for_position(float("inf"))

    with pytest.raises(ValueError, match="start_t"):
        build_ground_truth(
            df,
            incident_events=[
                {
                    "scenario_id": "sc_edge",
                    "incident_id": "INC_BAD",
                    "incident_type": "breakdown_1lane",
                    "pair_id": "P00",
                    "start_t": 90,
                    "end_t": 30,
                }
            ],
        )
    with pytest.raises(ValueError, match="Invalid pair_id"):
        build_ground_truth(
            df,
            incident_events=[],
            wave_events=[{"scenario_id": "sc_edge", "pair_id": "P99", "start_t": 30, "end_t": 30}],
        )
    with pytest.raises(ValueError, match="pair_id"):
        build_ground_truth(
            df,
            incident_events=[],
            wave_events=[{"scenario_id": "sc_edge", "start_t": 30, "end_t": 30}],
        )


def test_process_sumo_batch_handles_incident_and_compression_wave_baseline(tmp_path: Path) -> None:
    """Verifies end-to-end TV 1 handoff XML+JSON -> validated sensor_data, 3 noise levels & ground_truth."""
    raw_dir = tmp_path / "handoff"
    out_dir = tmp_path / "processed"
    raw_dir.mkdir()

    # Scenario 1: incident at position 2250m (P03) during [60, 90]
    inc_xml = """<?xml version="1.0" encoding="UTF-8"?>
<detector>
    <interval begin="0.00" end="30.00" id="S03_L1" flow="1200.0" occupancy="10.0" speed="25.0"/>
    <interval begin="0.00" end="30.00" id="S04_L1" flow="1200.0" occupancy="10.0" speed="25.0"/>
    <interval begin="30.00" end="60.00" id="S03_L1" flow="900.0" occupancy="40.0" speed="12.0"/>
    <interval begin="30.00" end="60.00" id="S04_L1" flow="300.0" occupancy="4.0" speed="28.0"/>
    <interval begin="60.00" end="90.00" id="S03_L1" flow="800.0" occupancy="45.0" speed="10.0"/>
    <interval begin="60.00" end="90.00" id="S04_L1" flow="250.0" occupancy="3.0" speed="28.0"/>
</detector>
"""
    (raw_dir / "vn_bad_high_acc2_e1_output.xml").write_text(inc_xml, encoding="utf-8")
    (raw_dir / "vn_bad_high_acc2_incident_metadata.json").write_text(
        json.dumps(
            {
                "scenario_id": "vn_bad_high_acc2",
                "incident_id": "INC_001",
                "incident_type": "accident_2lanes",
                "position_m": 2250.0,
                "start_t": 60,
                "end_t": 90,
            }
        ),
        encoding="utf-8",
    )

    # Scenario 2: baseline no-incident with a 2-tick compression wave on P00 (S00 & S01 both spike >= 18%)
    wave_xml = """<?xml version="1.0" encoding="UTF-8"?>
<detector>
    <interval begin="0.00" end="30.00" id="S00_L1" flow="1200.0" occupancy="10.0" speed="25.0"/>
    <interval begin="0.00" end="30.00" id="S01_L1" flow="1200.0" occupancy="10.0" speed="25.0"/>
    <interval begin="30.00" end="60.00" id="S00_L1" flow="1100.0" occupancy="24.0" speed="18.0"/>
    <interval begin="30.00" end="60.00" id="S01_L1" flow="1100.0" occupancy="22.0" speed="19.0"/>
    <interval begin="60.00" end="90.00" id="S00_L1" flow="1100.0" occupancy="26.0" speed="17.0"/>
    <interval begin="60.00" end="90.00" id="S01_L1" flow="1100.0" occupancy="25.0" speed="18.0"/>
</detector>
"""
    (raw_dir / "vn_bad_high_none_e1_output.xml").write_text(wave_xml, encoding="utf-8")
    (raw_dir / "vn_bad_high_none_incident_metadata.json").write_text(
        json.dumps(
            {
                "scenario_id": "vn_bad_high_none",
                "incident_id": "",
                "incident_type": "none",
                "position_m": None,
                "start_t": -1,
                "end_t": -1,
            }
        ),
        encoding="utf-8",
    )

    pairs = discover_sumo_handoff_pairs(raw_dir)
    assert [sc for sc, _, _ in pairs] == ["vn_bad_high_acc2", "vn_bad_high_none"]

    outputs = process_sumo_batch(
        raw_dir=raw_dir,
        output_dir=out_dir,
        noise_levels=("low", "medium", "high"),
        smooth_method="median_ema",
        seed=42,
    )
    assert set(outputs.keys()) == {
        "sensor_data",
        "ground_truth",
        "sensor_data_noisy_low",
        "sensor_data_noisy_medium",
        "sensor_data_noisy_high",
        "sensor_data_smoothed_low",
        "sensor_data_smoothed_medium",
        "sensor_data_smoothed_high",
    }

    clean_df = pd.read_csv(outputs["sensor_data"])
    gt_df = pd.read_csv(outputs["ground_truth"], keep_default_na=False)
    validate_sensor_data(clean_df)
    validate_ground_truth(gt_df)

    # Verify incident rows
    inc_rows = gt_df[gt_df["is_incident"] == 1]
    assert set(inc_rows["scenario_id"]) == {"vn_bad_high_acc2"}
    assert set(inc_rows["pair_id"]) == {"P03"}
    assert set(inc_rows["timestamp"]) == {60, 90}

    # Verify compression wave was automatically flagged on baseline P00 during [60, 90]
    wave_rows = gt_df[gt_df["is_compression_wave"] == 1]
    assert set(wave_rows["scenario_id"]) == {"vn_bad_high_none"}
    assert set(wave_rows["pair_id"]) == {"P00"}
    assert set(wave_rows["timestamp"]) == {60, 90}

    # Verify CLI entrypoint runs cleanly
    cli_out = tmp_path / "cli_out"
    exit_code = batch_processor_main(
        ["--raw-dir", str(raw_dir), "--out-dir", str(cli_out), "--noise-levels", "high"]
    )
    assert exit_code == 0
    assert (cli_out / "sensor_data.csv").is_file()
    assert (cli_out / "ground_truth.csv").is_file()
    assert (cli_out / "sensor_data_noisy_high.csv").is_file()

    # Verify missing metadata raises FileNotFoundError
    orphan_dir = tmp_path / "orphan"
    orphan_dir.mkdir()
    (orphan_dir / "sc_only_e1_output.xml").write_text(inc_xml, encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="metadata"):
        discover_sumo_handoff_pairs(orphan_dir)

    # Verify wave detection ignores active incident windows
    waves_direct = detect_compression_wave_events(clean_df, incident_events=[])
    assert len(waves_direct) == 1
    assert waves_direct[0]["pair_id"] == "P00"


def test_detect_compression_wave_handles_unaligned_incident_and_missing_station() -> None:
    """Verifies start_t <= ts <= end_t range check and pd.isna guard for missing station ticks."""
    rows: list[dict[str, object]] = []
    # High occupancy on both S00 and S01 for ts in {30, 60, 90, 120, 150}, except S01 missing at ts=120
    for ts in (30, 60, 90, 120, 150):
        rows.append(
            {
                "scenario_id": "sc_edge_wave",
                "timestamp": ts,
                "station_id": "S00",
                "position_m": STATION_POSITIONS_M["S00"],
                "flow_vph": 2000.0,
                "speed_kmh": 40.0,
                "occupancy_pct": 25.0,
                "emergency_lane_flow_vph": 0.0,
                "is_noisy": 0,
            }
        )
        if ts != 120:
            rows.append(
                {
                    "scenario_id": "sc_edge_wave",
                    "timestamp": ts,
                    "station_id": "S01",
                    "position_m": STATION_POSITIONS_M["S01"],
                    "flow_vph": 2000.0,
                    "speed_kmh": 40.0,
                    "occupancy_pct": 24.0,
                    "emergency_lane_flow_vph": 0.0,
                    "is_noisy": 0,
                }
            )
    sensor_df = pd.DataFrame(rows)

    # Non-30s-aligned incident [45, 105] covers ts=60 and ts=90; ts=120 has NaN at S01 -> no >=2-step wave
    unaligned_inc = [{"scenario_id": "sc_edge_wave", "pair_id": "P00", "start_t": 45, "end_t": 105}]
    assert detect_compression_wave_events(sensor_df, incident_events=unaligned_inc) == []

    # Without the incident, [30, 60, 90] forms one wave run broken cleanly at ts=120 (NaN)
    waves = detect_compression_wave_events(sensor_df, incident_events=[])
    assert waves == [{"scenario_id": "sc_edge_wave", "pair_id": "P00", "start_t": 30, "end_t": 90}]
