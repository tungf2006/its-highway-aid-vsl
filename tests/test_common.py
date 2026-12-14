"""Strict TDD test suite for Task 1: Core Common (`src/common/`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.common.config import (
    CONFIG_PATH,
    DATA_DIR,
    OUTPUT_DATA_DIR,
    PAIR_IDS,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    STATION_IDS,
    STATION_PAIRS,
    STATION_POSITIONS_M,
    load_config,
)
from src.common.interfaces import BaseIncidentDetector, BaseVSLController
from src.common.mock_data import (
    DEFAULT_MOCK_SCENARIOS,
    MockScenarioSpec,
    generate_mock_datasets,
    save_mock_datasets,
)
from src.common.schemas import (
    GROUND_TRUTH_COLUMNS,
    PREDICTION_COLUMNS,
    SENSOR_COLUMNS,
    VSL_COMPARISON_COLUMNS,
    validate_ground_truth,
    validate_predictions,
    validate_sensor_data,
    validate_vsl_comparison,
)


def _make_valid_sensor_df() -> pd.DataFrame:
    rows = []
    for ts in (30, 60):
        for sid in STATION_IDS:
            rows.append(
                {
                    "scenario_id": "scn_a",
                    "timestamp": ts,
                    "station_id": sid,
                    "position_m": STATION_POSITIONS_M[sid],
                    "flow_vph": 3000.0,
                    "speed_kmh": 92.0,
                    "occupancy_pct": 14.5,
                    "emergency_lane_flow_vph": 0.0,
                    "is_noisy": 0,
                }
            )
    return pd.DataFrame(rows, columns=SENSOR_COLUMNS)


def _make_valid_ground_truth_df() -> pd.DataFrame:
    rows = []
    for ts in (30, 60):
        for pair_id, up_s, down_s in STATION_PAIRS:
            is_inc = 1 if (pair_id == "P04" and ts == 60) else 0
            rows.append(
                {
                    "scenario_id": "scn_a",
                    "timestamp": ts,
                    "pair_id": pair_id,
                    "upstream_station": up_s,
                    "downstream_station": down_s,
                    "is_incident": is_inc,
                    "incident_id": "INC_001" if is_inc else "",
                    "incident_type": "accident_2lanes" if is_inc else "none",
                    "incident_start_t": 60 if is_inc else -1,
                    "incident_end_t": 600 if is_inc else -1,
                    "is_compression_wave": 0,
                }
            )
    return pd.DataFrame(rows, columns=GROUND_TRUTH_COLUMNS)


def _make_valid_predictions_df() -> pd.DataFrame:
    rows = []
    for ts in (30, 60):
        for pair_id in PAIR_IDS:
            alarm_state = 2 if (pair_id == "P04" and ts == 60) else 0
            rows.append(
                {
                    "scenario_id": "scn_a",
                    "timestamp": ts,
                    "pair_id": pair_id,
                    "model_name": "cal_8",
                    "alarm_state": alarm_state,
                    "pred_incident": 1 if alarm_state == 2 else 0,
                    "score": 0.85 if alarm_state == 2 else 0.05,
                }
            )
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def _make_valid_vsl_comparison_df() -> pd.DataFrame:
    rows = []
    for vsl_enabled in (0, 1):
        for ts, cum_delay in ((30, 0.5), (60, 1.2 if vsl_enabled == 0 else 0.9)):
            for sid in STATION_IDS:
                rows.append(
                    {
                        "scenario_id": "scn_a",
                        "vsl_enabled": vsl_enabled,
                        "timestamp": ts,
                        "station_id": sid,
                        "posted_speed_kmh": 100.0 if vsl_enabled == 0 else 80.0,
                        "mean_speed_kmh": 85.0,
                        "queue_length_m": 120.0 if vsl_enabled == 0 else 80.0,
                        "total_delay_veh_hr": cum_delay,
                        "hard_braking_count": 3 if vsl_enabled == 0 else 1,
                    }
                )
    return pd.DataFrame(rows, columns=VSL_COMPARISON_COLUMNS)


def test_config_constants_match_yaml() -> None:
    cfg = load_config()
    assert CONFIG_PATH.is_file()
    assert PROJECT_ROOT.is_dir()
    assert DATA_DIR == PROJECT_ROOT / "data"
    assert RAW_DATA_DIR == DATA_DIR / "raw"
    assert PROCESSED_DATA_DIR == DATA_DIR / "processed"
    assert OUTPUT_DATA_DIR == DATA_DIR / "outputs"

    sensors_cfg = cfg["sensors"]
    assert len(STATION_IDS) == sensors_cfg["num_stations"] == 11
    assert STATION_IDS == [f"S{i:02d}" for i in range(11)]

    expected_positions = {
        f"S{i:02d}": sensors_cfg["start_m"] + i * sensors_cfg["spacing_m"]
        for i in range(11)
    }
    assert STATION_POSITIONS_M == expected_positions
    assert STATION_POSITIONS_M["S00"] == 500
    assert STATION_POSITIONS_M["S10"] == 5500

    assert len(PAIR_IDS) == 10
    assert PAIR_IDS == [f"P{i:02d}" for i in range(10)]
    assert STATION_PAIRS == [
        (f"P{i:02d}", f"S{i:02d}", f"S{i + 1:02d}") for i in range(10)
    ]

    # Explicit path override works and missing path raises FileNotFoundError
    assert load_config(CONFIG_PATH) == cfg
    with pytest.raises(FileNotFoundError):
        load_config(PROJECT_ROOT / "configs" / "does_not_exist.yaml")


def test_schema_validators_reject_contract_violations() -> None:
    sensor_df = _make_valid_sensor_df()
    gt_df = _make_valid_ground_truth_df()
    pred_df = _make_valid_predictions_df()
    vsl_df = _make_valid_vsl_comparison_df()

    # Happy path passes without error
    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)
    validate_predictions(pred_df)
    validate_vsl_comparison(vsl_df)

    # 1. Missing columns across all 4 tables
    with pytest.raises(ValueError, match="missing|columns"):
        validate_sensor_data(sensor_df.drop(columns=["occupancy_pct"]))
    with pytest.raises(ValueError, match="missing|columns"):
        validate_ground_truth(gt_df.drop(columns=["incident_type"]))
    with pytest.raises(ValueError, match="missing|columns"):
        validate_predictions(pred_df.drop(columns=["score"]))
    with pytest.raises(ValueError, match="missing|columns"):
        validate_vsl_comparison(vsl_df.drop(columns=["hard_braking_count"]))

    # 2. Empty DataFrame across all 4 tables
    with pytest.raises(ValueError, match="empty"):
        validate_sensor_data(sensor_df.iloc[0:0])
    with pytest.raises(ValueError, match="empty"):
        validate_ground_truth(gt_df.iloc[0:0])
    with pytest.raises(ValueError, match="empty"):
        validate_predictions(pred_df.iloc[0:0])
    with pytest.raises(ValueError, match="empty"):
        validate_vsl_comparison(vsl_df.iloc[0:0])

    # 3. NaN in required columns across all 4 tables
    bad = sensor_df.copy()
    bad.loc[0, "flow_vph"] = np.nan
    with pytest.raises(ValueError, match="NaN|null"):
        validate_sensor_data(bad)

    bad = gt_df.copy()
    bad.loc[0, "is_incident"] = np.nan
    with pytest.raises(ValueError, match="NaN|null"):
        validate_ground_truth(bad)

    bad = pred_df.copy()
    bad.loc[0, "score"] = np.nan
    with pytest.raises(ValueError, match="NaN|null"):
        validate_predictions(bad)

    bad = vsl_df.copy()
    bad.loc[0, "total_delay_veh_hr"] = np.nan
    with pytest.raises(ValueError, match="NaN|null"):
        validate_vsl_comparison(bad)

    # 4. Duplicate composite primary keys across all 4 tables
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        validate_sensor_data(pd.concat([sensor_df, sensor_df.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        validate_ground_truth(pd.concat([gt_df, gt_df.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        validate_predictions(pd.concat([pred_df, pred_df.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        validate_vsl_comparison(pd.concat([vsl_df, vsl_df.iloc[[0]]], ignore_index=True))

    # 5. Sensor range & domain violations
    bad = sensor_df.copy()
    bad.loc[0, "speed_kmh"] = 130.1
    with pytest.raises(ValueError, match="speed_kmh"):
        validate_sensor_data(bad)

    bad = sensor_df.copy()
    bad.loc[0, "speed_kmh"] = -0.1
    with pytest.raises(ValueError, match="speed_kmh"):
        validate_sensor_data(bad)

    bad = sensor_df.copy()
    bad.loc[0, "occupancy_pct"] = 100.5
    with pytest.raises(ValueError, match="occupancy_pct"):
        validate_sensor_data(bad)

    bad = sensor_df.copy()
    bad.loc[0, "occupancy_pct"] = -1.0
    with pytest.raises(ValueError, match="occupancy_pct"):
        validate_sensor_data(bad)

    bad = sensor_df.copy()
    bad.loc[0, "flow_vph"] = -10.0
    with pytest.raises(ValueError, match="flow_vph"):
        validate_sensor_data(bad)

    bad = sensor_df.copy()
    bad.loc[0, "emergency_lane_flow_vph"] = -5.0
    with pytest.raises(ValueError, match="emergency_lane_flow_vph"):
        validate_sensor_data(bad)

    bad = sensor_df.copy()
    bad.loc[0, "station_id"] = "S99"
    with pytest.raises(ValueError, match="station_id"):
        validate_sensor_data(bad)

    # 6. Non-positive or non-30s timestamp
    for invalid_ts in (0, -30, 45):
        bad = sensor_df.copy()
        bad.loc[0, "timestamp"] = invalid_ts
        with pytest.raises(ValueError, match="timestamp"):
            validate_sensor_data(bad)

    bad = pred_df.copy()
    bad.loc[0, "timestamp"] = 15
    with pytest.raises(ValueError, match="timestamp"):
        validate_predictions(bad)

    # 7. Ground truth invalid incident_type and pair_id
    bad = gt_df.copy()
    bad.loc[0, "incident_type"] = "pileup_3lanes"
    with pytest.raises(ValueError, match="incident_type"):
        validate_ground_truth(bad)

    bad = gt_df.copy()
    bad.loc[0, "pair_id"] = "P99"
    with pytest.raises(ValueError, match="pair_id"):
        validate_ground_truth(bad)

    # 8. Prediction cross-column invariant & bounds
    bad = pred_df.copy()
    bad.loc[0, "alarm_state"] = 2
    bad.loc[0, "pred_incident"] = 0
    with pytest.raises(ValueError, match="alarm_state|pred_incident"):
        validate_predictions(bad)

    bad = pred_df.copy()
    bad.loc[0, "alarm_state"] = 1
    bad.loc[0, "pred_incident"] = 1
    with pytest.raises(ValueError, match="alarm_state|pred_incident"):
        validate_predictions(bad)

    bad = pred_df.copy()
    bad.loc[0, "alarm_state"] = 3
    with pytest.raises(ValueError, match="alarm_state"):
        validate_predictions(bad)

    bad = pred_df.copy()
    bad.loc[0, "score"] = 1.05
    with pytest.raises(ValueError, match="score"):
        validate_predictions(bad)

    # 9. VSL negative queue / delay / hard_braking
    for col in ("queue_length_m", "total_delay_veh_hr", "hard_braking_count"):
        bad = vsl_df.copy()
        bad.loc[0, col] = -1
        with pytest.raises(ValueError, match=col):
            validate_vsl_comparison(bad)


def test_base_detector_batch_resets_per_scenario_and_clamps_scores() -> None:
    class DummyDetector(BaseIncidentDetector):
        name = "dummy_aid"

        def __init__(self) -> None:
            self.reset_count = 0
            self.seen_timestamps: list[list[int]] = []

        def reset(self) -> None:
            self.reset_count += 1
            self.seen_timestamps.append([])

        def detect_step(
            self,
            timestamp: int,
            station_snapshot: dict[str, dict[str, float]],
        ) -> list[dict[str, Any]]:
            self.seen_timestamps[-1].append(timestamp)
            results: list[dict[str, Any]] = []
            for idx, (pair_id, up_s, _down_s) in enumerate(STATION_PAIRS):
                # Deliberately emit out-of-range scores to verify clamping
                raw_score = 1.45 if (idx == 0 and timestamp == 60) else -0.25
                alarm_state = 2 if (idx == 0 and timestamp == 60) else 0
                assert up_s in station_snapshot
                results.append(
                    {
                        "pair_id": pair_id,
                        "alarm_state": alarm_state,
                        "pred_incident": 1 if alarm_state == 2 else 0,
                        "score": raw_score,
                    }
                )
            return results

    scn1 = _make_valid_sensor_df()
    scn2 = _make_valid_sensor_df()
    scn2["scenario_id"] = "scn_b"
    combined = pd.concat([scn1, scn2], ignore_index=True)
    # Shuffle rows so timestamps & scenarios are out of order
    shuffled = combined.sample(frac=1.0, random_state=7).reset_index(drop=True)

    detector = DummyDetector()
    preds = detector.detect_batch(shuffled)

    validate_predictions(preds)
    assert detector.reset_count == 2
    assert detector.seen_timestamps == [[30, 60], [30, 60]]
    assert preds["score"].min() == pytest.approx(0.0)
    assert preds["score"].max() == pytest.approx(1.0)
    assert set(preds["model_name"].unique()) == {"dummy_aid"}
    assert len(preds) == 2 * 2 * len(PAIR_IDS)

    # Invalid sensor input must be rejected before running
    with pytest.raises(ValueError):
        detector.detect_batch(shuffled.drop(columns=["speed_kmh"]))

    # BaseVSLController cannot be instantiated directly
    with pytest.raises(TypeError):
        BaseVSLController()  # type: ignore[abstract]


def test_mock_data_deterministic_and_schema_valid() -> None:
    assert len(DEFAULT_MOCK_SCENARIOS) == 3
    assert all(isinstance(s, MockScenarioSpec) for s in DEFAULT_MOCK_SCENARIOS)

    s1, g1, v1 = generate_mock_datasets(duration_s=3600, interval_s=30, seed=42)
    s2, g2, v2 = generate_mock_datasets(duration_s=3600, interval_s=30, seed=42)

    pd.testing.assert_frame_equal(s1, s2)
    pd.testing.assert_frame_equal(g1, g2)
    pd.testing.assert_frame_equal(v1, v2)

    validate_sensor_data(s1)
    validate_ground_truth(g1)
    validate_vsl_comparison(v1)

    expected_scenarios = {
        "vn_standard_medium_acc2",
        "vn_bad_high_acc2",
        "vn_bad_low_brk1",
    }
    assert set(s1["scenario_id"].unique()) == expected_scenarios
    assert set(g1["scenario_id"].unique()) == expected_scenarios

    # Compression wave present on vn_bad_high_acc2
    gt_bad_high = g1[g1["scenario_id"] == "vn_bad_high_acc2"]
    assert (gt_bad_high["is_compression_wave"] == 1).any()
    assert (gt_bad_high["is_incident"] == 1).any()

    # Emergency lane violators present on vn_bad_high_acc2 and absent on vn_standard
    sens_bad_high = s1[s1["scenario_id"] == "vn_bad_high_acc2"]
    sens_std = s1[s1["scenario_id"] == "vn_standard_medium_acc2"]
    assert (sens_bad_high["emergency_lane_flow_vph"] > 0.0).any()
    assert (sens_std["emergency_lane_flow_vph"] == 0.0).all()

    # VSL comparison semantics (Spec §5.6.1):
    # total_delay_veh_hr is corridor-wide cumulative per scenario at timestamp t
    for (scn_id, vsl_flag), grp in v1.groupby(["scenario_id", "vsl_enabled"]):
        per_ts_nunique = grp.groupby("timestamp")["total_delay_veh_hr"].nunique()
        assert (per_ts_nunique == 1).all(), (
            f"total_delay_veh_hr must match across all 11 stations at each timestamp ({scn_id}, vsl={vsl_flag})"
        )
        corridor_delay = grp.groupby("timestamp")["total_delay_veh_hr"].first().sort_index()
        assert corridor_delay.is_monotonic_increasing

    # VSL enabled == 1 reduces final cumulative delay, total hard braking, and max queue
    v0 = v1[v1["vsl_enabled"] == 0]
    v_on = v1[v1["vsl_enabled"] == 1]

    final_delay_off = v0.groupby("scenario_id")["total_delay_veh_hr"].max().sum()
    final_delay_on = v_on.groupby("scenario_id")["total_delay_veh_hr"].max().sum()
    assert final_delay_on < final_delay_off

    assert v_on["hard_braking_count"].sum() < v0["hard_braking_count"].sum()
    assert v_on["queue_length_m"].max() < v0["queue_length_m"].max()


def test_save_mock_datasets_writes_files(tmp_path: Path) -> None:
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"

    sensor_path, gt_path, vsl_path = save_mock_datasets(
        processed_dir=proc_dir,
        output_dir=out_dir,
        duration_s=3600,
        interval_s=30,
        seed=42,
    )

    assert sensor_path == proc_dir / "sensor_data.csv"
    assert gt_path == proc_dir / "ground_truth.csv"
    assert vsl_path == out_dir / "vsl_comparison.csv"

    for p in (sensor_path, gt_path, vsl_path):
        assert p.is_file()
        assert p.stat().st_size > 0

    # Round-trip CSV reads must still satisfy strict Data Contract validators
    validate_sensor_data(pd.read_csv(sensor_path))
    validate_ground_truth(pd.read_csv(gt_path))
    validate_vsl_comparison(pd.read_csv(vsl_path))


def test_base_detector_batch_rejects_non_finite_scores() -> None:
    """detect_batch must reject NaN/inf detector scores rather than silently clamping to 0.0."""

    class _NaNScoreDetector(BaseIncidentDetector):
        name = "cal_8"

        def reset(self) -> None:
            pass

        def detect_step(
            self, timestamp: int, station_snapshot: dict[str, dict[str, float]]
        ) -> list[dict[str, float | int | str]]:
            return [
                {
                    "pair_id": pair_id,
                    "alarm_state": 0,
                    "pred_incident": 0,
                    "score": float("nan") if pair_id == "P00" else 0.1,
                }
                for pair_id in PAIR_IDS
            ]

    sensor_df, _, _ = generate_mock_datasets(duration_s=60, interval_s=30, seed=42)
    with pytest.raises(ValueError, match="finite|NaN"):
        _NaNScoreDetector().detect_batch(sensor_df)
