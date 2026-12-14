"""Unit tests for TV 4: Causal ML Benchmark & Safety-Limited VSL Controller."""

from __future__ import annotations

import pandas as pd
import pytest

from src.common.config import STATION_IDS, STATION_POSITIONS_M
from src.common.mock_data import generate_mock_datasets
from src.common.schemas import validate_predictions
from src.tv4_ml_vsl.features import (
    FEATURE_COLUMNS,
    build_pair_feature_dict,
    extract_pair_features,
)
from src.tv4_ml_vsl.ml_models import (
    MLIncidentDetector,
    evaluate_leave_one_scenario_out,
)
from src.tv4_ml_vsl.vsl_controller import RuleBasedVSLController


def _make_two_scenario_bleed_df() -> pd.DataFrame:
    """Build 2 scenarios where sc_1 ends at occ=85.0 and sc_2 starts at occ=10.0."""
    rows: list[dict[str, object]] = []
    # Scenario 1: timestamps 30, 60 (ends with occupancy_pct = 85.0 across all stations)
    for ts, occ in [(30, 20.0), (60, 85.0)]:
        for sid in STATION_IDS:
            rows.append(
                {
                    "scenario_id": "sc_1",
                    "timestamp": ts,
                    "station_id": sid,
                    "position_m": STATION_POSITIONS_M[sid],
                    "flow_vph": 3000.0,
                    "speed_kmh": 70.0,
                    "occupancy_pct": occ,
                    "emergency_lane_flow_vph": 0.0,
                    "is_noisy": 0,
                }
            )
    # Scenario 2: timestamps 30, 60, 90 (starts at occupancy_pct = 10.0)
    for ts, occ in [(30, 10.0), (60, 14.0), (90, 18.0)]:
        for sid in STATION_IDS:
            rows.append(
                {
                    "scenario_id": "sc_2",
                    "timestamp": ts,
                    "station_id": sid,
                    "position_m": STATION_POSITIONS_M[sid],
                    "flow_vph": 2500.0,
                    "speed_kmh": 95.0,
                    "occupancy_pct": occ,
                    "emergency_lane_flow_vph": 0.0,
                    "is_noisy": 0,
                }
            )
    return pd.DataFrame(rows)


def test_features_no_cross_scenario_bleed_and_loso_guard() -> None:
    """Review Focus #3: zero cross-scenario lag bleeding, 15 causal features, ML/LOSO guards."""
    expected_features = [
        "occ_up",
        "occ_down",
        "occ_diff",
        "occ_rel_diff",
        "speed_up",
        "speed_down",
        "speed_diff",
        "flow_up",
        "flow_down",
        "emg_flow_up",
        "occ_up_lag1",
        "occ_up_lag2",
        "occ_down_lag1",
        "occ_down_lag2",
        "occ_diff_delta",
    ]
    assert FEATURE_COLUMNS == expected_features
    assert len(FEATURE_COLUMNS) == 15

    # Verify single-pair causal feature helper handles zero upstream occupancy safely
    zero_feat = build_pair_feature_dict(
        up_now={"occupancy_pct": 0.0, "speed_kmh": 100.0, "flow_vph": 0.0, "emergency_lane_flow_vph": 0.0},
        down_now={"occupancy_pct": 5.0, "speed_kmh": 95.0, "flow_vph": 500.0, "emergency_lane_flow_vph": 0.0},
    )
    assert set(zero_feat.keys()) == set(FEATURE_COLUMNS)
    assert zero_feat["occ_rel_diff"] == 0.0
    assert zero_feat["occ_up_lag1"] == 0.0
    assert zero_feat["occ_up_lag2"] == 0.0

    # Verify zero cross-scenario lag bleeding in extract_pair_features()
    bleed_df = _make_two_scenario_bleed_df()
    feat_df = extract_pair_features(bleed_df)
    for col in FEATURE_COLUMNS:
        assert col in feat_df.columns

    sc2_first = feat_df[(feat_df["scenario_id"] == "sc_2") & (feat_df["timestamp"] == 30)]
    assert not sc2_first.empty
    assert (sc2_first["occ_up"] == 10.0).all()
    assert (sc2_first["occ_up_lag1"] == 10.0).all()
    assert (sc2_first["occ_up_lag2"] == 10.0).all()
    assert (sc2_first["occ_down_lag1"] == 10.0).all()
    assert (sc2_first["occ_down_lag2"] == 10.0).all()

    # Check causal lag progression within scenario 2 (t=60 uses t=30; t=90 uses t=60 and t=30)
    sc2_t60 = feat_df[(feat_df["scenario_id"] == "sc_2") & (feat_df["timestamp"] == 60)]
    assert (sc2_t60["occ_up_lag1"] == 10.0).all()
    assert (sc2_t60["occ_up_lag2"] == 10.0).all()
    sc2_t90 = feat_df[(feat_df["scenario_id"] == "sc_2") & (feat_df["timestamp"] == 90)]
    assert (sc2_t90["occ_up_lag1"] == 14.0).all()
    assert (sc2_t90["occ_up_lag2"] == 10.0).all()

    # Guard 1: invalid model_type raises ValueError
    with pytest.raises(ValueError, match="model_type"):
        MLIncidentDetector(model_type="xgboost")

    # Guard 2: calling detect_step() before fit() raises RuntimeError
    unfitted = MLIncidentDetector(model_type="rf")
    dummy_snapshot = {
        sid: {
            "position_m": float(STATION_POSITIONS_M[sid]),
            "flow_vph": 3000.0,
            "speed_kmh": 90.0,
            "occupancy_pct": 12.0,
            "emergency_lane_flow_vph": 0.0,
            "is_noisy": 0.0,
        }
        for sid in STATION_IDS
    }
    with pytest.raises(RuntimeError, match="fit"):
        unfitted.detect_step(30, dummy_snapshot)

    # Generate mock datasets for LOSO guard & full RF/MLP benchmark verification
    sensor_df, gt_df, _vsl_df = generate_mock_datasets(duration_s=2400, seed=42)

    # Guard 3: LOSO with < 2 scenarios raises ValueError
    first_sc = str(sensor_df["scenario_id"].iloc[0])
    single_sc_sensor = sensor_df[sensor_df["scenario_id"] == first_sc].copy()
    single_sc_gt = gt_df[gt_df["scenario_id"] == first_sc].copy()
    with pytest.raises(ValueError, match="2"):
        evaluate_leave_one_scenario_out("rf", single_sc_sensor, single_sc_gt)

    # Full LOSO evaluation on 3 mock scenarios for both RF and MLP
    for model_type in ("rf", "mlp"):
        pred_df = evaluate_leave_one_scenario_out(
            model_type=model_type,
            sensor_df=sensor_df,
            gt_df=gt_df,
            threshold=0.5,
            persistence_steps=2,
            random_state=42,
        )
        validate_predictions(pred_df)
        assert set(pred_df["model_name"].unique()) == {model_type}
        assert len(pred_df) == len(gt_df)
        assert ((pred_df["alarm_state"] == 2) == (pred_df["pred_incident"] == 1)).all()


def test_vsl_boundary_overlap_rate_limit_and_hysteresis() -> None:
    """Review Focus #4: P00 boundary, P04 cascade & step limit, P03+P04 overlap, hysteresis & reset."""
    vsl = RuleBasedVSLController()
    empty_snapshot: dict[str, dict[str, float]] = {}

    # 1. Boundary incident at P00: steps S00 100 -> 80 -> 60 and NEVER wraps negative indices
    p00_alarm = [{"pair_id": "P00", "alarm_state": 2, "pred_incident": 1, "score": 0.95}]
    step1 = vsl.compute_speed_limits(30, p00_alarm, empty_snapshot)
    assert step1["S00"] == 80.0
    assert step1["S10"] == 100.0
    assert step1["S09"] == 100.0
    assert step1["S01"] == 100.0

    step2 = vsl.compute_speed_limits(60, p00_alarm, empty_snapshot)
    assert step2["S00"] == 60.0
    assert step2["S10"] == 100.0
    assert step2["S09"] == 100.0

    # Reset restores all stations to 100.0 and zeroes hold counters
    vsl.reset()
    after_reset = vsl.compute_speed_limits(90, [], empty_snapshot)
    assert all(after_reset[sid] == 100.0 for sid in STATION_IDS)

    # 2. Incident at P04: S04 100 -> 80 (step 1, never jumps 40) -> 60 (step 2); S03=80, S02=80, S01=100, S05=100
    p04_alarm = [{"pair_id": "P04", "alarm_state": 2, "pred_incident": 1, "score": 0.92}]
    p04_s1 = vsl.compute_speed_limits(120, p04_alarm, empty_snapshot)
    assert p04_s1["S04"] == 80.0
    assert p04_s1["S03"] == 80.0
    assert p04_s1["S02"] == 80.0
    assert p04_s1["S01"] == 100.0
    assert p04_s1["S05"] == 100.0

    p04_s2 = vsl.compute_speed_limits(150, p04_alarm, empty_snapshot)
    assert p04_s2["S04"] == 60.0
    assert p04_s2["S03"] == 80.0
    assert p04_s2["S02"] == 80.0
    assert p04_s2["S01"] == 100.0
    assert p04_s2["S05"] == 100.0

    # 3. Hysteresis after incident clears: hold min_hold_steps=2 (60, 60) then ramp +20/step (80 -> 100)
    clr1 = vsl.compute_speed_limits(180, [], empty_snapshot)
    assert clr1["S04"] == 60.0
    assert clr1["S03"] == 80.0

    clr2 = vsl.compute_speed_limits(210, [], empty_snapshot)
    assert clr2["S04"] == 60.0
    assert clr2["S03"] == 80.0

    clr3 = vsl.compute_speed_limits(240, [], empty_snapshot)
    assert clr3["S04"] == 80.0
    assert clr3["S03"] == 100.0
    assert clr3["S02"] == 100.0

    clr4 = vsl.compute_speed_limits(270, [], empty_snapshot)
    assert clr4["S04"] == 100.0
    assert all(clr4[sid] == 100.0 for sid in STATION_IDS)

    # 4. Simultaneous incidents at P03 and P04: min(60, 80) -> S03 == 60.0 after 2 steps
    vsl.reset()
    dual_alarms = [
        {"pair_id": "P03", "alarm_state": 2, "pred_incident": 1, "score": 0.9},
        {"pair_id": "P04", "alarm_state": 2, "pred_incident": 1, "score": 0.9},
    ]
    d1 = vsl.compute_speed_limits(300, dual_alarms, empty_snapshot)
    assert d1["S04"] == 80.0
    assert d1["S03"] == 80.0
    assert d1["S02"] == 80.0
    assert d1["S01"] == 80.0
    assert d1["S00"] == 100.0

    d2 = vsl.compute_speed_limits(330, dual_alarms, empty_snapshot)
    assert d2["S04"] == 60.0
    assert d2["S03"] == 60.0
    assert d2["S02"] == 80.0
    assert d2["S01"] == 80.0
    assert d2["S00"] == 100.0

    # Verify reset() zeroes hold counters mid-hold as well
    vsl.compute_speed_limits(360, [], empty_snapshot)  # enters hold step 1
    vsl.reset()
    assert all(vsl._current_speeds[sid] == 100.0 for sid in STATION_IDS)
    assert all(vsl._hold_counters[sid] == 0 for sid in STATION_IDS)
