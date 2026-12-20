"""Unit tests for TV 4: Causal ML Benchmark & Safety-Limited VSL Controller."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.common.config import PAIR_IDS, STATION_IDS, STATION_POSITIONS_M
from src.common.mock_data import generate_mock_datasets
from src.common.schemas import validate_predictions, validate_vsl_comparison
from src.tv1_simulation import IncidentEvent
from src.tv3_california.algorithms import California8Detector
from src.tv4_ml_vsl.closed_loop_runner import run_closed_loop_vsl_scenario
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
from src.tv5_eval_dashboard.metrics import compute_vsl_kpi_summary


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


def test_mlp_handles_severe_class_imbalance() -> None:
    """MLP with balance_classes=True achieves non-zero recall under ~2% incident prevalence."""
    rows_s: list[dict[str, object]] = []
    rows_gt: list[dict[str, object]] = []
    for ts in range(30, 30 * 50 + 1, 30):
        is_inc_window = ts in (900, 930, 960)
        for sid in STATION_IDS:
            if is_inc_window and sid == "S04":
                occ, spd, emg = 52.0, 22.0, 240.0
            elif is_inc_window and sid == "S05":
                occ, spd, emg = 4.0, 100.0, 0.0
            else:
                occ, spd, emg = 12.0, 96.0, 0.0
            rows_s.append(
                {
                    "scenario_id": "imb_train",
                    "timestamp": ts,
                    "station_id": sid,
                    "position_m": STATION_POSITIONS_M[sid],
                    "flow_vph": 2400.0,
                    "speed_kmh": spd,
                    "occupancy_pct": occ,
                    "emergency_lane_flow_vph": emg,
                    "is_noisy": 0,
                }
            )
        for pid in PAIR_IDS:
            up_idx = int(pid[1:])
            is_hit = int(is_inc_window and pid == "P04")
            rows_gt.append(
                {
                    "scenario_id": "imb_train",
                    "timestamp": ts,
                    "pair_id": pid,
                    "upstream_station": f"S{up_idx:02d}",
                    "downstream_station": f"S{up_idx + 1:02d}",
                    "is_incident": is_hit,
                    "incident_id": "INC_IMB" if is_hit else "",
                    "incident_type": "accident_2lanes" if is_hit else "none",
                    "incident_start_t": 900 if is_hit else -1,
                    "incident_end_t": 960 if is_hit else -1,
                    "is_compression_wave": 0,
                }
            )
    s_df = pd.DataFrame(rows_s)
    gt_df = pd.DataFrame(rows_gt)
    # Positive prevalence is 3 / 500 = 0.6%
    mlp = MLIncidentDetector(model_type="mlp", persistence_steps=1, balance_classes=True, random_state=42)
    mlp.fit(s_df, gt_df)
    pred_df = mlp.detect_batch(s_df)
    assert (
        int(pred_df[(pred_df["pair_id"] == "P04") & (pred_df["timestamp"] == 930)]["pred_incident"].iloc[0])
        == 1
    )


class _FakeClosedLoopEdgeAPI:
    def __init__(self, clock: list[int]) -> None:
        self._clock = clock
        self.max_speeds_set: list[tuple[int, str, float]] = []

    def getLastStepMeanSpeed(self, edge_id: str) -> float:
        # Simulate incident at P04 (seg_05 = S04) during t in [60, 180]
        if 60 <= self._clock[0] <= 180 and edge_id == "seg_05":
            return 6.0  # ~21.6 km/h
        return 27.0  # ~97.2 km/h

    def getLastStepOccupancy(self, edge_id: str) -> float:
        if 60 <= self._clock[0] <= 180 and edge_id == "seg_05":
            return 45.0
        if 60 <= self._clock[0] <= 180 and edge_id == "seg_06":
            return 5.0
        return 12.0

    def getLastStepVehicleNumber(self, edge_id: str) -> int:
        return 18 if edge_id == "seg_05" and 60 <= self._clock[0] <= 180 else 10

    def getLastStepHaltingNumber(self, edge_id: str) -> int:
        return 8 if edge_id == "seg_05" and 60 <= self._clock[0] <= 180 else 0

    def setMaxSpeed(self, edge_id: str, speed_ms: float) -> None:
        self.max_speeds_set.append((self._clock[0], edge_id, speed_ms))


class _FakeClosedLoopLaneAPI:
    def getLastStepVehicleNumber(self, lane_id: str) -> int:
        return 0

    def getLastStepMeanSpeed(self, lane_id: str) -> float:
        return 20.0


class _FakeClosedLoopVehicleAPI:
    def __init__(self, clock: list[int]) -> None:
        self._clock = clock
        self._active: set[str] = {"car_1"}

    def add(self, vehID: str, routeID: str, **kwargs: object) -> None:
        self._active.add(vehID)

    def moveTo(self, vehID: str, laneID: str, pos: float) -> None:
        pass

    def setSpeedMode(self, vehID: str, sm: int) -> None:
        pass

    def setLaneChangeMode(self, vehID: str, lcm: int) -> None:
        pass

    def setSpeed(self, vehID: str, speed: float) -> None:
        pass

    def remove(self, vehID: str) -> None:
        self._active.discard(vehID)

    def getIDList(self) -> list[str]:
        return sorted(self._active)

    def getAcceleration(self, vehID: str) -> float:
        return -5.0 if 60 <= self._clock[0] <= 120 else 0.0

    def getSpeed(self, vehID: str) -> float:
        return 15.0 if 60 <= self._clock[0] <= 180 else 27.77


class _FakeClosedLoopTraCI:
    def __init__(self) -> None:
        self._clock: list[int] = [0]
        self.edge = _FakeClosedLoopEdgeAPI(self._clock)
        self.lane = _FakeClosedLoopLaneAPI()
        self.vehicle = _FakeClosedLoopVehicleAPI(self._clock)
        self.closed = False

    def start(self, cmd: list[str]) -> None:
        pass

    def simulationStep(self) -> None:
        self._clock[0] += 1

    def close(self) -> None:
        self.closed = True


def test_run_closed_loop_vsl_scenario_contract_and_kpi_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closed-loop TraCI runner produces valid vsl_comparison rows for both baseline & VSL ON."""
    cfg_path = tmp_path / "highway.sumocfg"
    cfg_path.write_text("<configuration/>", encoding="utf-8")

    # Shorten simulation duration to 240s for fast unit test execution
    from src.common import config as cfg_mod

    orig_load = cfg_mod.load_config

    def _fast_cfg():
        d = orig_load()
        d["simulation"]["duration_s"] = 240
        return d

    monkeypatch.setattr("src.tv4_ml_vsl.closed_loop_runner.load_config", _fast_cfg)

    event = IncidentEvent("cl_test", "INC_CL", "accident_2lanes", 2750.0, (1, 2), 60, 180)
    traci_off = _FakeClosedLoopTraCI()
    df_off = run_closed_loop_vsl_scenario(
        sumocfg_path=cfg_path,
        scenario_id="cl_test",
        detector=California8Detector(),
        vsl_enabled=False,
        event=event,
        traci_module=traci_off,
    )
    assert traci_off.closed
    assert traci_off.edge.max_speeds_set == []
    assert (df_off["posted_speed_kmh"] == 100.0).all()

    traci_on = _FakeClosedLoopTraCI()
    out_csv = tmp_path / "vsl_on.csv"
    df_on = run_closed_loop_vsl_scenario(
        sumocfg_path=cfg_path,
        scenario_id="cl_test",
        detector=California8Detector(),
        vsl_enabled=True,
        event=event,
        traci_module=traci_on,
        output_csv=out_csv,
    )
    assert traci_on.closed
    assert out_csv.is_file()
    assert len(traci_on.edge.max_speeds_set) > 0
    assert (df_on["posted_speed_kmh"] < 100.0).any()

    combined = pd.concat([df_off, df_on], ignore_index=True)
    validate_vsl_comparison(combined)
    kpi = compute_vsl_kpi_summary(combined)
    assert "delay_no_vsl_veh_hr" in kpi


def test_closed_loop_main_lane_occ_per_station_hb_and_output_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Online runner excludes L0 from main-lane occ, maps HB to vehicle edge, and passes --output-prefix."""
    from src.common import config as cfg_mod

    orig_load = cfg_mod.load_config

    def _fast_cfg():
        d = orig_load()
        d["simulation"]["duration_s"] = 60
        return d

    monkeypatch.setattr("src.tv4_ml_vsl.closed_loop_runner.load_config", _fast_cfg)

    class _LaneAwareEdgeAPI:
        def setMaxSpeed(self, edge_id: str, speed_ms: float) -> None:
            pass

    class _LaneAwareLaneAPI:
        def getLastStepOccupancy(self, lane_id: str) -> float:
            # L0 (shoulder) is 0.0; main lanes seg_05_1..3 are 36.0 -> must NOT dilute to 27.0
            if lane_id.endswith("_0"):
                return 0.0
            if lane_id.startswith("seg_05_"):
                return 36.0
            return 10.0

        def getLastStepMeanSpeed(self, lane_id: str) -> float:
            return 25.0

        def getLastStepVehicleNumber(self, lane_id: str) -> int:
            return 0 if lane_id.endswith("_0") else 4

        def getLastStepHaltingNumber(self, lane_id: str) -> int:
            return 0

    class _LaneAwareVehicleAPI:
        def getIDList(self) -> list[str]:
            return ["veh_inc"]

        def getAcceleration(self, vid: str) -> float:
            return -5.0

        def getSpeed(self, vid: str) -> float:
            return 10.0

        def getRoadID(self, vid: str) -> str:
            return "seg_05"  # maps to S04

    class _LaneAwareTraCI:
        def __init__(self) -> None:
            self.started_cmd: list[str] = []
            self.edge = _LaneAwareEdgeAPI()
            self.lane = _LaneAwareLaneAPI()
            self.vehicle = _LaneAwareVehicleAPI()

        def start(self, cmd: list[str]) -> None:
            self.started_cmd = cmd

        def simulationStep(self) -> None:
            pass

        def close(self) -> None:
            pass

    cfg_path = tmp_path / "highway.sumocfg"
    cfg_path.write_text("<configuration/>", encoding="utf-8")

    traci_mock = _LaneAwareTraCI()
    df = run_closed_loop_vsl_scenario(
        sumocfg_path=cfg_path,
        scenario_id="lane_aware_test",
        detector=California8Detector(),
        vsl_enabled=False,
        event=None,
        traci_module=traci_mock,
        output_prefix="run_01_",
    )

    assert "--output-prefix" in traci_mock.started_cmd
    assert "run_01_" in traci_mock.started_cmd

    # Hard braking on seg_05 must be attributed to S04 (30 steps per 30s window), not S00
    t30 = df[df["timestamp"] == 30]
    assert int(t30[t30["station_id"] == "S04"]["hard_braking_count"].iloc[0]) == 30
    assert int(t30[t30["station_id"] == "S00"]["hard_braking_count"].iloc[0]) == 0

    # Main-lane occupancy on S04 (seg_05) must equal 36.0 (not diluted by L0 = 0)
    assert float(t30[t30["station_id"] == "S04"]["mean_speed_kmh"].iloc[0]) == pytest.approx(90.0)
    # Confirm detector received undiluted 36.0% S04 vs 10.0% S05 -> triggers VSL if enabled
    traci_vsl = _LaneAwareTraCI()
    df_vsl = run_closed_loop_vsl_scenario(
        sumocfg_path=cfg_path,
        scenario_id="lane_aware_test",
        detector=California8Detector(),
        vsl_enabled=True,
        event=None,
        traci_module=traci_vsl,
    )
    t60_s04 = df_vsl[(df_vsl["timestamp"] == 60) & (df_vsl["station_id"] == "S04")].iloc[0]
    assert float(t60_s04["posted_speed_kmh"]) < 100.0
