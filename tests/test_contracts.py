"""Automated Data Contract & Vertical-Slice Smoke Tests — Team Thanh Tung."""

from __future__ import annotations

from pathlib import Path

from src.common.config import PAIR_IDS, STATION_IDS, load_config
from src.common.mock_data import generate_mock_datasets
from src.common.schemas import (
    validate_ground_truth,
    validate_predictions,
    validate_sensor_data,
    validate_vsl_comparison,
)
from src.tv1_simulation.network_builder import build_sumo_xml_files
from src.tv2_sensor_pipeline.ground_truth import build_ground_truth, locate_pair_for_position
from src.tv2_sensor_pipeline.noise_injector import inject_sensor_noise
from src.tv3_california import California7Detector, California8Detector, CaliforniaOriginalDetector
from src.tv4_ml_vsl import MLIncidentDetector, RuleBasedVSLController
from src.tv5_eval_dashboard import compute_aid_metrics, compute_vsl_kpi_summary


def test_config_and_corridor_geometry() -> None:
    cfg = load_config()
    assert cfg["highway"]["study_length_m"] == 5000
    assert len(STATION_IDS) == 11
    assert len(PAIR_IDS) == 10


def test_tv1_network_builder_creates_xml(tmp_path: Path) -> None:
    paths = build_sumo_xml_files(output_dir=tmp_path, behavior="vn_bad", demand_level="high")
    for key in ("nodes", "edges", "routes", "detectors", "sumocfg"):
        assert paths[key].exists()
        assert paths[key].stat().st_size > 0
    assert 'allow="emergency custom1"' in paths["edges"].read_text(encoding="utf-8")


def test_mock_datasets_and_tv2_pipeline() -> None:
    sensor_df, gt_df, vsl_df = generate_mock_datasets(duration_s=1800)
    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)
    validate_vsl_comparison(vsl_df)

    noisy_df = inject_sensor_noise(sensor_df, level="medium", seed=7)
    validate_sensor_data(noisy_df)
    assert (noisy_df["is_noisy"] == 1).all()

    assert locate_pair_for_position(2750.0) == "P04"
    rebuilt_gt = build_ground_truth(
        sensor_df[sensor_df["scenario_id"] == "vn_bad_high_acc2"],
        [
            {
                "scenario_id": "vn_bad_high_acc2",
                "incident_id": "INC_TEST",
                "incident_type": "accident_2lanes",
                "position_m": 2750.0,
                "start_t": 1200,
                "end_t": 1500,
            }
        ],
    )
    validate_ground_truth(rebuilt_gt)
    assert int(rebuilt_gt["is_incident"].sum()) == 11  # 1200..1500 inclusive step 30s = 11 intervals


def test_tv3_california_family_and_tv5_metrics() -> None:
    sensor_df, gt_df, _ = generate_mock_datasets(duration_s=3600)
    for det in (CaliforniaOriginalDetector(), California7Detector(), California8Detector()):
        preds = det.detect_batch(sensor_df)
        validate_predictions(preds)
        metrics = compute_aid_metrics(gt_df, preds)
        assert metrics["incidents_total"] == 3
        assert metrics["DR_pct"] >= 66.0
        assert 0.0 <= metrics["FAR_pct"] <= 100.0
        assert metrics["ROC_AUC"] > 0.70


def test_tv4_ml_detector_and_vsl_controller_cascade() -> None:
    sensor_df, gt_df, vsl_df = generate_mock_datasets(duration_s=2700)
    train_s = sensor_df[sensor_df["scenario_id"] != "vn_bad_high_acc2"]
    train_g = gt_df[gt_df["scenario_id"] != "vn_bad_high_acc2"]
    test_s = sensor_df[sensor_df["scenario_id"] == "vn_bad_high_acc2"]

    rf = MLIncidentDetector(model_type="rf", random_state=42).fit(train_s, train_g)
    preds = rf.detect_batch(test_s)
    validate_predictions(preds)

    vsl = RuleBasedVSLController()
    fake_alarms = [{"pair_id": p, "pred_incident": 1 if p == "P04" else 0} for p in PAIR_IDS]
    step1 = vsl.compute_speed_limits(1200, fake_alarms, {})
    step2 = vsl.compute_speed_limits(1230, fake_alarms, {})
    # Safety rate-limit: S04 steps 100 -> 80 -> 60 km/h (never drops 40 km/h in 1 step)
    assert step1["S04"] == 80.0
    assert step2["S04"] == 60.0
    assert step2["S03"] == 80.0
    assert step2["S02"] == 80.0
    assert step2["S00"] == 100.0

    vsl_kpi = compute_vsl_kpi_summary(vsl_df)
    assert vsl_kpi["delay_reduction_pct"] > 0.0
    assert vsl_kpi["hard_braking_reduction_pct"] > 0.0
