"""Unit tests for TV 4 ML AID training CLI and feature importance utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.common.schemas import validate_predictions
from src.tv4_ml_vsl.features import FEATURE_COLUMNS
from src.tv4_ml_vsl.ml_models import MLIncidentDetector
from src.tv4_ml_vsl.train_ml_aid import (
    compute_feature_importance,
    main,
    run_training_pipeline,
)


def _build_synthetic_two_scenario_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a minimal 2-scenario dataset compliant with Data Contract v1.0."""
    station_ids = [f"S{idx:02d}" for idx in range(11)]
    pair_ids = [f"P{idx:02d}" for idx in range(10)]
    sensor_rows: list[dict[str, object]] = []
    gt_rows: list[dict[str, object]] = []

    for scenario_id, inc_start in [("sc_real_01", 150), ("sc_real_02", 180)]:
        for ts in range(30, 330, 30):
            is_inc_window = inc_start <= ts <= inc_start + 60
            for idx, station_id in enumerate(station_ids):
                occ = 12.0
                speed = 95.0
                flow = 1800.0
                emg_flow = 0.0
                if is_inc_window and idx == 4:
                    occ = 68.0
                    speed = 25.0
                    flow = 900.0
                    emg_flow = 360.0
                elif is_inc_window and idx == 5:
                    occ = 7.0
                    speed = 98.0
                    flow = 750.0
                sensor_rows.append(
                    {
                        "scenario_id": scenario_id,
                        "timestamp": ts,
                        "station_id": station_id,
                        "position_m": float((idx + 1) * 500),
                        "flow_vph": flow,
                        "speed_kmh": speed,
                        "occupancy_pct": occ,
                        "emergency_lane_flow_vph": emg_flow,
                        "is_noisy": 0,
                    }
                )
            for pair_idx, pair_id in enumerate(pair_ids):
                is_inc = int(is_inc_window and pair_id == "P04")
                gt_rows.append(
                    {
                        "scenario_id": scenario_id,
                        "timestamp": ts,
                        "pair_id": pair_id,
                        "upstream_station": f"S{pair_idx:02d}",
                        "downstream_station": f"S{pair_idx + 1:02d}",
                        "is_incident": is_inc,
                        "incident_id": f"{scenario_id}_inc" if is_inc else "none",
                        "incident_type": "accident_2lanes" if is_inc else "none",
                        "incident_start_t": inc_start if is_inc else 0,
                        "incident_end_t": inc_start + 60 if is_inc else 0,
                        "is_compression_wave": 0,
                    }
                )

    return pd.DataFrame(sensor_rows), pd.DataFrame(gt_rows)


def test_compute_feature_importance_requires_fitted_detector() -> None:
    """Unfitted detector must raise RuntimeError."""
    sensor_df, gt_df = _build_synthetic_two_scenario_data()
    detector = MLIncidentDetector(model_type="rf")
    with pytest.raises(RuntimeError, match="fitted"):
        compute_feature_importance(detector, sensor_df, gt_df)


def test_compute_feature_importance_rf_and_mlp() -> None:
    """Feature importance output covers all 15 features including emg_flow_up."""
    sensor_df, gt_df = _build_synthetic_two_scenario_data()

    rf_m = MLIncidentDetector(model_type="rf", random_state=42).fit(sensor_df, gt_df)
    rf_fi = compute_feature_importance(rf_m, sensor_df, gt_df, random_state=42)
    assert len(rf_fi) == len(FEATURE_COLUMNS)
    assert set(rf_fi["feature"]) == set(FEATURE_COLUMNS)
    assert "emg_flow_up" in set(rf_fi["feature"])
    assert (rf_fi["method"] == "mdi").all()

    mlp_m = MLIncidentDetector(model_type="mlp", random_state=42).fit(sensor_df, gt_df)
    mlp_fi = compute_feature_importance(mlp_m, sensor_df, gt_df, random_state=42, n_repeats=2)
    assert len(mlp_fi) == len(FEATURE_COLUMNS)
    assert (mlp_fi["method"] == "permutation").all()


def test_run_training_pipeline_and_cli(tmp_path: Path) -> None:
    """CLI pipeline writes valid predictions, joblib bundle, version, and FI CSV."""
    sensor_df, gt_df = _build_synthetic_two_scenario_data()
    sensor_csv = tmp_path / "sensor_data.csv"
    gt_csv = tmp_path / "ground_truth.csv"
    sensor_df.to_csv(sensor_csv, index=False)
    gt_df.to_csv(gt_csv, index=False)

    out_dir = tmp_path / "outputs"
    models_dir = tmp_path / "models"
    artifacts = run_training_pipeline(
        sensor_csv=sensor_csv,
        gt_csv=gt_csv,
        output_dir=out_dir,
        models_dir=models_dir,
        n_repeats=2,
    )

    for path in artifacts.values():
        assert path.exists()

    validate_predictions(pd.read_csv(artifacts["predictions_mlp"]))
    validate_predictions(pd.read_csv(artifacts["predictions_rf"]))

    loaded = MLIncidentDetector.load(artifacts["mlp_model"])
    assert loaded.model_type == "mlp"
    assert artifacts["sklearn_version"].read_text(encoding="utf-8").strip() != ""

    exit_code = main(
        [
            "--sensor-csv",
            str(sensor_csv),
            "--gt-csv",
            str(gt_csv),
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--models-dir",
            str(tmp_path / "cli_models"),
            "--n-repeats",
            "2",
        ]
    )
    assert exit_code == 0
