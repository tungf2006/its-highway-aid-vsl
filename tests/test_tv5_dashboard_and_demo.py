"""Strict TDD test suite for Task 7: TV 5B TMC Streamlit Dashboard & Demo Runner."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.common.config import PROJECT_ROOT
from src.common.schemas import (
    validate_ground_truth,
    validate_predictions,
    validate_sensor_data,
    validate_vsl_comparison,
)

APP_PATH: Path = PROJECT_ROOT / "src" / "tv5_eval_dashboard" / "app.py"
EXPECTED_MODELS: set[str] = {"cal_orig", "cal_7", "cal_8", "rf", "mlp"}


def test_run_pipeline_demo_creates_all_artifacts(tmp_path: Path) -> None:
    """run_pipeline_demo.main() must generate all 9 validated pipeline artifacts."""
    from scripts.run_pipeline_demo import main

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"

    main(processed_dir=processed_dir, output_dir=output_dir)

    sensor_path = processed_dir / "sensor_data.csv"
    gt_path = processed_dir / "ground_truth.csv"
    vsl_path = output_dir / "vsl_comparison.csv"
    summary_path = output_dir / "metrics_summary.csv"

    assert sensor_path.is_file()
    assert gt_path.is_file()
    assert vsl_path.is_file()
    assert summary_path.is_file()

    sensor_df = pd.read_csv(sensor_path)
    gt_df = pd.read_csv(gt_path, keep_default_na=False)
    vsl_df = pd.read_csv(vsl_path)

    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)
    validate_vsl_comparison(vsl_df)

    for model_name in sorted(EXPECTED_MODELS):
        pred_path = output_dir / f"predictions_{model_name}.csv"
        assert pred_path.is_file(), f"Missing prediction artifact: {pred_path}"
        pred_df = pd.read_csv(pred_path)
        validate_predictions(pred_df)
        assert set(pred_df["model_name"].astype(str).unique()) == {model_name}
        assert len(pred_df) == len(gt_df)

    summary_df = pd.read_csv(summary_path)
    assert len(summary_df) == 5
    assert set(summary_df["model_name"].astype(str)) == EXPECTED_MODELS
    required_summary_cols = {
        "model_name",
        "DR_pct",
        "FAR_pct",
        "MTTD_s",
        "PI",
        "ROC_AUC",
        "wave_false_alarms",
    }
    assert required_summary_cols.issubset(set(summary_df.columns))


def test_streamlit_dashboard_renders_3_tabs_without_errors_or_deprecations(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Dashboard renders 3 tabs & 7 KPI metrics cleanly without deprecated params."""
    pytest.importorskip("streamlit", minversion="1.68.0")
    from streamlit.proto.Metric_pb2 import Metric as MetricProto
    from streamlit.testing.v1 import AppTest

    from scripts.run_pipeline_demo import main

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    main(processed_dir=processed_dir, output_dir=output_dir)

    assert APP_PATH.is_file(), f"Streamlit app not found at {APP_PATH}"
    app_source = APP_PATH.read_text(encoding="utf-8")
    assert "use_container_width" not in app_source
    assert 'delta_color="off"' in app_source or "delta_color='off'" in app_source
    assert 'delta_color="inverse"' in app_source or "delta_color='inverse'" in app_source

    monkeypatch.setenv("ITS_PROCESSED_DIR", str(processed_dir))
    monkeypatch.setenv("ITS_OUTPUT_DIR", str(output_dir))

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    assert not at.exception, f"Unexpected Streamlit exceptions: {at.exception}"
    assert len(at.tabs) == 4
    assert len(at.metric) == 7

    # Tab 1: 4 corridor KPI metrics; Min Speed must render with delta_color="off" (GRAY)
    tab1_metrics = at.tabs[0].metric
    assert len(tab1_metrics) == 4
    min_speed_metrics = [
        m
        for m in tab1_metrics
        if "thấp nhất" in m.label.lower() or "min speed" in m.label.lower()
    ]
    assert len(min_speed_metrics) == 1
    assert min_speed_metrics[0].proto.color == MetricProto.MetricColor.GRAY

    # Tab 3: 3 VSL KPI metrics; negative reduction deltas must render GREEN (delta_color="inverse")
    tab3_metrics = at.tabs[2].metric
    assert len(tab3_metrics) == 3
    for metric in tab3_metrics:
        assert metric.delta.startswith("-"), (
            f"Expected negative reduction delta for {metric.label!r}, got {metric.delta!r}"
        )
        assert metric.proto.color == MetricProto.MetricColor.GREEN, (
            f"Expected GREEN metric color (delta_color='inverse') for {metric.label!r}"
        )


def test_streamlit_dashboard_graceful_empty_data_warning(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Dashboard must display a graceful warning with zero exceptions on empty data dirs."""
    pytest.importorskip("streamlit", minversion="1.68.0")
    from streamlit.testing.v1 import AppTest

    assert APP_PATH.is_file(), f"Streamlit app not found at {APP_PATH}"

    empty_processed = tmp_path / "empty_processed"
    empty_outputs = tmp_path / "empty_outputs"
    empty_processed.mkdir(parents=True, exist_ok=True)
    empty_outputs.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("ITS_PROCESSED_DIR", str(empty_processed))
    monkeypatch.setenv("ITS_OUTPUT_DIR", str(empty_outputs))

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    assert not at.exception, f"Unexpected Streamlit exceptions on empty dir: {at.exception}"
    assert len(at.warning) >= 1


def test_load_sim_to_real_bundle_ignores_zero_byte_files(tmp_path: Path) -> None:
    """Empty 0-byte Sim-to-Real CSVs must fall back cleanly to the built-in demo bundle."""
    from src.tv5_eval_dashboard.app import _load_sim_to_real_bundle

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    s2r_dir = output_dir / "sim_to_real"
    processed_dir.mkdir(parents=True, exist_ok=True)
    s2r_dir.mkdir(parents=True, exist_ok=True)

    (processed_dir / "video_sensor_data.csv").write_text("", encoding="utf-8")
    (s2r_dir / "predictions_video_cal_8.csv").write_text("", encoding="utf-8")
    (s2r_dir / "predictions_video_mlp.csv").write_text("", encoding="utf-8")
    (s2r_dir / "advisory_vsl_video.csv").write_text("", encoding="utf-8")

    video_df, pred_c8, pred_mlp, adv_df, is_real = _load_sim_to_real_bundle(processed_dir, output_dir)
    assert is_real is False
    assert not video_df.empty and not pred_c8.empty and not pred_mlp.empty and not adv_df.empty
