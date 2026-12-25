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
    tv5_sources = "\n".join(
        py_file.read_text(encoding="utf-8") for py_file in sorted(APP_PATH.parent.rglob("*.py"))
    )
    assert "use_container_width" not in tv5_sources
    assert 'delta_color="off"' in tv5_sources or "delta_color='off'" in tv5_sources
    assert 'delta_color="inverse"' in tv5_sources or "delta_color='inverse'" in tv5_sources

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
        m for m in tab1_metrics if "thấp nhất" in m.label.lower() or "min speed" in m.label.lower()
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


def test_tv5_package_exports() -> None:
    """TV 5 package root exposes all evaluation engine functions."""
    import src.tv5_eval_dashboard as tv5

    for fn_name in (
        "compute_aid_metrics",
        "compute_confusion_matrix",
        "compute_roc_data",
        "compute_segmented_aid_metrics",
        "compute_vsl_kpi_summary",
    ):
        assert hasattr(tv5, fn_name), f"Missing export: {fn_name}"


def test_run_full_evaluation_real_csv_workflow_and_guards(tmp_path: Path) -> None:
    """run_full_evaluation reads existing CSVs, computes segments + VSL KPIs, and guards errors."""
    import json

    from scripts.run_full_evaluation import run_full_evaluation
    from scripts.run_pipeline_demo import main as run_demo

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    run_demo(processed_dir=processed_dir, output_dir=output_dir)

    # Remove summary outputs to prove run_full_evaluation generates them purely from inputs
    (output_dir / "metrics_summary.csv").unlink()
    res = run_full_evaluation(processed_dir=processed_dir, output_dir=output_dir, strict_all_models=True)

    assert (output_dir / "metrics_summary.csv").is_file()
    assert (output_dir / "metrics_segmented.csv").is_file()
    assert (output_dir / "vsl_kpi_summary.json").is_file()

    summary_df = res["metrics_summary"]
    assert set(summary_df["model_name"].astype(str)) == EXPECTED_MODELS
    for col in ("TP", "FP", "TN", "FN"):
        assert col in summary_df.columns

    seg_df = res["metrics_segmented"]
    assert set(seg_df["dimension"].unique()) == {
        "by_scenario_group",
        "by_incident_type",
        "by_flow_level",
    }
    assert set(seg_df["model_name"].astype(str)) == EXPECTED_MODELS

    vsl_json = json.loads((output_dir / "vsl_kpi_summary.json").read_text(encoding="utf-8"))
    assert vsl_json["delay_reduction_pct"] > 0.0

    # Optional vsl_comparison.csv: when absent, evaluation succeeds with vsl_kpi=None
    (output_dir / "vsl_comparison.csv").unlink()
    (output_dir / "vsl_kpi_summary.json").unlink()
    res_no_vsl = run_full_evaluation(processed_dir=processed_dir, output_dir=output_dir)
    assert res_no_vsl["vsl_kpi"] is None
    assert res_no_vsl["vsl_kpi_path"] is None

    # strict_all_models=True rejects missing canonical prediction files
    (output_dir / "predictions_rf.csv").unlink()
    with pytest.raises(FileNotFoundError, match="predictions_rf.csv"):
        run_full_evaluation(processed_dir=processed_dir, output_dir=output_dir, strict_all_models=True)

    # Non-strict still works with remaining 4 models
    res_partial = run_full_evaluation(
        processed_dir=processed_dir, output_dir=output_dir, strict_all_models=False
    )
    assert len(res_partial["metrics_summary"]) == 4

    # Corrupted prediction schema must raise ValueError
    (output_dir / "predictions_cal_8.csv").write_text("bad_col\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        run_full_evaluation(processed_dir=processed_dir, output_dir=output_dir)


def test_dashboard_new_tab2_and_tab3_figures(tmp_path: Path) -> None:
    """New Confusion Matrix, Segmented Bar, and VSL Station Impact figures build cleanly."""
    from scripts.run_pipeline_demo import main as run_demo
    from src.tv5_eval_dashboard.app import (
        _build_confusion_matrix_figure,
        _build_segmented_bar_figure,
        _build_segmented_dataframe,
        _build_vsl_station_impact_figure,
        _load_datasets,
    )

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    run_demo(processed_dir=processed_dir, output_dir=output_dir)
    loaded = _load_datasets(processed_dir, output_dir)
    assert loaded is not None
    sensor_df, gt_df, vsl_df, _summary_df, predictions = loaded

    cm_fig = _build_confusion_matrix_figure({"TP": 80, "FP": 2, "TN": 3500, "FN": 18}, "California #8")
    assert len(cm_fig.data) == 1

    seg_df = _build_segmented_dataframe(gt_df, predictions, sensor_df=sensor_df)
    assert not seg_df.empty
    assert set(seg_df["dimension"].unique()) == {"by_scenario_group", "by_incident_type", "by_flow_level"}

    bar_fig = _build_segmented_bar_figure(seg_df, "by_scenario_group", "FAR_pct", "FAR (%)")
    assert len(bar_fig.data) == 5

    station_fig = _build_vsl_station_impact_figure(vsl_df)
    assert len(station_fig.data) == 4
