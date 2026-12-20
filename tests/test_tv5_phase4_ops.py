"""Tests for TV5 Phase 4B/4C modular refactor, charts, run history, and unified CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import tv5_cli
from scripts.run_full_evaluation import run_full_evaluation
from scripts.run_pipeline_demo import main as run_demo
from src.tv5_eval_dashboard import charts, theme
from src.tv5_eval_dashboard.calibration import compute_calibration_metrics
from src.tv5_eval_dashboard.drift import compute_traffic_distribution_shift
from src.tv5_eval_dashboard.metrics import compute_fundamental_diagram_stats
from src.tv5_eval_dashboard.run_history import (
    diff_run_snapshots,
    list_run_snapshots,
    load_run_snapshot,
    save_run_snapshot,
)


@pytest.fixture(scope="module")
def compact_eval_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("tv5_phase4_ops")
    proc = base / "processed"
    out = base / "outputs"
    run_demo(processed_dir=proc, output_dir=out, duration_s=900)
    run_full_evaluation(processed_dir=proc, output_dir=out, strict_all_models=True)
    return proc, out


def test_charts_and_theme_modular_reexports() -> None:
    expected_charts = {
        "build_corridor_profile_figure",
        "build_space_time_heatmap_figure",
        "build_parallel_model_timeline_figure",
        "build_fundamental_diagram_figure",
        "build_roc_figure",
        "build_pr_figure",
        "build_mttd_distribution_figure",
        "build_feature_importance_figure",
        "build_confusion_matrix_figure",
        "build_segmented_bar_figure",
        "build_reliability_diagram_figure",
        "build_traffic_shift_figure",
        "build_vsl_delay_figure",
        "build_vsl_station_impact_figure",
        "build_vsl_safety_smoothness_figure",
        "build_sim_to_real_timeline_figure",
        "summarize_scenario_detections",
        "_summarize_model_on_scenario",
    }
    for name in expected_charts:
        assert hasattr(charts, name), f"Missing re-export on charts package: {name}"

    expected_theme = {
        "MODEL_ORDER",
        "MODEL_LABELS",
        "MODEL_COLORS",
        "PRINT_MODEL_COLORS",
        "TMC_CSS",
        "PRESENTATION_CSS",
        "apply_figure_theme",
        "get_model_colors",
        "_esc",
        "render_vsl_safety_cards_html",
        "render_domain_shift_cards_html",
        "render_data_health_badge_html",
    }
    for name in expected_theme:
        assert hasattr(theme, name), f"Missing re-export on theme facade: {name}"


def test_phase4b_charts_and_xss_safe_cards(compact_eval_dirs: tuple[Path, Path]) -> None:
    proc, out = compact_eval_dirs
    sensor_df = pd.read_csv(proc / "sensor_data.csv")
    gt_df = pd.read_csv(proc / "ground_truth.csv")
    pred_cal8 = pd.read_csv(out / "predictions_cal_8.csv")

    fd_stats = compute_fundamental_diagram_stats(sensor_df)
    fd_fig = charts.build_fundamental_diagram_figure(sensor_df, fd_stats, theme="dark")
    assert len(fd_fig.data) >= 2

    cal_res = {"cal_8": compute_calibration_metrics(gt_df, pred_cal8, n_bins=8, require_unit_interval=False)}
    rel_fig = charts.build_reliability_diagram_figure(cal_res, theme="light")
    assert len(rel_fig.data) >= 2

    std_df = sensor_df[sensor_df["scenario_id"].astype(str).str.contains("vn_standard")]
    bad_df = sensor_df[sensor_df["scenario_id"].astype(str).str.contains("vn_bad")]
    shift_df = compute_traffic_distribution_shift(std_df, bad_df, include_pair_features=True)
    shift_fig = charts.build_traffic_shift_figure(shift_df, theme="dark")
    assert len(shift_fig.data) == 1

    xss_html = theme.render_domain_shift_cards_html(
        shift_df, source_label="<script>alert(1)</script>", target_label="CCTV"
    )
    assert "<script>" not in xss_html
    assert "&lt;script&gt;" in xss_html

    severe_df = pd.DataFrame(
        [
            {
                "feature": "flow_vph",
                "source": "sensor",
                "psi": 12.434,
                "ks_pvalue": 0.001,
                "severity": "severe",
            }
        ]
    )
    severe_html = theme.render_domain_shift_cards_html(severe_df, source_label="SUMO", target_label="CCTV")
    assert "Dịch chuyển lớn" in severe_html
    assert "1 lớn" in severe_html
    assert "Ổn định" not in severe_html
    severe_fig = charts.build_traffic_shift_figure(severe_df, theme="dark")
    assert severe_fig.data[0].marker.color == ("#EF4444",)


def test_vsl_safety_cards_three_way_directional() -> None:
    html_out = theme.render_vsl_safety_cards_html(
        {
            "temporal_compliance_pct": 100.0,
            "temporal_step_violations": 0,
            "max_temporal_gantry_jump_kmh": 20.0,
            "upstream_decel_compliance_pct": 100.0,
            "upstream_decel_violations": 0,
            "max_upstream_decel_jump_kmh": 20.0,
            "downstream_release_compliance_pct": 97.5,
            "downstream_release_violations": 30,
            "max_downstream_release_jump_kmh": 40.0,
            "speed_std_vsl_kmh": 3.55,
            "speed_std_no_vsl_kmh": 4.25,
            "speed_std_reduction_pct": 16.25,
            "shock_rate_vsl_pct": 2.67,
            "shock_rate_no_vsl_pct": 3.92,
            "shock_rate_reduction_pct": 31.91,
        }
    )
    assert "Upstream Decel" in html_out
    assert "Downstream Release" in html_out
    assert "Temporal" in html_out
    assert "97.5%" in html_out


def test_run_history_snapshot_and_diff(compact_eval_dirs: tuple[Path, Path], tmp_path: Path) -> None:
    _proc, out = compact_eval_dirs
    hist_dir = tmp_path / "hist"
    s1 = save_run_snapshot(out, history_dir=hist_dir, label="base")
    s2 = save_run_snapshot(out, history_dir=hist_dir, label="candidate")
    snaps = list_run_snapshots(hist_dir)
    assert len(snaps) == 2

    base = load_run_snapshot(s1)
    cand = load_run_snapshot(s2)
    cand["models"]["cal_8"]["FAR_pct"] = float(base["models"]["cal_8"]["FAR_pct"]) + 0.05
    diff = diff_run_snapshots(base, cand)
    cal8_row = diff["models_diff"].loc[diff["models_diff"]["model_name"] == "cal_8"].iloc[0]
    assert cal8_row["FAR_pct_delta"] == pytest.approx(0.05, abs=1e-6)


def test_tv5_cli_subcommands(
    compact_eval_dirs: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proc, out = compact_eval_dirs

    # validate-csv PASS
    assert (
        tv5_cli.main(["validate-csv", "--schema", "sensor_data", "--path", str(proc / "sensor_data.csv")])
        == 0
    )

    # validate-csv FAIL
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    assert tv5_cli.main(["validate-csv", "--schema", "sensor_data", "--path", str(bad_csv)]) == 1

    # health --json PASS
    capsys.readouterr()
    rc = tv5_cli.main(["health", "--processed-dir", str(proc), "--output-dir", str(out), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["contract_passed"] is True
    assert payload["manifest_in_sync"] is True

    # evaluate + save-snapshot
    hist_snap_rc = tv5_cli.main(
        [
            "evaluate",
            "--processed-dir",
            str(proc),
            "--output-dir",
            str(out),
            "--strict-all-models",
            "--save-snapshot",
            "--label",
            "cli-test",
        ]
    )
    assert hist_snap_rc == 0
