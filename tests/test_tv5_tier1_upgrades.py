"""Tests for Tier 1 upgrades: modular cache, Space-Time Heatmap, Auto-Play Replay & exporter."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from src.common.config import PROJECT_ROOT
from src.tv4_ml_vsl.vsl_controller import RuleBasedVSLController

APP_PATH: Path = PROJECT_ROOT / "src" / "tv5_eval_dashboard" / "app.py"


def test_data_loader_mtime_cache_invalidation(tmp_path: Path) -> None:
    """compute_files_signature and load_datasets must reflect file content/mtime updates."""
    from scripts.run_pipeline_demo import main as run_demo
    from src.tv5_eval_dashboard.data_loader import compute_files_signature, load_datasets

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    run_demo(processed_dir=processed_dir, output_dir=output_dir)

    summary_path = output_dir / "metrics_summary.csv"
    sig_before = compute_files_signature([summary_path])
    loaded_before = load_datasets(processed_dir, output_dir)
    assert loaded_before is not None
    rows_before = len(loaded_before[3])

    # Modify summary CSV and force a newer mtime_ns for deterministic invalidation
    df_mod = pd.read_csv(summary_path)
    df_mod = df_mod.iloc[:-1].copy()
    df_mod.to_csv(summary_path, index=False)
    stat = summary_path.stat()
    os.utime(summary_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    sig_after = compute_files_signature([summary_path])
    assert sig_after != sig_before

    loaded_after = load_datasets(processed_dir, output_dir)
    assert loaded_after is not None
    assert len(loaded_after[3]) == rows_before - 1


def test_gantry_timeline_matches_causal_controller(tmp_path: Path) -> None:
    """Precomputed gantry timeline must match step-by-step RuleBasedVSLController exactly."""
    from scripts.run_pipeline_demo import main as run_demo
    from src.tv5_eval_dashboard.data_loader import (
        compute_gantry_speeds_at_timestamp,
        compute_gantry_timeline,
        load_datasets,
    )

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    run_demo(processed_dir=processed_dir, output_dir=output_dir)

    loaded = load_datasets(processed_dir, output_dir)
    assert loaded is not None
    sensor_df, _gt_df, _vsl_df, _summary_df, predictions = loaded

    scn_id = (
        "vn_bad_high_acc2"
        if "vn_bad_high_acc2" in set(sensor_df["scenario_id"])
        else str(sensor_df["scenario_id"].iloc[0])
    )
    scn_sensor = sensor_df[sensor_df["scenario_id"].astype(str) == scn_id]
    scn_pred = predictions["cal_8"][predictions["cal_8"]["scenario_id"].astype(str) == scn_id]

    timeline = compute_gantry_timeline(scn_sensor, scn_pred)
    assert len(timeline) == scn_sensor["timestamp"].nunique()

    controller = RuleBasedVSLController()
    pred_by_ts = {
        int(ts): grp[["pair_id", "alarm_state", "pred_incident"]].to_dict("records")
        for ts, grp in scn_pred.groupby("timestamp", sort=True)
    }
    for ts, grp in scn_sensor.groupby("timestamp", sort=True):
        ts_int = int(ts)
        snapshot = {
            str(r["station_id"]): {
                "flow_vph": float(r["flow_vph"]),
                "speed_kmh": float(r["speed_kmh"]),
                "occupancy_pct": float(r["occupancy_pct"]),
            }
            for _, r in grp.iterrows()
        }
        expected = controller.compute_speed_limits(ts_int, pred_by_ts.get(ts_int, []), snapshot)
        assert timeline[ts_int] == expected
        assert compute_gantry_speeds_at_timestamp(scn_sensor, scn_pred, ts_int, timeline=timeline) == expected


def test_replay_helpers_step_bounds_wrap_and_incident_jump() -> None:
    """Replay helper utilities handle bounds, wrap-around, and incident jump properly."""
    from src.tv5_eval_dashboard.tabs.tab_corridor import (
        resolve_default_timestamp,
        resolve_incident_start_timestamp,
        step_timestamp,
    )

    timestamps = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300]
    gt_inc = pd.DataFrame(
        [
            {"is_incident": 0, "incident_start_t": 0},
            {"is_incident": 1, "incident_start_t": 120},
        ]
    )
    gt_clear = pd.DataFrame([{"is_incident": 0, "incident_start_t": 0}])

    assert step_timestamp(timestamps, 30, -1, wrap=False) == 30
    assert step_timestamp(timestamps, 300, 1, wrap=False) == 300
    assert step_timestamp(timestamps, 300, 1, wrap=True) == 30
    assert step_timestamp(timestamps, 30, -1, wrap=True) == 300
    assert step_timestamp(timestamps, 90, 2, wrap=False) == 150

    assert resolve_incident_start_timestamp(timestamps, gt_inc) == 90
    assert resolve_incident_start_timestamp(timestamps, gt_clear) == 30
    assert resolve_default_timestamp(timestamps, gt_inc) == 300
    assert resolve_default_timestamp(timestamps, gt_clear) == 180


def test_space_time_heatmap_speed_and_occupancy_dark_and_light(tmp_path: Path) -> None:
    """Space-Time Heatmap renders speed/occupancy, dark/light themes, overlays, and MTTD."""
    from scripts.run_pipeline_demo import main as run_demo
    from src.tv5_eval_dashboard.charts import (
        build_space_time_heatmap_figure,
        summarize_scenario_detections,
    )
    from src.tv5_eval_dashboard.data_loader import load_datasets

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    run_demo(processed_dir=processed_dir, output_dir=output_dir)
    loaded = load_datasets(processed_dir, output_dir)
    assert loaded is not None
    sensor_df, gt_df, _vsl_df, _summary_df, predictions = loaded

    scn_id = (
        "vn_bad_high_acc2"
        if "vn_bad_high_acc2" in set(sensor_df["scenario_id"])
        else str(sensor_df["scenario_id"].iloc[0])
    )
    scn_sensor = sensor_df[sensor_df["scenario_id"].astype(str) == scn_id]
    scn_gt = gt_df[gt_df["scenario_id"].astype(str) == scn_id]
    scn_cal8 = predictions["cal_8"][predictions["cal_8"]["scenario_id"].astype(str) == scn_id]
    scn_mlp = predictions["mlp"][predictions["mlp"]["scenario_id"].astype(str) == scn_id]

    summary = summarize_scenario_detections(scn_gt, scn_cal8, compare_pred=scn_mlp)
    assert summary["has_incident"] is True
    assert summary["primary"]["alarm_points"] >= 0
    assert summary["compare"] is not None

    fig_dark = build_space_time_heatmap_figure(
        scn_sensor,
        scn_gt,
        scn_cal8,
        metric="speed_kmh",
        current_ts=int(scn_sensor["timestamp"].median()),
        compare_pred=scn_mlp,
        model_label="Cal #8",
        compare_label="MLP",
        theme="dark",
    )
    assert fig_dark.layout.paper_bgcolor == "#0F172A"
    assert fig_dark.data[0].type == "heatmap"
    assert len(fig_dark.layout.shapes) >= 1  # GT window + replay cursor

    fig_light = build_space_time_heatmap_figure(
        scn_sensor,
        scn_gt,
        scn_cal8,
        metric="occupancy_pct",
        current_ts=None,
        compare_pred=scn_mlp,
        model_label="Cal #8",
        compare_label="MLP",
        theme="light",
    )
    assert fig_light.layout.paper_bgcolor == "#FFFFFF"
    assert fig_light.data[0].type == "heatmap"

    with pytest.raises(ValueError, match="Unsupported space-time metric"):
        build_space_time_heatmap_figure(scn_sensor, scn_gt, scn_cal8, metric="invalid_col")


def test_streamlit_apptest_replay_buttons_and_spacetime_controls(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """AppTest exercises replay buttons, toggle, and Space-Time metric switch cleanly."""
    pytest.importorskip("streamlit", minversion="1.68.0")
    from streamlit.testing.v1 import AppTest

    from scripts.run_pipeline_demo import main as run_demo

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    run_demo(processed_dir=processed_dir, output_dir=output_dir)

    monkeypatch.setenv("ITS_PROCESSED_DIR", str(processed_dir))
    monkeypatch.setenv("ITS_OUTPUT_DIR", str(output_dir))

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert len(at.metric) == 7

    # Jump to incident start
    at.button(key="replay_jump_incident").click().run()
    assert not at.exception
    ts_after_jump = int(at.session_state["tmc_current_ts"])

    # Step +30s
    at.button(key="replay_next").click().run()
    assert not at.exception
    ts_after_next = int(at.session_state["tmc_current_ts"])
    assert ts_after_next > ts_after_jump

    # Step -30s returns to jump point
    at.button(key="replay_prev").click().run()
    assert not at.exception
    assert int(at.session_state["tmc_current_ts"]) == ts_after_jump

    # Toggle Play -> Pause
    at.button(key="replay_toggle").click().run()
    assert not at.exception
    assert at.session_state["tmc_is_playing"] is True
    at.button(key="replay_toggle").click().run()
    assert not at.exception
    assert at.session_state["tmc_is_playing"] is False

    # Switch Space-Time Heatmap metric to Occupancy (%)
    at.segmented_control(key="spacetime_metric").set_value("occupancy_pct").run()
    assert not at.exception


def test_export_report_assets_html_tables_and_manifest(tmp_path: Path) -> None:
    """CI-safe exporter test verifying HTML figures, Markdown/LaTeX tables, and manifest."""
    from scripts.export_report_assets import export_report_assets
    from scripts.run_pipeline_demo import main as run_demo

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    assets_dir = tmp_path / "report_assets"
    run_demo(processed_dir=processed_dir, output_dir=output_dir)

    manifest = export_report_assets(
        processed_dir=processed_dir,
        output_dir=output_dir,
        assets_dir=assets_dir,
        formats=("html",),
    )

    assert len(manifest["figures"]) >= 9
    assert (assets_dir / "asset_manifest.json").is_file()
    parsed = json.loads((assets_dir / "asset_manifest.json").read_text(encoding="utf-8"))
    assert parsed["primary_model"] == "cal_8"

    for tbl_stem in ("table01_aid_benchmark", "table02_segmented_behavior", "table03_vsl_kpi_summary"):
        md_file = assets_dir / f"{tbl_stem}.md"
        tex_file = assets_dir / f"{tbl_stem}.tex"
        assert md_file.is_file() and "|" in md_file.read_text(encoding="utf-8")
        tex_content = tex_file.read_text(encoding="utf-8")
        assert r"\toprule" in tex_content and r"\bottomrule" in tex_content


def test_export_report_assets_png_and_svg_via_kaleido(tmp_path: Path) -> None:
    """Verify real 300 DPI PNG and SVG vector export when kaleido/browser is available."""
    pytest.importorskip("kaleido")
    from scripts.export_report_assets import export_report_assets
    from scripts.run_pipeline_demo import main as run_demo

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    assets_dir = tmp_path / "report_assets_img"
    run_demo(processed_dir=processed_dir, output_dir=output_dir)

    try:
        manifest = export_report_assets(
            processed_dir=processed_dir,
            output_dir=output_dir,
            assets_dir=assets_dir,
            formats=("png", "svg"),
            width=900,
            height=480,
            scale=2.0,
        )
    except RuntimeError as exc:
        pytest.skip(f"Kaleido browser backend unavailable in this environment: {exc}")

    first_png = assets_dir / f"{manifest['figures'][0]['stem']}.png"
    first_svg = assets_dir / f"{manifest['figures'][0]['stem']}.svg"
    assert first_png.is_file() and first_png.read_bytes()[:4] == b"\x89PNG"
    assert first_svg.is_file() and "<svg" in first_svg.read_text(encoding="utf-8")


def test_corridor_profile_figure_bar_colors_dark_and_light() -> None:
    """D-02: Corridor profile bars use distinct dark vs light palette across occupancy thresholds."""
    from src.common.config import STATION_IDS, STATION_POSITIONS_M
    from src.tv5_eval_dashboard.charts import build_corridor_profile_figure

    occupancies = [5.0, 19.9, 20.0, 25.0, 29.9, 30.0, 45.0, 10.0, 22.0, 35.0, 15.0]
    snap_df = pd.DataFrame(
        [
            {
                "scenario_id": "vn_bad_high_acc2",
                "timestamp": 120,
                "station_id": sid,
                "position_m": STATION_POSITIONS_M[sid],
                "flow_vph": 3200.0,
                "speed_kmh": 85.0 - occ,
                "occupancy_pct": occ,
                "emergency_lane_flow_vph": 0.0,
                "is_noisy": 0,
            }
            for sid, occ in zip(STATION_IDS, occupancies, strict=True)
        ]
    )

    fig_dark = build_corridor_profile_figure(snap_df, ["P02"], theme="dark")
    fig_light = build_corridor_profile_figure(snap_df, ["P02"], theme="light")

    expected_dark = [
        "#EF4444" if occ >= 30.0 else "#F59E0B" if occ >= 20.0 else "#0EA5E9" for occ in occupancies
    ]
    expected_light = [
        "#DC2626" if occ >= 30.0 else "#D97706" if occ >= 20.0 else "#0284C7" for occ in occupancies
    ]

    assert list(fig_dark.data[0].marker.color) == expected_dark
    assert list(fig_light.data[0].marker.color) == expected_light


def test_report_table_formatting_preserves_ints_and_small_floats(tmp_path: Path) -> None:
    """D-05/D-06: Mixed-dtype tables keep ints un-upcasted, <1 floats precise, and PR_AUC in table01."""
    from scripts.export_report_assets import (
        _format_cell,
        dataframe_to_latex,
        dataframe_to_markdown,
        export_report_assets,
    )
    from scripts.run_pipeline_demo import main as run_demo

    assert _format_cell(0.999987) == "0.999987"
    assert _format_cell(0.00028) != "0"
    assert _format_cell(0.000028) == "0.000028"
    assert _format_cell(0.0) == "0"

    mixed_df = pd.DataFrame(
        [
            {
                "Thuật toán": "Cal #8",
                "TP": 90,
                "FP": 1,
                "MTTD_s": 30,
                "PI": 0.00028,
                "ROC_AUC": 0.999987,
                "PR_AUC": 0.9995,
            }
        ]
    )
    md_txt = dataframe_to_markdown(mixed_df)
    tex_txt = dataframe_to_latex(mixed_df, caption="Test", label="tab:test")

    assert "| 90 | 1 | 30 |" in md_txt
    assert "30.00" not in md_txt
    assert "0.999987" in md_txt
    assert "0.0003" in md_txt
    assert "90 & 1 & 30 &" in tex_txt
    assert "30.00" not in tex_txt
    assert "0.999987" in tex_txt

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    assets_dir = tmp_path / "assets"
    run_demo(processed_dir=processed_dir, output_dir=output_dir, duration_s=600)
    export_report_assets(
        processed_dir=processed_dir,
        output_dir=output_dir,
        assets_dir=assets_dir,
        formats=("html",),
    )

    table01_md = (assets_dir / "table01_aid_benchmark.md").read_text(encoding="utf-8")
    table01_tex = (assets_dir / "table01_aid_benchmark.tex").read_text(encoding="utf-8")
    assert "PR_AUC" in table01_md
    assert r"PR\_AUC" in table01_tex


def test_export_report_assets_batched_heights_and_error_wrapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-05/D-06: Batch export passes per-figure heights to write_images and wraps backend errors."""
    import scripts.export_report_assets as exporter
    from scripts.run_pipeline_demo import main as run_demo

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    assets_dir = tmp_path / "assets_batch"
    run_demo(processed_dir=processed_dir, output_dir=output_dir, duration_s=600)

    recorded_calls: list[dict[str, object]] = []

    def fake_write_images(*, fig, file, format, scale, width, height) -> None:
        recorded_calls.append(
            {
                "count": len(fig),
                "format": format,
                "scale": scale,
                "width": list(width),
                "height": list(height),
            }
        )
        for path in file:
            Path(path).write_bytes(b"\x89PNG\r\n\x1a\n")

    monkeypatch.setattr(exporter.pio, "write_images", fake_write_images)

    manifest = exporter.export_report_assets(
        processed_dir=processed_dir,
        output_dir=output_dir,
        assets_dir=assets_dir,
        formats=("png",),
        width=1000,
        height=500,
        scale=2.0,
        allow_html_fallback=False,
    )
    assert len(recorded_calls) == 1
    heights = recorded_calls[0]["height"]
    assert isinstance(heights, list)
    assert len(heights) == len(manifest["figures"])
    assert {500, 540, 600}.issubset(set(heights))

    def failing_write_images(**kwargs) -> None:
        del kwargs
        raise OSError("Simulated kaleido backend crash")

    monkeypatch.setattr(exporter.pio, "write_images", failing_write_images)
    with pytest.raises(RuntimeError, match="Failed to batch-export"):
        exporter.export_report_assets(
            processed_dir=processed_dir,
            output_dir=output_dir,
            assets_dir=tmp_path / "assets_fail",
            formats=("png",),
            allow_html_fallback=False,
        )


def test_streamlit_apptest_play_from_end_restarts_at_beginning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-08a/d: Clicking Play at the last timestamp with loop=False restarts replay at timestamps[0]."""
    pytest.importorskip("streamlit", minversion="1.68.0")
    from streamlit.testing.v1 import AppTest

    from scripts.run_pipeline_demo import main as run_demo

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    run_demo(processed_dir=processed_dir, output_dir=output_dir, duration_s=600)

    monkeypatch.setenv("ITS_PROCESSED_DIR", str(processed_dir))
    monkeypatch.setenv("ITS_OUTPUT_DIR", str(output_dir))

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception

    slider = at.select_slider(key="replay_ts_slider")
    options = [int(opt.split("= ")[1].split("s")[0]) for opt in slider.options]
    assert len(options) >= 2
    first_ts, last_ts = options[0], options[-1]

    slider.set_value(last_ts).run()
    assert not at.exception
    assert int(at.session_state["tmc_current_ts"]) == last_ts
    assert bool(at.session_state["replay_loop"]) is False
    assert bool(at.session_state["tmc_is_playing"]) is False

    at.button(key="replay_toggle").click().run()
    assert not at.exception
    assert at.session_state["tmc_is_playing"] is True
    assert int(at.session_state["tmc_current_ts"]) == first_ts
    assert int(at.session_state["replay_ts_slider"]) == first_ts
