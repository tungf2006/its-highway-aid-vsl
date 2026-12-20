"""TDD tests for Sim-to-Real Virtual Loop extractor, model persistence, and evaluation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.run_sim_to_real_eval import run_sim_to_real_comparison
from src.common.mock_data import generate_mock_datasets
from src.common.schemas import SENSOR_COLUMNS, validate_predictions, validate_sensor_data
from src.tv2_sensor_pipeline.video_virtual_loop import (
    FrameDetection,
    VirtualLoopAggregator,
    VirtualLoopZone,
)
from src.tv3_california.algorithms import California7Detector, California8Detector
from src.tv4_ml_vsl.ml_models import MLIncidentDetector


def _build_synthetic_video_sensor_df() -> pd.DataFrame:
    """Create a 5-bucket (150s) CCTV virtual-loop dataset with congestion at buckets 2..4."""
    up_zone = VirtualLoopZone(station_id="S00", x1=0.1, y1=0.6, x2=0.8, y2=0.85)
    down_zone = VirtualLoopZone(station_id="S01", x1=0.2, y1=0.25, x2=0.75, y2=0.45)
    emg_zone = VirtualLoopZone(station_id="S00", x1=0.82, y1=0.6, x2=0.98, y2=0.85)

    agg = VirtualLoopAggregator(
        scenario_id="cctv_clip_01",
        upstream_zone=up_zone,
        downstream_zone=down_zone,
        emergency_zone=emg_zone,
        fps=1.0,  # 1 frame per second for fast deterministic testing
    )

    # 150 frames -> 5 buckets of 30s (timestamps 30, 60, 90, 120, 150)
    for sec in range(150):
        dets: list[FrameDetection] = []
        if sec < 60:
            # Normal free-flow (~10% occupancy): occasional vehicles in both S00 and S01
            if sec % 10 == 0:
                dets.append(FrameDetection(track_id=sec + 1, cx_norm=0.45, cy_norm=0.70, speed_kmh=95.0))
                dets.append(FrameDetection(track_id=sec + 1000, cx_norm=0.45, cy_norm=0.35, speed_kmh=96.0))
        else:
            # Incident between S00 and S01: S00 heavily occupied & slow, S01 nearly empty, 1 emergency violator
            dets.append(
                FrameDetection(track_id=2000 + (sec // 6), cx_norm=0.45, cy_norm=0.72, speed_kmh=18.0)
            )
            if sec % 15 == 0:
                dets.append(FrameDetection(track_id=5000 + sec, cx_norm=0.90, cy_norm=0.72, speed_kmh=40.0))
            if sec % 10 == 0:
                dets.append(FrameDetection(track_id=3000 + sec, cx_norm=0.45, cy_norm=0.35, speed_kmh=88.0))
        agg.update_frame(sec, dets)

    return agg.to_dataframe()


def test_virtual_loop_aggregator_matches_data_contract() -> None:
    df = _build_synthetic_video_sensor_df()
    assert list(df.columns) == SENSOR_COLUMNS
    validate_sensor_data(df)

    assert set(df["station_id"].unique()) == {"S00", "S01"}
    assert sorted(df["timestamp"].unique().tolist()) == [30, 60, 90, 120, 150]

    # Upstream S00 should show much higher occupancy during incident window (t >= 90)
    s00_inc = df[(df["station_id"] == "S00") & (df["timestamp"] >= 90)]
    s01_inc = df[(df["station_id"] == "S01") & (df["timestamp"] >= 90)]
    assert float(s00_inc["occupancy_pct"].mean()) > 80.0
    assert float(s01_inc["occupancy_pct"].mean()) < 20.0
    assert float(s00_inc["emergency_lane_flow_vph"].sum()) > 0.0


def test_california_threshold_save_and_load_roundtrip(tmp_path: Path) -> None:
    video_df = _build_synthetic_video_sensor_df()

    cal7 = California7Detector(t1=12.0, t2=0.35, t3=28.0, persistence_steps=2)
    cal7_path = cal7.save_thresholds(tmp_path / "cal7.json")
    cal7_loaded = California7Detector.load_thresholds(cal7_path)
    assert (cal7_loaded.t1, cal7_loaded.t2, cal7_loaded.t3, cal7_loaded.persistence_steps) == (
        12.0,
        0.35,
        28.0,
        2,
    )
    pd.testing.assert_frame_equal(cal7.detect_batch(video_df), cal7_loaded.detect_batch(video_df))

    cal8 = California8Detector(t1=11.0, t2=0.32, t3=25.0, t4=-0.25, t5=30.0, suppression_steps=6)
    cal8_path = cal8.save_thresholds(tmp_path / "cal8.json")
    cal8_loaded = California8Detector.load_thresholds(cal8_path)
    assert cal8_loaded.suppression_steps == 6
    pd.testing.assert_frame_equal(cal8.detect_batch(video_df), cal8_loaded.detect_batch(video_df))


def test_mlp_detector_save_and_load_roundtrip(tmp_path: Path) -> None:
    unfitted = MLIncidentDetector(model_type="mlp")
    with pytest.raises(RuntimeError, match="unfitted"):
        unfitted.save(tmp_path / "fail.joblib")

    sensor_df, gt_df, _vsl_df = generate_mock_datasets(duration_s=1800, seed=42)
    mlp = MLIncidentDetector(model_type="mlp", threshold=0.5, persistence_steps=2, random_state=42)
    mlp.fit(sensor_df, gt_df)

    model_path = mlp.save(tmp_path / "mlp_model.joblib")
    loaded_mlp = MLIncidentDetector.load(model_path)

    video_df = _build_synthetic_video_sensor_df()
    pred_orig = mlp.detect_batch(video_df)
    pred_loaded = loaded_mlp.detect_batch(video_df)
    validate_predictions(pred_loaded)
    pd.testing.assert_frame_equal(pred_orig, pred_loaded)


def test_sim_to_real_end_to_end_runner(tmp_path: Path) -> None:
    sensor_df, gt_df, _vsl_df = generate_mock_datasets(duration_s=1800, seed=42)
    video_df = _build_synthetic_video_sensor_df()

    cal8 = California8Detector()
    cal8_path = cal8.save_thresholds(tmp_path / "cal8_params.json")

    mlp = MLIncidentDetector(model_type="mlp", random_state=42).fit(sensor_df, gt_df)
    mlp_path = mlp.save(tmp_path / "mlp_model.joblib")

    out_dir = tmp_path / "sim_to_real_out"
    results = run_sim_to_real_comparison(
        video_sensor_df=video_df,
        cal8_detector=California8Detector.load_thresholds(cal8_path),
        mlp_detector=MLIncidentDetector.load(mlp_path),
        output_dir=out_dir,
    )

    assert (out_dir / "predictions_video_cal_8.csv").exists()
    assert (out_dir / "predictions_video_mlp.csv").exists()
    assert (out_dir / "advisory_vsl_video.csv").exists()

    # California #8 must detect the clear synthetic CCTV incident and trigger Advisory VSL < 100
    assert int(results["pred_cal8"]["pred_incident"].sum()) >= 1
    advisory = results["advisory_vsl"]
    cal8_vsl = advisory[advisory["model_name"] == "cal_8"]
    assert float(cal8_vsl["advisory_vsl_s00_kmh"].min()) < 100.0


def test_dashboard_tab4_sim_to_real_helpers() -> None:
    from src.tv5_eval_dashboard.app import (
        _build_demo_sim_to_real_bundle,
        _build_sim_to_real_timeline_figure,
        _render_advisory_vsl_cards_html,
    )

    video_df, pred_c8, pred_mlp, adv_df = _build_demo_sim_to_real_bundle()
    validate_sensor_data(video_df)
    validate_predictions(pred_c8)
    validate_predictions(pred_mlp)
    assert not adv_df.empty

    fig = _build_sim_to_real_timeline_figure(video_df, pred_c8, pred_mlp)
    assert len(fig.data) == 4

    html = _render_advisory_vsl_cards_html(60.0, 60.0, 3, 4)
    assert "CALIFORNIA #8" in html
    assert "MLP NEURAL NET" in html
    assert "60" in html


def test_virtual_loop_multilane_occupancy_and_partial_tail_bucket() -> None:
    """3-lane VirtualLoopZone averages occupancy across lanes and drops <20% trailing tail."""
    up_zone = VirtualLoopZone(station_id="S00", x1=0.1, y1=0.6, x2=0.7, y2=0.8, num_lanes=3)
    down_zone = VirtualLoopZone(station_id="S01", x1=0.2, y1=0.3, x2=0.8, y2=0.45, num_lanes=3)
    agg = VirtualLoopAggregator(
        scenario_id="cctv_3lane",
        upstream_zone=up_zone,
        downstream_zone=down_zone,
        fps=1.0,
    )
    # 30s full bucket + 2s trailing tail (<20% of 30 frames)
    for sec in range(32):
        # Single vehicle strictly in lane 0 of S00 -> 1/3 = 33.33% occupancy
        dets = [FrameDetection(track_id=10 + sec, cx_norm=0.15, cy_norm=0.70, speed_kmh=90.0)]
        agg.update_frame(sec, dets)

    df = agg.to_dataframe()
    validate_sensor_data(df)
    assert sorted(df["timestamp"].unique().tolist()) == [30]
    s00_occ = float(df[df["station_id"] == "S00"]["occupancy_pct"].iloc[0])
    assert s00_occ == pytest.approx(100.0 / 3.0, abs=0.5)


def test_dashboard_tab4_multi_clip_filtering_avoids_cartesian_explosion() -> None:
    """Tab 4 helper filters cleanly per clip scenario_id without duplicating merged rows."""
    from src.tv5_eval_dashboard.app import (
        _build_demo_sim_to_real_bundle,
        _build_sim_to_real_detail_table,
        _filter_sim_to_real_clip,
    )

    v1, c1, m1, a1 = _build_demo_sim_to_real_bundle()
    v2 = v1.copy()
    c2 = c1.copy()
    m2 = m1.copy()
    a2 = a1.copy()
    for frame in (v2, c2, m2, a2):
        frame["scenario_id"] = "demo_cctv_clip_02"

    v_all = pd.concat([v1, v2], ignore_index=True)
    c_all = pd.concat([c1, c2], ignore_index=True)
    m_all = pd.concat([m1, m2], ignore_index=True)
    a_all = pd.concat([a1, a2], ignore_index=True)

    vc, cc, mc, ac = _filter_sim_to_real_clip(v_all, c_all, m_all, a_all, "demo_cctv_clip_02")
    assert set(vc["scenario_id"].unique()) == {"demo_cctv_clip_02"}
    assert len(ac) == len(a2)
    tbl = _build_sim_to_real_detail_table(vc, cc, mc)
    assert len(tbl) == len(c2)


def test_virtual_loop_frame_stride_and_emergency_station_routing() -> None:
    """frame_stride scales expected frames/bucket and emergency_zone routes to its own station_id."""
    up_zone = VirtualLoopZone(station_id="S00", x1=0.1, y1=0.6, x2=0.7, y2=0.8, num_lanes=3)
    down_zone = VirtualLoopZone(station_id="S01", x1=0.2, y1=0.3, x2=0.8, y2=0.45, num_lanes=3)
    emg_zone = VirtualLoopZone(station_id="S01", x1=0.82, y1=0.3, x2=0.98, y2=0.45, num_lanes=1)

    agg = VirtualLoopAggregator(
        scenario_id="cctv_stride_test",
        upstream_zone=up_zone,
        downstream_zone=down_zone,
        emergency_zone=emg_zone,
        fps=30.0,
        frame_stride=6,  # 5 sampled FPS -> 150 frames per 30s bucket
    )

    for frame_idx in range(0, 1800, 6):
        dets = [
            FrameDetection(track_id=100 + (frame_idx // 300), cx_norm=0.35, cy_norm=0.70, speed_kmh=90.0),
            FrameDetection(track_id=500 + (frame_idx // 300), cx_norm=0.90, cy_norm=0.38, speed_kmh=45.0),
        ]
        agg.update_frame(frame_idx, dets)

    df = agg.to_dataframe()
    validate_sensor_data(df)
    # Must preserve BOTH 30s buckets without mistakenly dropping t=60
    assert sorted(df["timestamp"].unique().tolist()) == [30, 60]

    s00_emg = df[df["station_id"] == "S00"]["emergency_lane_flow_vph"].sum()
    s01_emg = df[df["station_id"] == "S01"]["emergency_lane_flow_vph"].sum()
    assert s00_emg == 0.0
    assert s01_emg > 0.0
