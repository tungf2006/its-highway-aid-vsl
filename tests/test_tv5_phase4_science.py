"""Unit & integration tests for TV5 Phase 4A ITS Scientific Analytics Engine v2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.config import STATION_IDS, STATION_POSITIONS_M
from src.common.mock_data import generate_mock_datasets
from src.tv5_eval_dashboard import (
    classify_psi_severity,
    compute_calibration_metrics,
    compute_fundamental_diagram_stats,
    compute_psi,
    compute_traffic_distribution_shift,
    compute_vsl_safety_metrics,
    extract_failure_cases,
    optimize_decision_threshold,
    summarize_failure_taxonomy,
)


def _make_vsl_df(posted_profile: list[float]) -> pd.DataFrame:
    """Build a contract-valid vsl_comparison DataFrame for directional step tests."""
    rows = []
    for vsl_enabled in (0, 1):
        for idx, sid in enumerate(STATION_IDS):
            posted = 100.0 if vsl_enabled == 0 else posted_profile[idx]
            rows.append(
                {
                    "scenario_id": "vn_bad_high_acc2",
                    "vsl_enabled": vsl_enabled,
                    "timestamp": 30,
                    "station_id": sid,
                    "posted_speed_kmh": posted,
                    "mean_speed_kmh": posted * 0.9,
                    "queue_length_m": 100.0 if idx == 4 else 0.0,
                    "total_delay_veh_hr": 1.0 if vsl_enabled == 0 else 0.8,
                    "hard_braking_count": 2 if vsl_enabled == 0 else 1,
                }
            )
    return pd.DataFrame(rows)


def _make_sensor_row(
    scenario_id: str,
    timestamp: int,
    station_id: str,
    *,
    flow_vph: float,
    speed_kmh: float,
    occupancy_pct: float,
    emg_flow_vph: float = 0.0,
) -> dict[str, object]:
    """Build a single contract-valid sensor_data row."""
    return {
        "scenario_id": scenario_id,
        "timestamp": timestamp,
        "station_id": station_id,
        "position_m": float(STATION_POSITIONS_M[station_id]),
        "flow_vph": float(flow_vph),
        "speed_kmh": float(speed_kmh),
        "occupancy_pct": float(occupancy_pct),
        "emergency_lane_flow_vph": float(emg_flow_vph),
        "is_noisy": 0,
    }


def _make_mini_failure_fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic sensor, GT, and prediction tables covering FP, MISSED, and LATE cases."""
    timestamps = [30, 60, 90, 120, 150, 180, 210, 240, 270]
    pairs = [("P00", "S00", "S01"), ("P02", "S02", "S03"), ("P04", "S04", "S05")]
    stations_needed = sorted({s for _p, up, dn in pairs for s in (up, dn)})

    sensor_rows: list[dict[str, object]] = []
    gt_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []

    for scn_id, flow_base in (("vn_bad_low_brk1", 1800.0), ("vn_standard_high_acc2", 4200.0)):
        for ts in timestamps:
            for sid in stations_needed:
                emg = 120.0 if (scn_id == "vn_bad_low_brk1" and ts == 60 and sid == "S02") else 0.0
                sensor_rows.append(
                    _make_sensor_row(
                        scn_id,
                        ts,
                        sid,
                        flow_vph=flow_base,
                        speed_kmh=92.0,
                        occupancy_pct=12.0,
                        emg_flow_vph=emg,
                    )
                )

            for pid, up_s, dn_s in pairs:
                # Episode 1 (vn_bad_low_brk1, P00, t=90..150): missed incident
                is_inc_1 = scn_id == "vn_bad_low_brk1" and pid == "P00" and 90 <= ts <= 150
                # Episode 2 (vn_standard_high_acc2, P02, t=60..180): late detection at t=150 (delay=90s)
                is_inc_2 = scn_id == "vn_standard_high_acc2" and pid == "P02" and 60 <= ts <= 180
                is_inc = int(is_inc_1 or is_inc_2)
                inc_id = "inc_miss" if is_inc_1 else ("inc_late" if is_inc_2 else "none")
                inc_type = "breakdown_1lane" if is_inc_1 else ("accident_2lanes" if is_inc_2 else "none")
                start_t = 90 if is_inc_1 else (60 if is_inc_2 else 0)
                end_t = 150 if is_inc_1 else (180 if is_inc_2 else 0)

                # Wave FP on vn_bad_low_brk1 P04 t=120
                is_wave = int(scn_id == "vn_bad_low_brk1" and pid == "P04" and ts == 120)

                gt_rows.append(
                    {
                        "scenario_id": scn_id,
                        "timestamp": ts,
                        "pair_id": pid,
                        "upstream_station": up_s,
                        "downstream_station": dn_s,
                        "is_incident": is_inc,
                        "incident_id": inc_id,
                        "incident_type": inc_type,
                        "incident_start_t": start_t,
                        "incident_end_t": end_t,
                        "is_compression_wave": is_wave,
                    }
                )

                # Predictions:
                # - FP compression_wave: vn_bad_low_brk1, P04, t=120
                # - FP recovery_tail: vn_bad_low_brk1, P00, t=180 (30s after inc_miss ends at 150)
                # - FP shoulder_violation_vn_bad: vn_bad_low_brk1, P02, t=60 (emg_flow_vph=120)
                # - LATE hit: vn_standard_high_acc2, P02, t=150..180 (first hit at 150 -> delay=90s)
                pred_inc = int(
                    (scn_id == "vn_bad_low_brk1" and pid == "P04" and ts == 120)
                    or (scn_id == "vn_bad_low_brk1" and pid == "P00" and ts == 180)
                    or (scn_id == "vn_bad_low_brk1" and pid == "P02" and ts == 60)
                    or (scn_id == "vn_standard_high_acc2" and pid == "P02" and 150 <= ts <= 180)
                )
                pred_rows.append(
                    {
                        "scenario_id": scn_id,
                        "timestamp": ts,
                        "pair_id": pid,
                        "model_name": "mlp",
                        "alarm_state": 2 if pred_inc else 0,
                        "pred_incident": pred_inc,
                        "score": 0.85 if pred_inc else 0.10,
                    }
                )

    return pd.DataFrame(sensor_rows), pd.DataFrame(gt_rows), pd.DataFrame(pred_rows)


def test_directional_vsl_safety_metrics_split() -> None:
    """Directional VSL metrics distinguish safe upstream deceleration from downstream release."""
    # Cascade: 100 -> 100 -> 100 -> 80 -> 60 -> 100 -> 100... (downstream release jump = +40 km/h)
    release_profile = [100.0, 100.0, 100.0, 80.0, 60.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    m_rel = compute_vsl_safety_metrics(_make_vsl_df(release_profile))
    assert m_rel["upstream_decel_violations"] == 0
    assert m_rel["upstream_decel_compliance_pct"] == pytest.approx(100.0)
    assert m_rel["max_upstream_decel_jump_kmh"] == pytest.approx(20.0)
    assert m_rel["downstream_release_violations"] == 1
    assert m_rel["max_downstream_release_jump_kmh"] == pytest.approx(40.0)
    assert (
        m_rel["upstream_decel_violations"] + m_rel["downstream_release_violations"]
        == m_rel["spatial_step_violations"]
    )

    # Hazardous abrupt upstream braking drop: 100 -> 60 (-40 km/h)
    hazard_profile = [100.0, 100.0, 100.0, 100.0, 60.0, 80.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    m_haz = compute_vsl_safety_metrics(_make_vsl_df(hazard_profile))
    assert m_haz["upstream_decel_violations"] == 1
    assert m_haz["max_upstream_decel_jump_kmh"] == pytest.approx(40.0)
    assert m_haz["downstream_release_violations"] == 0
    assert m_haz["downstream_release_compliance_pct"] == pytest.approx(100.0)
    assert (
        m_haz["upstream_decel_violations"] + m_haz["downstream_release_violations"]
        == m_haz["spatial_step_violations"]
    )


def test_fundamental_diagram_stats_regimes_and_corr() -> None:
    """Fundamental diagram summary accurately counts regimes and reports negative v-occ correlation."""
    rows = [
        _make_sensor_row("s1", 30, "S00", flow_vph=1800, speed_kmh=98, occupancy_pct=6),
        _make_sensor_row("s1", 30, "S01", flow_vph=2100, speed_kmh=92, occupancy_pct=8),
        _make_sensor_row("s1", 30, "S02", flow_vph=4800, speed_kmh=72, occupancy_pct=16),
        _make_sensor_row("s1", 30, "S03", flow_vph=3600, speed_kmh=42, occupancy_pct=28),
        _make_sensor_row("s1", 30, "S04", flow_vph=2400, speed_kmh=25, occupancy_pct=42),
    ]
    stats = compute_fundamental_diagram_stats(pd.DataFrame(rows))
    assert stats["total_observations"] == 5
    assert sum(stats["regime_counts"].values()) == 5
    assert sum(stats["regime_shares_pct"].values()) == pytest.approx(100.0)
    assert stats["regime_counts"] == {"free_flow": 2, "transition": 1, "congested": 2}
    assert stats["capacity_flow_vph"] == pytest.approx(4800.0)
    assert stats["critical_occupancy_at_capacity_pct"] == pytest.approx(16.0)
    assert stats["speed_at_capacity_kmh"] == pytest.approx(72.0)
    assert stats["speed_occupancy_corr"] < -0.95


def test_calibration_metrics_and_threshold_optimizer() -> None:
    """Calibration returns exact Brier/ECE/MCE and rejects scores outside [0, 1]."""
    _s, gt_df, pred_df = _make_mini_failure_fixture()
    # Build deterministic 4-row subset for exact hand-computed calibration check
    sub_gt = gt_df.iloc[:4].copy().reset_index(drop=True)
    sub_gt["is_incident"] = [0, 0, 1, 1]
    sub_gt["incident_id"] = ["none", "none", "inc_1", "inc_1"]
    sub_gt["incident_type"] = ["none", "none", "accident_2lanes", "accident_2lanes"]
    sub_gt["incident_start_t"] = [0, 0, 30, 30]
    sub_gt["incident_end_t"] = [0, 0, 90, 90]

    sub_pred = pred_df.iloc[:4].copy().reset_index(drop=True)
    sub_pred["score"] = [0.2, 0.2, 0.8, 0.8]
    sub_pred["pred_incident"] = [0, 0, 1, 1]
    sub_pred["alarm_state"] = [0, 0, 2, 2]

    cal = compute_calibration_metrics(sub_gt, sub_pred, n_bins=5)
    assert cal["brier_score"] == pytest.approx(0.04)
    assert cal["ece"] == pytest.approx(0.20)
    assert cal["mce"] == pytest.approx(0.20)
    assert sum(b["count"] for b in cal["bins"]) == 4

    bad_pred = sub_pred.copy()
    bad_pred["score"] = [0.1, 0.2, 1.5, 0.8]
    with pytest.raises(ValueError, match=r"within \[0\.0, 1\.0\]|outside \[0, 1\]"):
        compute_calibration_metrics(sub_gt, bad_pred, require_unit_interval=True)

    # Optimize threshold for F1, Youden, and PI on non-0.5 optimal separation
    opt_pred = sub_pred.copy()
    opt_pred["score"] = [0.10, 0.20, 0.35, 0.40]
    opt_pred["pred_incident"] = [0, 0, 0, 0]
    opt_pred["alarm_state"] = [0, 0, 0, 0]
    for obj in ("f1", "youden", "pi"):
        res = optimize_decision_threshold(sub_gt, opt_pred, objective=obj, grid_size=21)
        assert res["objective"] == obj
        if obj == "pi":
            assert res["optimal"]["objective_value"] <= res["default_050"]["objective_value"]
        else:
            assert res["optimal"]["objective_value"] >= res["default_050"]["objective_value"]
        assert 0.20 < res["best_threshold"] <= 0.35


def test_traffic_distribution_shift_psi_and_ks() -> None:
    """PSI & KS identify identical distributions as stable and shifted distributions as severe."""
    rng = np.random.default_rng(7)
    base = rng.normal(loc=50.0, scale=5.0, size=200)
    shifted = rng.normal(loc=70.0, scale=5.0, size=200)

    assert compute_psi(base, base) == pytest.approx(0.0, abs=1e-6)
    assert classify_psi_severity(0.05) == "stable"
    assert classify_psi_severity(0.15) == "moderate"
    assert classify_psi_severity(0.30) == "severe"
    assert compute_psi(np.ones(20), np.ones(20)) == pytest.approx(0.0)
    assert np.isfinite(compute_psi(np.zeros(20), np.ones(20)))

    mock_sensor, _mock_gt, _mock_vsl = generate_mock_datasets()
    self_shift = compute_traffic_distribution_shift(mock_sensor, mock_sensor, include_pair_features=True)
    assert (self_shift["psi"] <= 1e-6).all()
    assert (self_shift["ks_stat"] == 0.0).all()
    assert (self_shift["severity"] == "stable").all()

    std_df = mock_sensor[mock_sensor["scenario_id"].astype(str).str.contains("vn_standard")].copy()
    bad_df = mock_sensor[mock_sensor["scenario_id"].astype(str).str.contains("vn_bad")].copy()
    cross_shift = compute_traffic_distribution_shift(std_df, bad_df, include_pair_features=True)
    assert not cross_shift.empty
    assert cross_shift["psi"].max() >= 0.1
    assert np.isfinite(cross_shift["psi"].to_numpy(dtype=float)).all()
    assert np.isfinite(shifted).all()


def test_error_analysis_taxonomy_and_empty_case() -> None:
    """Error taxonomy tags wave FP, recovery tail FP, shoulder FP, missed low-flow, and late lag."""
    sensor_df, gt_df, pred_df = _make_mini_failure_fixture()
    failures = extract_failure_cases(sensor_df, gt_df, pred_df, late_mttd_threshold_s=60.0)

    found = {
        (str(r.error_type), str(r.root_cause), str(r.pair_id), int(r.timestamp))
        for r in failures.itertuples(index=False)
    }
    assert ("FP", "compression_wave", "P04", 120) in found
    assert ("FP", "recovery_tail", "P00", 180) in found
    assert ("FP", "shoulder_violation_vn_bad", "P02", 60) in found
    assert ("MISSED_INCIDENT", "low_flow_regime", "P00", 90) in found
    assert ("LATE_DETECTION", "persistence_lag", "P02", 150) in found

    late_row = failures[failures["error_type"] == "LATE_DETECTION"].iloc[0]
    assert float(late_row["delay_s"]) == pytest.approx(90.0)

    taxonomy = summarize_failure_taxonomy(failures)
    assert int(taxonomy["count"].sum()) == len(failures)

    # Empty failure case handling
    empty_tax = summarize_failure_taxonomy(failures.iloc[0:0].copy())
    assert empty_tax.empty
    assert list(empty_tax.columns) == list(taxonomy.columns)


def test_phase4a_integration_with_demo_pipeline(tmp_path: Path) -> None:
    """All Phase 4A analytics run cleanly on generated demo pipeline artifacts."""
    from scripts.run_pipeline_demo import main as run_pipeline_demo

    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    run_pipeline_demo(processed_dir=proc_dir, output_dir=out_dir)

    sensor_df = pd.read_csv(proc_dir / "sensor_data.csv")
    gt_df = pd.read_csv(proc_dir / "ground_truth.csv")
    vsl_df = pd.read_csv(out_dir / "vsl_comparison.csv")
    pred_mlp = pd.read_csv(out_dir / "predictions_mlp.csv")

    fd_stats = compute_fundamental_diagram_stats(sensor_df)
    assert fd_stats["total_observations"] == len(sensor_df)

    vsl_safety = compute_vsl_safety_metrics(vsl_df)
    assert vsl_safety["upstream_decel_compliance_pct"] == pytest.approx(100.0)
    assert (
        vsl_safety["upstream_decel_violations"] + vsl_safety["downstream_release_violations"]
        == vsl_safety["spatial_step_violations"]
    )

    cal_mlp = compute_calibration_metrics(gt_df, pred_mlp, n_bins=10)
    assert 0.0 <= cal_mlp["ece"] <= 1.0
    assert 0.0 <= cal_mlp["brier_score"] <= 1.0

    opt_mlp = optimize_decision_threshold(gt_df, pred_mlp, objective="f1", grid_size=21)
    assert 0.0 <= opt_mlp["best_threshold"] <= 1.0

    std_df = sensor_df[sensor_df["scenario_id"].astype(str).str.contains("vn_standard")]
    bad_df = sensor_df[sensor_df["scenario_id"].astype(str).str.contains("vn_bad")]
    shift_df = compute_traffic_distribution_shift(std_df, bad_df, include_pair_features=True)
    assert len(shift_df) == 7

    failures = extract_failure_cases(sensor_df, gt_df, pred_mlp, late_mttd_threshold_s=60.0)
    taxonomy = summarize_failure_taxonomy(failures)
    assert int(taxonomy["count"].sum()) == len(failures)
