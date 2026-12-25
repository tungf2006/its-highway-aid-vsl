"""Comprehensive TDD tests for Tier 2 scientific & ITS upgrades (2A–2E)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.config import PROJECT_ROOT, STATION_IDS

APP_PATH: Path = PROJECT_ROOT / "src" / "tv5_eval_dashboard" / "app.py"


def _make_mini_gt_and_preds() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic small GT + 2 prediction tables for exact unit tests."""
    rows_gt = []
    rows_a = []
    rows_b = []
    timestamps = [30, 60, 90, 120, 150, 180, 210, 240]
    pairs = [("P00", "S00", "S01"), ("P01", "S01", "S02")]
    for ts in timestamps:
        for pid, up_s, dn_s in pairs:
            is_inc = 1 if (pid == "P00" and 90 <= ts <= 180) else 0
            is_wave = 1 if (pid == "P01" and ts == 120) else 0
            rows_gt.append(
                {
                    "scenario_id": "vn_bad_high_acc2",
                    "timestamp": ts,
                    "pair_id": pid,
                    "upstream_station": up_s,
                    "downstream_station": dn_s,
                    "is_incident": is_inc,
                    "incident_id": "inc_1" if is_inc else "none",
                    "incident_type": "accident_2lanes" if is_inc else "none",
                    "incident_start_t": 90 if is_inc else 0,
                    "incident_end_t": 180 if is_inc else 0,
                    "is_compression_wave": is_wave,
                }
            )
            # Model A: detects incident at t=120 (MTTD=30s), zero false alarms
            pred_a = 1 if (pid == "P00" and 120 <= ts <= 180) else 0
            score_a = 0.85 if pred_a else (0.15 if is_inc else 0.05)
            rows_a.append(
                {
                    "scenario_id": "vn_bad_high_acc2",
                    "timestamp": ts,
                    "pair_id": pid,
                    "model_name": "cal_8",
                    "alarm_state": 2 if pred_a else 0,
                    "pred_incident": pred_a,
                    "score": score_a,
                }
            )
            # Model B: detects incident at t=150 (MTTD=60s), false alarm on wave P01 t=120
            pred_b = 1 if ((pid == "P00" and 150 <= ts <= 180) or (pid == "P01" and ts == 120)) else 0
            score_b = 0.80 if pred_b else 0.12
            rows_b.append(
                {
                    "scenario_id": "vn_bad_high_acc2",
                    "timestamp": ts,
                    "pair_id": pid,
                    "model_name": "mlp",
                    "alarm_state": 2 if pred_b else 0,
                    "pred_incident": pred_b,
                    "score": score_b,
                }
            )
    return pd.DataFrame(rows_gt), pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def test_pr_auc_and_detection_delays() -> None:
    """2B: compute_aid_metrics includes PR_AUC, compute_pr_data & delays match exact math."""
    from src.tv5_eval_dashboard.metrics import (
        compute_aid_metrics,
        compute_incident_detection_delays,
        compute_pr_data,
    )

    gt_df, pred_a, pred_b = _make_mini_gt_and_preds()
    m_a = compute_aid_metrics(gt_df, pred_a)
    assert "PR_AUC" in m_a
    assert m_a["PR_AUC"] is not None
    assert 0.99 <= m_a["PR_AUC"] <= 1.0

    recall, precision, ap, prev = compute_pr_data(gt_df, pred_b)
    assert len(recall) == len(precision)
    assert 0.0 <= ap <= 1.0
    assert prev == pytest.approx(4 / 16)

    delays_a = compute_incident_detection_delays(gt_df, pred_a)
    assert len(delays_a) == 1
    assert bool(delays_a["detected"].iloc[0]) is True
    assert float(delays_a["mttd_s"].iloc[0]) == 30.0

    delays_b = compute_incident_detection_delays(gt_df, pred_b)
    assert float(delays_b["mttd_s"].iloc[0]) == 60.0


def test_bootstrap_ci_and_mcnemar_exact_and_chi2() -> None:
    """2A: Bootstrap CI bounds & determinism; McNemar exact binomial, chi2-cc, and tie."""
    from src.tv5_eval_dashboard.metrics import (
        compute_aid_bootstrap_ci,
        compute_mcnemar_test,
        compute_pairwise_mcnemar_matrix,
    )

    gt_df, pred_a, pred_b = _make_mini_gt_and_preds()
    ci_1 = compute_aid_bootstrap_ci(gt_df, pred_a, n_bootstrap=100, random_state=7)
    ci_2 = compute_aid_bootstrap_ci(gt_df, pred_a, n_bootstrap=100, random_state=7)
    assert ci_1 == ci_2
    assert ci_1["DR_pct"]["ci_low"] <= ci_1["DR_pct"]["point"] <= ci_1["DR_pct"]["ci_high"]
    assert ci_1["FAR_pct"]["ci_low"] <= ci_1["FAR_pct"]["point"] <= ci_1["FAR_pct"]["ci_high"]
    assert ci_1["PI"]["ci_low"] <= ci_1["PI"]["ci_high"]

    # Zero-incident edge case
    gt_empty = gt_df.copy()
    gt_empty["is_incident"] = 0
    gt_empty["incident_id"] = "none"
    gt_empty["incident_type"] = "none"
    gt_empty["incident_start_t"] = 0
    gt_empty["incident_end_t"] = 0
    ci_zero = compute_aid_bootstrap_ci(gt_empty, pred_a, n_bootstrap=50, random_state=1)
    assert ci_zero["MTTD_s"]["point"] is None
    assert ci_zero["MTTD_s"]["ci_low"] is None

    # Exact binomial branch (discordant < 25)
    mc_small = compute_mcnemar_test(gt_df, pred_a, pred_b)
    assert mc_small["method"] == "exact_binomial"
    assert mc_small["discordant"] == 2
    assert mc_small["n10_a_only_right"] == 2
    assert mc_small["n01_b_only_right"] == 0
    assert mc_small["better_model"] == "cal_8"

    # Zero-discordant tie
    mc_tie = compute_mcnemar_test(gt_df, pred_a, pred_a)
    assert mc_tie["discordant"] == 0
    assert mc_tie["p_value"] == 1.0
    assert mc_tie["better_model"] == "tie"

    # Chi2 continuity-corrected branch (discordant >= 25)
    gt_big = pd.concat([gt_df.assign(scenario_id=f"s{i}") for i in range(15)], ignore_index=True)
    a_big = pd.concat([pred_a.assign(scenario_id=f"s{i}") for i in range(15)], ignore_index=True)
    b_big = pd.concat([pred_b.assign(scenario_id=f"s{i}") for i in range(15)], ignore_index=True)
    mc_big = compute_mcnemar_test(gt_big, a_big, b_big)
    assert mc_big["method"] == "chi2_continuity"
    assert mc_big["discordant"] == 30
    assert mc_big["significant"] is True

    pw = compute_pairwise_mcnemar_matrix(gt_df, {"cal_8": pred_a, "mlp": pred_b})
    assert len(pw) == 1
    assert pw["model_a"].iloc[0] == "cal_8"


def test_vsl_safety_metrics_compliant_and_violation() -> None:
    """2D-VSL: Verify spatial & temporal 20 km/h compliance and violation detection."""
    from src.tv5_eval_dashboard.metrics import compute_vsl_safety_metrics

    def _build_vsl(bad_jump: bool) -> pd.DataFrame:
        rows = []
        for enabled in (0, 1):
            for ts in (30, 60, 90):
                for idx, sid in enumerate(STATION_IDS):
                    if enabled == 0:
                        posted = 100.0
                        speed = 45.0 if idx == 4 else (95.0 if idx < 4 else 98.0)
                    else:
                        if bad_jump and ts == 60 and idx == 5:
                            posted = 60.0  # 40 km/h spatial & temporal jump!
                        elif idx in (3, 4):
                            posted = 80.0
                        else:
                            posted = 100.0
                        speed = 70.0 if idx == 4 else 88.0
                    rows.append(
                        {
                            "scenario_id": "vn_bad_high_acc2",
                            "vsl_enabled": enabled,
                            "timestamp": ts,
                            "station_id": sid,
                            "posted_speed_kmh": posted,
                            "mean_speed_kmh": speed,
                            "queue_length_m": 120.0 if enabled == 0 else 60.0,
                            "total_delay_veh_hr": float(ts) / 60.0,
                            "hard_braking_count": 3 if enabled == 0 else 1,
                        }
                    )
        return pd.DataFrame(rows)

    ok_stats = compute_vsl_safety_metrics(_build_vsl(bad_jump=False))
    assert ok_stats["spatial_step_violations"] == 0
    assert ok_stats["spatial_compliance_pct"] == 100.0
    assert ok_stats["temporal_step_violations"] == 0
    assert ok_stats["temporal_compliance_pct"] == 100.0
    assert ok_stats["speed_std_reduction_pct"] > 0.0

    bad_stats = compute_vsl_safety_metrics(_build_vsl(bad_jump=True))
    assert bad_stats["spatial_step_violations"] >= 1
    assert bad_stats["temporal_step_violations"] >= 1
    assert bad_stats["max_spatial_gantry_jump_kmh"] == pytest.approx(40.0)


def test_what_if_california_and_ml_threshold() -> None:
    """2C: What-If Lab evaluates California thresholds and causal ML threshold shifting."""
    from src.common.mock_data import generate_mock_datasets
    from src.tv5_eval_dashboard.what_if import (
        evaluate_california_what_if,
        evaluate_ml_threshold_what_if,
    )

    sensor_df, gt_df, _vsl_df = generate_mock_datasets(duration_s=600, interval_s=30, seed=42)
    low_t = evaluate_california_what_if(
        sensor_df, gt_df, model_name="cal_8", t1=4.0, t2=0.15, t3=30.0, persistence_steps=1
    )
    high_t = evaluate_california_what_if(
        sensor_df, gt_df, model_name="cal_8", t1=22.0, t2=0.70, t3=15.0, persistence_steps=3
    )
    assert low_t["cm"]["TP"] + low_t["cm"]["FP"] >= high_t["cm"]["TP"] + high_t["cm"]["FP"]
    assert 0.0 <= low_t["operating_point"]["fpr"] <= 1.0
    assert 0.0 <= low_t["operating_point"]["tpr"] <= 1.0

    base_pred = low_t["pred_df"].copy()
    base_pred["model_name"] = "mlp"
    ml_low = evaluate_ml_threshold_what_if(gt_df, base_pred, prob_threshold=0.10, persistence_steps=1)
    ml_high = evaluate_ml_threshold_what_if(gt_df, base_pred, prob_threshold=0.90, persistence_steps=3)
    assert ml_low["cm"]["TP"] + ml_low["cm"]["FP"] >= ml_high["cm"]["TP"] + ml_high["cm"]["FP"]


def test_xai_feature_importance_rf_and_mlp() -> None:
    """2D-XAI: Returns all 15 features with Vietnam shoulder feature flagged."""
    from src.common.mock_data import generate_mock_datasets
    from src.tv5_eval_dashboard.xai import compute_ml_feature_importance

    sensor_df, gt_df, _vsl_df = generate_mock_datasets(duration_s=600, interval_s=30, seed=42)
    for model_type in ("rf", "mlp"):
        fi_df = compute_ml_feature_importance(
            sensor_df, gt_df, model_type=model_type, n_repeats=2, random_state=42
        )
        assert len(fi_df) == 15
        assert int(fi_df["is_vn_specific"].sum()) == 1
        assert fi_df.loc[fi_df["is_vn_specific"], "feature"].iloc[0] == "emg_flow_up"
        assert np.isclose(fi_df["importance_pct"].sum(), 100.0, atol=1e-4)
        assert list(fi_df["rank"]) == list(range(1, 16))


def test_alarm_console_and_parallel_comparison_and_charts() -> None:
    """2E + 2B/2D charts render cleanly in both dark and light themes."""
    from src.tv5_eval_dashboard.alarm_console import (
        build_alarm_event_log,
        build_parallel_model_comparison_timeline,
    )
    from src.tv5_eval_dashboard.charts import (
        build_feature_importance_figure,
        build_mttd_distribution_figure,
        build_parallel_model_timeline_figure,
        build_pr_figure,
        build_roc_figure,
        build_vsl_safety_smoothness_figure,
    )

    gt_df, pred_a, pred_b = _make_mini_gt_and_preds()
    # Synthetic sensor snapshot covering S00..S10
    s_rows = []
    for ts in sorted(gt_df["timestamp"].unique()):
        for idx, sid in enumerate(STATION_IDS):
            s_rows.append(
                {
                    "scenario_id": "vn_bad_high_acc2",
                    "timestamp": int(ts),
                    "station_id": sid,
                    "position_m": 500.0 + idx * 500.0,
                    "flow_vph": 3600.0,
                    "speed_kmh": 85.0,
                    "occupancy_pct": 18.0,
                    "emergency_lane_flow_vph": 120.0 if (sid == "S00" and ts == 120) else 0.0,
                    "is_noisy": 0,
                }
            )
    scn_sensor = pd.DataFrame(s_rows)
    timeline = {
        int(ts): {sid: (60.0 if (sid == "S00" and ts == 120) else 100.0) for sid in STATION_IDS}
        for ts in sorted(gt_df["timestamp"].unique())
    }
    log_df = build_alarm_event_log(scn_sensor, gt_df, pred_a, timeline, model_label="Cal #8")
    assert not log_df.empty
    assert "ALARM_CONFIRMED" in set(log_df["event_type"])
    assert "VSL_DROP" in set(log_df["event_type"])
    assert "EMERGENCY_LANE_VIOLATION" in set(log_df["event_type"])
    assert "WAVE_SUPPRESSED" in set(log_df["event_type"])

    tl = build_parallel_model_comparison_timeline(gt_df, pred_a, pred_b, label_a="Cal #8", label_b="MLP")
    assert len(tl) == gt_df["timestamp"].nunique()
    assert "BOTH_ALARM" in set(tl["agreement"])

    # Verify all new charts build cleanly on dark & light themes
    op = {"fpr": 0.05, "tpr": 0.9, "precision": 0.85, "recall": 0.9, "label": "Test Op"}
    preds = {"cal_8": pred_a, "mlp": pred_b}
    for th in ("dark", "light"):
        assert len(build_roc_figure(gt_df, preds, operating_point=op, theme=th).data) >= 3
        assert len(build_pr_figure(gt_df, preds, operating_point=op, theme=th).data) >= 3
        assert len(build_mttd_distribution_figure(gt_df, preds, theme=th).data) >= 1
        assert (
            len(
                build_parallel_model_timeline_figure(
                    gt_df, pred_a, pred_b, label_a="Cal #8", label_b="MLP", current_ts=120, theme=th
                ).data
            )
            >= 2
        )

    # Minimal dummy FI & VSL figures
    fi_dummy = pd.DataFrame(
        [
            {
                "rank": 1,
                "feature": "emg_flow_up",
                "label_vi": "Làn KC VN",
                "category": "vietnam_specific",
                "is_vn_specific": True,
                "importance_mean": 0.4,
                "importance_std": 0.05,
                "importance_pct": 100.0,
                "model_type": "rf",
            }
        ]
    )
    assert len(build_feature_importance_figure(fi_dummy, model_label="RF", theme="light").data) == 1

    vsl_rows = []
    for enabled in (0, 1):
        for ts in (30, 60):
            for idx, sid in enumerate(STATION_IDS):
                vsl_rows.append(
                    {
                        "scenario_id": "s1",
                        "vsl_enabled": enabled,
                        "timestamp": ts,
                        "station_id": sid,
                        "posted_speed_kmh": 100.0,
                        "mean_speed_kmh": 80.0 - (idx % 3) * 10.0,
                        "queue_length_m": 50.0,
                        "total_delay_veh_hr": 1.0,
                        "hard_braking_count": 1,
                    }
                )
    assert len(build_vsl_safety_smoothness_figure(pd.DataFrame(vsl_rows), theme="dark").data) >= 4


def test_tier2_dashboard_invariants_apptest(tmp_path: Path, monkeypatch) -> None:
    """AppTest: Tier 2 integrates cleanly keeping EXACTLY 4 tabs, 7 metrics, zero errors."""
    pytest.importorskip("streamlit", minversion="1.68.0")
    from streamlit.testing.v1 import AppTest

    from scripts.run_pipeline_demo import main as run_demo

    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "outputs"
    run_demo(processed_dir=processed_dir, output_dir=output_dir)

    tv5_sources = "\n".join(p.read_text(encoding="utf-8") for p in sorted(APP_PATH.parent.rglob("*.py")))
    assert "use_container_width" not in tv5_sources

    monkeypatch.setenv("ITS_PROCESSED_DIR", str(processed_dir))
    monkeypatch.setenv("ITS_OUTPUT_DIR", str(output_dir))

    at = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert not at.exception, f"Unexpected Streamlit exceptions: {at.exception}"
    assert len(at.tabs) == 4
    assert len(at.metric) == 7
    assert len(at.tabs[0].metric) == 4
    assert len(at.tabs[2].metric) == 3


def test_build_segmented_dataframe_includes_pr_auc_matching_compute_aid_metrics() -> None:
    """D-04: build_segmented_dataframe exposes PR_AUC consistent with compute_aid_metrics."""
    from src.tv5_eval_dashboard.data_loader import build_segmented_dataframe
    from src.tv5_eval_dashboard.metrics import compute_aid_metrics

    gt_df, pred_a, pred_b = _make_mini_gt_and_preds()
    seg_df = build_segmented_dataframe(gt_df, {"cal_8": pred_a, "mlp": pred_b})

    assert "PR_AUC" in seg_df.columns
    beh_df = seg_df[(seg_df["dimension"] == "by_scenario_group") & (seg_df["segment"] == "vn_bad")]
    assert len(beh_df) == 2

    for model_name, pred_df in (("cal_8", pred_a), ("mlp", pred_b)):
        expected_pr_auc = compute_aid_metrics(gt_df, pred_df)["PR_AUC"]
        actual_pr_auc = float(beh_df.loc[beh_df["model_name"] == model_name, "PR_AUC"].iloc[0])
        assert actual_pr_auc == pytest.approx(expected_pr_auc)


def test_cached_ml_threshold_what_if_matches_direct_evaluation() -> None:
    """D-08b: get_cached_ml_threshold_what_if matches evaluate_ml_threshold_what_if."""
    from src.common.mock_data import generate_mock_datasets
    from src.tv5_eval_dashboard.data_loader import get_cached_ml_threshold_what_if
    from src.tv5_eval_dashboard.what_if import (
        evaluate_california_what_if,
        evaluate_ml_threshold_what_if,
    )

    sensor_df, gt_df, _vsl_df = generate_mock_datasets(duration_s=600, interval_s=30, seed=42)
    base_pred = evaluate_california_what_if(
        sensor_df, gt_df, model_name="cal_8", t1=4.0, t2=0.15, t3=30.0, persistence_steps=1
    )["pred_df"].copy()
    base_pred["model_name"] = "mlp"

    direct = evaluate_ml_threshold_what_if(gt_df, base_pred, prob_threshold=0.35, persistence_steps=2)
    cached = get_cached_ml_threshold_what_if(gt_df, base_pred, prob_threshold=0.35, persistence_steps=2)

    assert cached["cm"] == direct["cm"]
    assert cached["metrics"] == direct["metrics"]
    assert cached["operating_point"] == direct["operating_point"]
    assert cached["pred_df"].equals(direct["pred_df"])
