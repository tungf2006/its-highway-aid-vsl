"""Strict TDD test suite for Task 4: TV 5A Evaluation Metrics Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common.config import STATION_PAIRS, load_config
from src.common.schemas import (
    GROUND_TRUTH_COLUMNS,
    PREDICTION_COLUMNS,
    VSL_COMPARISON_COLUMNS,
)
from src.tv5_eval_dashboard.metrics import (
    compute_aid_metrics,
    compute_roc_data,
    compute_vsl_kpi_summary,
)


def _build_synthetic_gt(
    scenario_id: str = "scn_eval",
    timestamps: list[int] | None = None,
    incidents: list[dict[str, object]] | None = None,
    wave_pair_times: set[tuple[str, int]] | None = None,
) -> pd.DataFrame:
    if timestamps is None:
        timestamps = list(range(540, 960, 30))  # 540 .. 930 inclusive (14 ticks)
    incidents = incidents if incidents is not None else []
    wave_pair_times = wave_pair_times if wave_pair_times is not None else set()

    rows: list[dict[str, object]] = []
    for ts in timestamps:
        for pair_id, up_s, down_s in STATION_PAIRS:
            matched_inc = None
            for inc in incidents:
                if (
                    inc["pair_id"] == pair_id
                    and int(inc["start_t"]) <= ts <= int(inc["end_t"])
                ):
                    matched_inc = inc
                    break

            is_inc = 1 if matched_inc is not None else 0
            is_wave = 1 if (not is_inc and (pair_id, ts) in wave_pair_times) else 0
            rows.append(
                {
                    "scenario_id": scenario_id,
                    "timestamp": ts,
                    "pair_id": pair_id,
                    "upstream_station": up_s,
                    "downstream_station": down_s,
                    "is_incident": is_inc,
                    "incident_id": str(matched_inc["incident_id"]) if matched_inc else "",
                    "incident_type": str(matched_inc["incident_type"]) if matched_inc else "none",
                    "incident_start_t": int(matched_inc["start_t"]) if matched_inc else -1,
                    "incident_end_t": int(matched_inc["end_t"]) if matched_inc else -1,
                    "is_compression_wave": is_wave,
                }
            )
    return pd.DataFrame(rows, columns=GROUND_TRUTH_COLUMNS)


def _build_predictions_from_gt(
    gt_df: pd.DataFrame,
    confirmed_keys: set[tuple[str, int, str]],
    tentative_keys: set[tuple[str, int, str]] | None = None,
    score_overrides: dict[tuple[str, int, str], float] | None = None,
    model_name: str = "cal_8",
) -> pd.DataFrame:
    tentative_keys = tentative_keys if tentative_keys is not None else set()
    score_overrides = score_overrides if score_overrides is not None else {}

    rows: list[dict[str, object]] = []
    for rec in gt_df.itertuples(index=False):
        key = (str(rec.scenario_id), int(rec.timestamp), str(rec.pair_id))
        if key in confirmed_keys:
            alarm_state = 2
            pred_inc = 1
            default_score = 0.92
        elif key in tentative_keys:
            alarm_state = 1
            pred_inc = 0
            default_score = 0.55
        else:
            alarm_state = 0
            pred_inc = 0
            default_score = 0.08
        score = float(score_overrides.get(key, default_score))
        rows.append(
            {
                "scenario_id": str(rec.scenario_id),
                "timestamp": int(rec.timestamp),
                "pair_id": str(rec.pair_id),
                "model_name": model_name,
                "alarm_state": alarm_state,
                "pred_incident": pred_inc,
                "score": score,
            }
        )
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def _build_two_scenario_vsl_df() -> pd.DataFrame:
    """Two-scenario VSL comparison table where sum(per-scenario final delay) != max(delay)."""
    rows: list[dict[str, object]] = []
    # Exact expected totals:
    #   vsl_enabled=0:
    #     scn_1 final corridor delay = 10.0, scn_2 final corridor delay = 15.0 -> sum = 25.0
    #     hard_braking sum = (3+2 + 5+4) + (6+4 + 9+7) = 14 + 26 = 40
    #     max_queue_m = 500.0
    #   vsl_enabled=1:
    #     scn_1 final corridor delay = 8.0,  scn_2 final corridor delay = 12.0 -> sum = 20.0 (20% reduction)
    #     hard_braking sum = (2+1 + 3+2) + (4+2 + 6+4) = 8 + 16 = 24 (40% reduction)
    #     max_queue_m = 350.0 (30% reduction)
    specs = [
        # (scenario_id, vsl_enabled, ts, station_id, posted, mean_spd, queue_m, cum_delay, hb)
        ("scn_1", 0, 30, "S00", 100.0, 70.0, 200.0, 4.0, 3),
        ("scn_1", 0, 30, "S01", 100.0, 80.0, 120.0, 3.8, 2),
        ("scn_1", 0, 60, "S00", 100.0, 55.0, 380.0, 10.0, 5),
        ("scn_1", 0, 60, "S01", 100.0, 68.0, 220.0, 9.5, 4),
        ("scn_2", 0, 30, "S00", 100.0, 65.0, 280.0, 6.0, 6),
        ("scn_2", 0, 30, "S01", 100.0, 75.0, 180.0, 5.5, 4),
        ("scn_2", 0, 60, "S00", 100.0, 45.0, 500.0, 15.0, 9),
        ("scn_2", 0, 60, "S01", 100.0, 60.0, 310.0, 14.0, 7),
        ("scn_1", 1, 30, "S00", 80.0, 72.0, 140.0, 3.0, 2),
        ("scn_1", 1, 30, "S01", 80.0, 78.0, 90.0, 2.9, 1),
        ("scn_1", 1, 60, "S00", 60.0, 60.0, 260.0, 8.0, 3),
        ("scn_1", 1, 60, "S01", 80.0, 72.0, 160.0, 7.8, 2),
        ("scn_2", 1, 30, "S00", 80.0, 68.0, 190.0, 5.0, 4),
        ("scn_2", 1, 30, "S01", 80.0, 76.0, 120.0, 4.8, 2),
        ("scn_2", 1, 60, "S00", 60.0, 56.0, 350.0, 12.0, 6),
        ("scn_2", 1, 60, "S01", 80.0, 68.0, 210.0, 11.5, 4),
    ]
    for scn, vsl, ts, sid, posted, mean_spd, q_m, delay, hb in specs:
        rows.append(
            {
                "scenario_id": scn,
                "vsl_enabled": vsl,
                "timestamp": ts,
                "station_id": sid,
                "posted_speed_kmh": posted,
                "mean_speed_kmh": mean_spd,
                "queue_length_m": q_m,
                "total_delay_veh_hr": delay,
                "hard_braking_count": hb,
            }
        )
    return pd.DataFrame(rows, columns=VSL_COMPARISON_COLUMNS)


def test_compute_aid_metrics_exact_pair_dr_mttd_far_and_wave_fa() -> None:
    """Exact-pair DR/MTTD matching, interval-level FAR, wave_false_alarms, PI, and ROC_AUC."""
    gt_df = _build_synthetic_gt(
        scenario_id="scn_eval",
        incidents=[
            {
                "incident_id": "INC_001",
                "incident_type": "accident_2lanes",
                "pair_id": "P04",
                "start_t": 600,
                "end_t": 900,
            }
        ],
        wave_pair_times={("P07", 540), ("P07", 570), ("P07", 600)},
    )
    # 14 timestamps * 10 pairs = 140 rows; 11 incident rows on P04 (600..900), 129 non-incident rows.
    non_inc_count = int((gt_df["is_incident"] == 0).sum())
    assert non_inc_count == 129

    pi_weights = load_config()["evaluation"]["pi_weights"]
    n_w = float(pi_weights["n"])
    p_w = float(pi_weights["p"])
    q_w = float(pi_weights["q"])

    # Case 1: Alarm ONLY on upstream neighbor P03 -> MUST NOT count as detection on P04, MUST increment FAR.
    neighbor_only_pred = _build_predictions_from_gt(
        gt_df,
        confirmed_keys={("scn_eval", 660, "P03"), ("scn_eval", 690, "P03")},
        model_name="cal_orig",
    )
    neighbor_metrics = compute_aid_metrics(gt_df, neighbor_only_pred)

    expected_far_neighbor = (2 / non_inc_count) * 100.0
    expected_pi_neighbor = (
        (max((100.0 - 0.0) / 100.0, 0.001) ** n_w)
        * (max(expected_far_neighbor, 0.01) ** p_w)
        * (3600.0 ** q_w)
    )
    assert neighbor_metrics["DR_pct"] == pytest.approx(0.0)
    assert neighbor_metrics["MTTD_s"] is None
    assert neighbor_metrics["FAR_pct"] == pytest.approx(expected_far_neighbor)
    assert neighbor_metrics["wave_false_alarms"] == 0
    assert np.isfinite(neighbor_metrics["PI"])
    assert neighbor_metrics["PI"] == pytest.approx(expected_pi_neighbor)

    # Case 2: Alarm on exact P04 starting at t=660 (MTTD = 60s) + 1 wave FA on P07 + 1 non-wave FA on P03.
    score_overrides: dict[tuple[str, int, str], float] = {
        ("scn_eval", ts, "P04"): 0.85 for ts in range(600, 930, 30)
    }
    score_overrides[("scn_eval", 570, "P07")] = 0.60
    score_overrides[("scn_eval", 660, "P03")] = 0.65

    exact_pred = _build_predictions_from_gt(
        gt_df,
        confirmed_keys={
            ("scn_eval", 660, "P04"),
            ("scn_eval", 690, "P04"),
            ("scn_eval", 720, "P04"),
            ("scn_eval", 570, "P07"),  # compression-wave false alarm
            ("scn_eval", 660, "P03"),  # regular false alarm
        },
        score_overrides=score_overrides,
        model_name="cal_8",
    )
    exact_metrics = compute_aid_metrics(gt_df, exact_pred)

    expected_far_exact = (2 / non_inc_count) * 100.0
    expected_pi_exact = (
        (max((100.0 - 100.0) / 100.0, 0.001) ** n_w)
        * (max(expected_far_exact, 0.01) ** p_w)
        * (60.0 ** q_w)
    )
    assert exact_metrics["model_name"] == "cal_8"
    assert exact_metrics["DR_pct"] == pytest.approx(100.0)
    assert exact_metrics["MTTD_s"] == pytest.approx(60.0)
    assert exact_metrics["FAR_pct"] == pytest.approx(expected_far_exact)
    assert exact_metrics["wave_false_alarms"] == 1
    assert np.isfinite(exact_metrics["PI"])
    assert exact_metrics["PI"] == pytest.approx(expected_pi_exact)
    assert exact_metrics["ROC_AUC"] is not None
    assert 0.9 <= exact_metrics["ROC_AUC"] <= 1.0


def test_metrics_zero_detections_single_class_and_vsl_guards() -> None:
    """Review Focus #5: zero detections, single-class GT, alignment checks, ROC data, and VSL KPI guards."""
    gt_with_inc = _build_synthetic_gt(
        scenario_id="scn_guard",
        incidents=[
            {
                "incident_id": "INC_G1",
                "incident_type": "breakdown_1lane",
                "pair_id": "P02",
                "start_t": 600,
                "end_t": 780,
            }
        ],
    )
    pi_weights = load_config()["evaluation"]["pi_weights"]
    n_w = float(pi_weights["n"])
    p_w = float(pi_weights["p"])
    q_w = float(pi_weights["q"])

    # 1. Zero detections -> DR=0, MTTD=None, finite PI using 3600.0 floor
    zero_pred = _build_predictions_from_gt(gt_with_inc, confirmed_keys=set(), model_name="cal_7")
    zero_metrics = compute_aid_metrics(gt_with_inc, zero_pred)
    expected_zero_pi = (1.0 ** n_w) * (0.01 ** p_w) * (3600.0 ** q_w)
    assert zero_metrics["DR_pct"] == pytest.approx(0.0)
    assert zero_metrics["MTTD_s"] is None
    assert zero_metrics["FAR_pct"] == pytest.approx(0.0)
    assert np.isfinite(zero_metrics["PI"])
    assert zero_metrics["PI"] == pytest.approx(expected_zero_pi)

    # 2. Single-class GT (all is_incident == 0) -> ROC_AUC is None; compute_roc_data raises ValueError
    gt_no_inc = _build_synthetic_gt(scenario_id="scn_clean", incidents=[])
    pred_no_inc = _build_predictions_from_gt(gt_no_inc, confirmed_keys=set(), model_name="cal_7")
    clean_metrics = compute_aid_metrics(gt_no_inc, pred_no_inc)
    assert clean_metrics["ROC_AUC"] is None
    assert clean_metrics["DR_pct"] == pytest.approx(0.0)
    assert clean_metrics["MTTD_s"] is None
    assert np.isfinite(clean_metrics["PI"])
    with pytest.raises(ValueError, match="class"):
        compute_roc_data(gt_no_inc, pred_no_inc)

    # 3. Unaligned GT / predictions raises ValueError
    unaligned_pred = zero_pred.iloc[:-1].copy()
    with pytest.raises(ValueError, match="align"):
        compute_aid_metrics(gt_with_inc, unaligned_pred)
    with pytest.raises(ValueError, match="align"):
        compute_roc_data(gt_with_inc, unaligned_pred)

    # Multiple model_name values in a single pred_df also raises ValueError
    pred_two_models = pd.concat(
        [
            zero_pred,
            _build_predictions_from_gt(gt_with_inc, confirmed_keys=set(), model_name="cal_8"),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="model_name"):
        compute_aid_metrics(gt_with_inc, pred_two_models)

    # 4. compute_roc_data returns valid (fpr, tpr, auc_val) in [0.0, 1.0]
    scored_pred = _build_predictions_from_gt(
        gt_with_inc,
        confirmed_keys={("scn_guard", 630, "P02"), ("scn_guard", 660, "P02")},
        score_overrides={("scn_guard", ts, "P02"): 0.90 for ts in range(600, 810, 30)},
        model_name="rf",
    )
    fpr, tpr, auc_val = compute_roc_data(gt_with_inc, scored_pred)
    assert isinstance(fpr, np.ndarray)
    assert isinstance(tpr, np.ndarray)
    assert len(fpr) == len(tpr) and len(fpr) >= 2
    assert 0.0 <= auc_val <= 1.0
    assert auc_val == pytest.approx(compute_aid_metrics(gt_with_inc, scored_pred)["ROC_AUC"])

    # 5. compute_vsl_kpi_summary guards missing vsl_enabled=0 or vsl_enabled=1
    vsl_df = _build_two_scenario_vsl_df()
    with pytest.raises(ValueError, match="vsl_enabled"):
        compute_vsl_kpi_summary(vsl_df[vsl_df["vsl_enabled"] == 0].copy())
    with pytest.raises(ValueError, match="vsl_enabled"):
        compute_vsl_kpi_summary(vsl_df[vsl_df["vsl_enabled"] == 1].copy())

    # 6. Multi-scenario VSL KPI aggregation sums each scenario's final corridor cumulative delay
    vsl_kpi = compute_vsl_kpi_summary(vsl_df)
    assert vsl_kpi["delay_no_vsl_veh_hr"] == pytest.approx(25.0)
    assert vsl_kpi["delay_vsl_veh_hr"] == pytest.approx(20.0)
    assert vsl_kpi["delay_reduction_pct"] == pytest.approx(20.0)

    assert vsl_kpi["hard_braking_no_vsl"] == 40
    assert vsl_kpi["hard_braking_vsl"] == 24
    assert vsl_kpi["hard_braking_reduction_pct"] == pytest.approx(40.0)

    assert vsl_kpi["max_queue_no_vsl_m"] == pytest.approx(500.0)
    assert vsl_kpi["max_queue_vsl_m"] == pytest.approx(350.0)
    assert vsl_kpi["max_queue_reduction_pct"] == pytest.approx(30.0)

    assert vsl_kpi["delay_reduction_pct"] > 0.0
    assert vsl_kpi["hard_braking_reduction_pct"] > 0.0
    assert vsl_kpi["max_queue_reduction_pct"] > 0.0


def test_multi_incident_mttd_average_and_zero_delay_detection() -> None:
    """Multi-scenario incident DR/MTTD averaging and instant (0s) detection MTTD handling."""
    gt_a = _build_synthetic_gt(
        scenario_id="scn_a",
        timestamps=[570, 600, 630, 660, 690],
        incidents=[
            {
                "incident_id": "INC_A",
                "incident_type": "accident_2lanes",
                "pair_id": "P01",
                "start_t": 600,
                "end_t": 690,
            }
        ],
    )
    gt_b = _build_synthetic_gt(
        scenario_id="scn_b",
        timestamps=[570, 600, 630, 660, 690],
        incidents=[
            {
                "incident_id": "INC_B",
                "incident_type": "breakdown_1lane",
                "pair_id": "P06",
                "start_t": 600,
                "end_t": 690,
            }
        ],
    )
    gt_both = pd.concat([gt_a, gt_b], ignore_index=True)

    # Detect INC_A at t=600 (0s delay) and INC_B at t=660 (60s delay) -> DR=100%, MTTD=30s
    pred_both = _build_predictions_from_gt(
        gt_both,
        confirmed_keys={("scn_a", 600, "P01"), ("scn_b", 660, "P06")},
        model_name="mlp",
    )
    metrics_both = compute_aid_metrics(gt_both, pred_both)
    assert metrics_both["DR_pct"] == pytest.approx(100.0)
    assert metrics_both["MTTD_s"] == pytest.approx(30.0)

    # Detect ONLY INC_A immediately at t=600 (0s delay) -> DR=50%, MTTD=0.0s (NOT 3600.0 fallback!)
    # PI uses the 15.0s quantization floor so PI remains strictly positive instead of collapsing to 0.
    pred_instant = _build_predictions_from_gt(
        gt_both,
        confirmed_keys={("scn_a", 600, "P01")},
        model_name="mlp",
    )
    metrics_instant = compute_aid_metrics(gt_both, pred_instant)
    pi_weights = load_config()["evaluation"]["pi_weights"]
    n_w = float(pi_weights["n"])
    p_w = float(pi_weights["p"])
    q_w = float(pi_weights["q"])
    expected_instant_pi = (
        (max((100.0 - 50.0) / 100.0, 0.001) ** n_w)
        * (max(0.0, 0.01) ** p_w)
        * (15.0 ** q_w)
    )
    assert metrics_instant["DR_pct"] == pytest.approx(50.0)
    assert metrics_instant["MTTD_s"] == pytest.approx(0.0)
    assert metrics_instant["PI"] > 0.0
    assert metrics_instant["PI"] == pytest.approx(expected_instant_pi)

    # Spamming detector (MTTD=0s, high FAR) must rank strictly WORSE (higher PI) than clean detector (MTTD=30s, low FAR)
    spam_keys = {("scn_a", 600, "P01"), ("scn_b", 600, "P06")} | {
        ("scn_a", ts, "P03") for ts in [570, 600, 630, 660, 690]
    }
    pred_spam = _build_predictions_from_gt(gt_both, confirmed_keys=spam_keys, model_name="cal_orig")
    pred_clean = _build_predictions_from_gt(
        gt_both,
        confirmed_keys={("scn_a", 630, "P01"), ("scn_b", 630, "P06")},
        model_name="cal_8",
    )
    metrics_spam = compute_aid_metrics(gt_both, pred_spam)
    metrics_clean = compute_aid_metrics(gt_both, pred_clean)
    assert metrics_spam["MTTD_s"] == pytest.approx(0.0)
    assert metrics_clean["MTTD_s"] == pytest.approx(30.0)
    assert metrics_spam["PI"] > metrics_clean["PI"]
