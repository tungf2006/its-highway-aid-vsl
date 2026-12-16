"""Strict TDD test suite for Task 4: TV 5A Evaluation Metrics Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common.config import STATION_PAIRS, load_config
from src.common.mock_data import MockScenarioSpec, generate_mock_datasets
from src.common.schemas import (
    GROUND_TRUTH_COLUMNS,
    PREDICTION_COLUMNS,
    VSL_COMPARISON_COLUMNS,
)
from src.tv3_california.algorithms import (
    California8Detector,
    CaliforniaOriginalDetector,
)
from src.tv5_eval_dashboard.metrics import (
    _PI_DR_FLOOR,
    _PI_FAR_FLOOR,
    _PI_MTTD_FALLBACK_S,
    _PI_MTTD_FLOOR,
    compute_aid_metrics,
    compute_confusion_matrix,
    compute_roc_data,
    compute_segmented_aid_metrics,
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


_EXPECTED_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "model_name",
        "total_incidents",
        "detected_incidents",
        "false_alarms",
        "non_incident_intervals",
        "TP",
        "FP",
        "TN",
        "FN",
        "DR_pct",
        "FAR_pct",
        "MTTD_s",
        "PI",
        "ROC_AUC",
        "wave_false_alarms",
    }
)
_COUNT_METRIC_KEYS: tuple[str, ...] = (
    "total_incidents",
    "detected_incidents",
    "false_alarms",
    "non_incident_intervals",
    "TP",
    "FP",
    "TN",
    "FN",
    "wave_false_alarms",
)


def _assert_metrics_dict_equal(actual: dict[str, object], expected: dict[str, object]) -> None:
    assert set(actual.keys()) == set(expected.keys())
    for key, exp_val in expected.items():
        act_val = actual[key]
        if isinstance(exp_val, float):
            assert act_val == pytest.approx(exp_val)
        else:
            assert act_val == exp_val


def test_pi_floor_constants_and_aid_metrics_confusion_counts() -> None:
    """Verify preserved PI constants and interval-level TP/FP/TN/FN counts on compute_aid_metrics."""
    assert _PI_DR_FLOOR == pytest.approx(0.001)
    assert _PI_FAR_FLOOR == pytest.approx(0.01)
    assert _PI_MTTD_FLOOR == pytest.approx(15.0)
    assert _PI_MTTD_FALLBACK_S == pytest.approx(3600.0)

    gt_df = _build_synthetic_gt(
        scenario_id="scn_cm",
        incidents=[
            {
                "incident_id": "INC_CM1",
                "incident_type": "accident_2lanes",
                "pair_id": "P04",
                "start_t": 600,
                "end_t": 720,  # 5 intervals on P04
            }
        ],
        wave_pair_times={("P07", 570)},
    )
    pred_df = _build_predictions_from_gt(
        gt_df,
        confirmed_keys={
            ("scn_cm", 630, "P04"),  # TP
            ("scn_cm", 660, "P04"),  # TP
            ("scn_cm", 570, "P07"),  # FP (wave)
            ("scn_cm", 600, "P03"),  # FP (regular)
        },
        tentative_keys={("scn_cm", 600, "P04"), ("scn_cm", 690, "P05")},
        model_name="cal_8",
    )

    metrics = compute_aid_metrics(gt_df, pred_df)
    cm = compute_confusion_matrix(gt_df, pred_df)

    assert set(cm.keys()) == {"TP", "FP", "TN", "FN"}
    for key in ("TP", "FP", "TN", "FN"):
        assert isinstance(metrics[key], int) and not isinstance(metrics[key], bool)
        assert isinstance(cm[key], int) and not isinstance(cm[key], bool)
        assert metrics[key] == cm[key]

    pos_rows = int((gt_df["is_incident"] == 1).sum())
    non_inc_rows = int((gt_df["is_incident"] == 0).sum())
    assert cm == {"TP": 2, "FP": 2, "TN": non_inc_rows - 2, "FN": pos_rows - 2}
    assert metrics["FP"] == metrics["false_alarms"]
    assert metrics["FP"] + metrics["TN"] == metrics["non_incident_intervals"]
    assert metrics["TP"] + metrics["FN"] == pos_rows
    assert metrics["TP"] + metrics["FP"] + metrics["TN"] + metrics["FN"] == len(gt_df)


def test_compute_confusion_matrix_edge_cases_and_multi_scenario_sums() -> None:
    """Confusion matrix edge cases: zero alerts, single-class GT, tentative alarms, and sums."""
    gt_a = _build_synthetic_gt(
        scenario_id="scn_a",
        timestamps=[570, 600, 630, 660],
        incidents=[
            {
                "incident_id": "INC_A",
                "incident_type": "accident_2lanes",
                "pair_id": "P02",
                "start_t": 600,
                "end_t": 660,  # 3 positive intervals
            }
        ],
        wave_pair_times={("P05", 570), ("P05", 600)},
    )
    gt_b = _build_synthetic_gt(
        scenario_id="scn_b",
        timestamps=[570, 600, 630, 660],
        incidents=[
            {
                "incident_id": "INC_B",
                "incident_type": "breakdown_1lane",
                "pair_id": "P06",
                "start_t": 600,
                "end_t": 630,  # 2 positive intervals
            }
        ],
    )

    # 1. Zero alerts -> TP=0, FP=0, TN=non_inc, FN=pos
    zero_pred_a = _build_predictions_from_gt(gt_a, confirmed_keys=set(), model_name="cal_7")
    assert compute_confusion_matrix(gt_a, zero_pred_a) == {
        "TP": 0,
        "FP": 0,
        "TN": len(gt_a) - 3,
        "FN": 3,
    }

    # 2. Single-class ground truth (all is_incident == 0)
    gt_clean = _build_synthetic_gt(scenario_id="scn_clean", timestamps=[570, 600, 630], incidents=[])
    pred_clean_zero = _build_predictions_from_gt(gt_clean, confirmed_keys=set(), model_name="cal_7")
    pred_clean_fa = _build_predictions_from_gt(
        gt_clean,
        confirmed_keys={("scn_clean", 600, "P01"), ("scn_clean", 630, "P04")},
        tentative_keys={("scn_clean", 570, "P01")},
        model_name="cal_7",
    )
    assert compute_confusion_matrix(gt_clean, pred_clean_zero) == {
        "TP": 0,
        "FP": 0,
        "TN": len(gt_clean),
        "FN": 0,
    }
    assert compute_confusion_matrix(gt_clean, pred_clean_fa) == {
        "TP": 0,
        "FP": 2,
        "TN": len(gt_clean) - 2,
        "FN": 0,
    }

    # 3. Tentative (alarm_state=1) vs Confirmed (alarm_state=2) + compression-wave rows
    pred_a = _build_predictions_from_gt(
        gt_a,
        confirmed_keys={
            ("scn_a", 630, "P02"),  # TP
            ("scn_a", 570, "P05"),  # FP on wave row
        },
        tentative_keys={
            ("scn_a", 600, "P02"),  # incident row, tentative -> FN
            ("scn_a", 600, "P05"),  # wave non-incident row, tentative -> TN
            ("scn_a", 630, "P08"),  # non-incident row, tentative -> TN
        },
        model_name="cal_8",
    )
    cm_a = compute_confusion_matrix(gt_a, pred_a)
    assert cm_a == {"TP": 1, "FP": 1, "TN": len(gt_a) - 4, "FN": 2}

    # 4. Multi-scenario sums equal elementwise sum of per-scenario confusion matrices
    pred_b = _build_predictions_from_gt(
        gt_b,
        confirmed_keys={("scn_b", 600, "P06"), ("scn_b", 630, "P06"), ("scn_b", 570, "P01")},
        model_name="cal_8",
    )
    cm_b = compute_confusion_matrix(gt_b, pred_b)
    assert cm_b == {"TP": 2, "FP": 1, "TN": len(gt_b) - 3, "FN": 0}

    gt_both = pd.concat([gt_a, gt_b], ignore_index=True)
    pred_both = pd.concat([pred_a, pred_b], ignore_index=True)
    cm_both = compute_confusion_matrix(gt_both, pred_both)
    metrics_both = compute_aid_metrics(gt_both, pred_both)
    for key in ("TP", "FP", "TN", "FN"):
        assert cm_both[key] == cm_a[key] + cm_b[key]
        assert metrics_both[key] == cm_both[key]


@pytest.mark.parametrize(
    "detector_cls",
    [CaliforniaOriginalDetector, California8Detector],
)
def test_compute_segmented_aid_metrics_all_mock_scenarios_with_real_detectors(
    detector_cls: type[CaliforniaOriginalDetector] | type[California8Detector],
) -> None:
    """Segmented breakdowns across all 3 mock scenarios using real California detectors."""
    sensor_df, gt_df, _vsl_df = generate_mock_datasets(duration_s=3600, seed=42)
    assert set(gt_df["scenario_id"].unique()) == {
        "vn_standard_medium_acc2",
        "vn_bad_high_acc2",
        "vn_bad_low_brk1",
    }

    pred_df = detector_cls().detect_batch(sensor_df)
    expected_overall = compute_aid_metrics(gt_df, pred_df)

    seg = compute_segmented_aid_metrics(gt_df, pred_df)
    seg_with_sensor = compute_segmented_aid_metrics(gt_df, pred_df, sensor_df=sensor_df)

    assert set(seg.keys()) == {
        "model_name",
        "overall",
        "by_scenario_group",
        "by_incident_type",
        "by_flow_level",
    }
    assert seg["model_name"] == expected_overall["model_name"]
    _assert_metrics_dict_equal(seg["overall"], expected_overall)
    _assert_metrics_dict_equal(seg_with_sensor["overall"], expected_overall)

    assert list(seg["by_scenario_group"].keys()) == ["vn_standard", "vn_bad"]
    assert list(seg["by_incident_type"].keys()) == ["breakdown_1lane", "accident_2lanes"]
    assert list(seg["by_flow_level"].keys()) == ["low", "medium", "high"]

    for breakdown_name in ("by_scenario_group", "by_incident_type", "by_flow_level"):
        breakdown = seg[breakdown_name]
        assert list(seg_with_sensor[breakdown_name].keys()) == list(breakdown.keys())
        for seg_key, seg_metrics in breakdown.items():
            assert set(seg_metrics.keys()) == _EXPECTED_METRIC_KEYS
            assert seg_metrics["non_incident_intervals"] > 0
            assert (
                seg_metrics["TP"] + seg_metrics["FP"] + seg_metrics["TN"] + seg_metrics["FN"]
                > 0
            )
            _assert_metrics_dict_equal(seg_with_sensor[breakdown_name][seg_key], seg_metrics)

        for count_key in _COUNT_METRIC_KEYS:
            assert sum(m[count_key] for m in breakdown.values()) == expected_overall[count_key]

    # Direct single-scenario consistency checks
    std_gt = gt_df[gt_df["scenario_id"] == "vn_standard_medium_acc2"].copy()
    std_pred = pred_df[pred_df["scenario_id"] == "vn_standard_medium_acc2"].copy()
    _assert_metrics_dict_equal(
        seg["by_scenario_group"]["vn_standard"],
        compute_aid_metrics(std_gt, std_pred),
    )
    _assert_metrics_dict_equal(
        seg["by_flow_level"]["medium"],
        compute_aid_metrics(std_gt, std_pred),
    )

    low_gt = gt_df[gt_df["scenario_id"] == "vn_bad_low_brk1"].copy()
    low_pred = pred_df[pred_df["scenario_id"] == "vn_bad_low_brk1"].copy()
    _assert_metrics_dict_equal(
        seg["by_incident_type"]["breakdown_1lane"],
        compute_aid_metrics(low_gt, low_pred),
    )
    _assert_metrics_dict_equal(
        seg["by_flow_level"]["low"],
        compute_aid_metrics(low_gt, low_pred),
    )


def test_compute_segmented_aid_metrics_sensor_flow_fallback_and_synthetic_incident_cases() -> None:
    """Test sensor_df flow-level fallback and multi-incident / zero-incident segmentation."""
    custom_scenarios = [
        MockScenarioSpec(
            scenario_id="vn_standard_case_a",
            behavior="vn_standard",
            demand_level="low",
            base_flow_vph=1800.0,
            base_speed_kmh=96.0,
            base_occ_pct=9.0,
            incident_id="INC_C1",
            incident_type="breakdown_1lane",
            incident_pair_id="P02",
            incident_start_t=900,
            incident_end_t=1500,
        ),
        MockScenarioSpec(
            scenario_id="vn_bad_case_b",
            behavior="vn_bad",
            demand_level="medium",
            base_flow_vph=3600.0,
            base_speed_kmh=92.0,
            base_occ_pct=13.5,
            incident_id="INC_C2",
            incident_type="accident_2lanes",
            incident_pair_id="P04",
            incident_start_t=900,
            incident_end_t=1500,
        ),
        MockScenarioSpec(
            scenario_id="vn_bad_case_c",
            behavior="vn_bad",
            demand_level="high",
            base_flow_vph=5200.0,
            base_speed_kmh=84.0,
            base_occ_pct=16.5,
            incident_id="INC_C3",
            incident_type="accident_2lanes",
            incident_pair_id="P05",
            incident_start_t=900,
            incident_end_t=1500,
            has_compression_wave=True,
        ),
    ]
    sensor_df, gt_df, _vsl_df = generate_mock_datasets(
        duration_s=2100,
        seed=7,
        scenarios=custom_scenarios,
    )
    pred_df = California8Detector().detect_batch(sensor_df)

    # Without sensor_df, scenario_ids lacking low/medium/high tokens map to "unknown"
    seg_without_sensor = compute_segmented_aid_metrics(gt_df, pred_df)
    assert list(seg_without_sensor["by_flow_level"].keys()) == ["unknown"]
    assert seg_without_sensor["by_flow_level"]["unknown"]["total_incidents"] == 3

    # With sensor_df, mean flow_vph (~1800 / 3600 / 5200) classifies into low / medium / high
    seg_with_sensor = compute_segmented_aid_metrics(gt_df, pred_df, sensor_df=sensor_df)
    assert list(seg_with_sensor["by_flow_level"].keys()) == ["low", "medium", "high"]
    assert seg_with_sensor["by_flow_level"]["low"]["total_incidents"] == 1
    assert seg_with_sensor["by_flow_level"]["medium"]["total_incidents"] == 1
    assert seg_with_sensor["by_flow_level"]["high"]["total_incidents"] == 1
    assert seg_with_sensor["by_incident_type"]["breakdown_1lane"]["total_incidents"] == 1
    assert seg_with_sensor["by_incident_type"]["accident_2lanes"]["total_incidents"] == 2

    # Multi-incident within a single scenario pairs each type with background non-incident rows
    gt_multi = _build_synthetic_gt(
        scenario_id="custom_multi_scn",
        timestamps=[570, 600, 630, 660, 690],
        incidents=[
            {
                "incident_id": "INC_M1",
                "incident_type": "breakdown_1lane",
                "pair_id": "P01",
                "start_t": 600,
                "end_t": 630,
            },
            {
                "incident_id": "INC_M2",
                "incident_type": "accident_2lanes",
                "pair_id": "P07",
                "start_t": 630,
                "end_t": 690,
            },
        ],
    )
    pred_multi = _build_predictions_from_gt(
        gt_multi,
        confirmed_keys={
            ("custom_multi_scn", 600, "P01"),
            ("custom_multi_scn", 660, "P07"),
            ("custom_multi_scn", 570, "P03"),  # shared background FA
        },
        model_name="cal_8",
    )
    seg_multi = compute_segmented_aid_metrics(gt_multi, pred_multi)
    assert list(seg_multi["by_scenario_group"].keys()) == ["unknown"]
    assert list(seg_multi["by_incident_type"].keys()) == ["breakdown_1lane", "accident_2lanes"]
    expected_bg = int((gt_multi["is_incident"] == 0).sum())
    for itype in ("breakdown_1lane", "accident_2lanes"):
        assert seg_multi["by_incident_type"][itype]["total_incidents"] == 1
        assert seg_multi["by_incident_type"][itype]["detected_incidents"] == 1
        assert seg_multi["by_incident_type"][itype]["non_incident_intervals"] == expected_bg
        assert seg_multi["by_incident_type"][itype]["FP"] == 1

    # Zero-incident scenarios: suffix fallback ("acc2") vs excluded ("scn_clean")
    gt_zero_acc2 = _build_synthetic_gt(
        scenario_id="vn_standard_low_acc2",
        timestamps=[570, 600],
        incidents=[],
    )
    pred_zero_acc2 = _build_predictions_from_gt(gt_zero_acc2, confirmed_keys=set(), model_name="cal_8")
    seg_zero_acc2 = compute_segmented_aid_metrics(gt_zero_acc2, pred_zero_acc2)
    assert list(seg_zero_acc2["by_incident_type"].keys()) == ["accident_2lanes"]
    assert seg_zero_acc2["by_incident_type"]["accident_2lanes"]["total_incidents"] == 0

    gt_zero_none = _build_synthetic_gt(scenario_id="scn_clean", timestamps=[570, 600], incidents=[])
    pred_zero_none = _build_predictions_from_gt(gt_zero_none, confirmed_keys=set(), model_name="cal_8")
    seg_zero_none = compute_segmented_aid_metrics(gt_zero_none, pred_zero_none)
    assert seg_zero_none["by_incident_type"] == {}


def test_metrics_strict_schema_and_alignment_validation_errors() -> None:
    """Data Contract / schema validation errors raise ValueError across all metrics entrypoints."""
    sensor_df, gt_df, _vsl_df = generate_mock_datasets(duration_s=600, seed=42)
    pred_df = California8Detector().detect_batch(sensor_df)

    # 1. Empty DataFrames
    for fn in (compute_aid_metrics, compute_confusion_matrix, compute_segmented_aid_metrics):
        with pytest.raises(ValueError, match="empty"):
            fn(gt_df.iloc[0:0].copy(), pred_df)
        with pytest.raises(ValueError, match="empty"):
            fn(gt_df, pred_df.iloc[0:0].copy())

    with pytest.raises(ValueError, match="empty"):
        compute_segmented_aid_metrics(gt_df, pred_df, sensor_df=sensor_df.iloc[0:0].copy())

    # 2. Invalid alarm_state / pred_incident / state-prediction invariant
    bad_alarm = pred_df.copy()
    bad_alarm.loc[0, "alarm_state"] = 3
    with pytest.raises(ValueError, match="alarm_state"):
        compute_confusion_matrix(gt_df, bad_alarm)

    bad_pred_inc = pred_df.copy()
    bad_pred_inc.loc[0, "pred_incident"] = 2
    with pytest.raises(ValueError, match="pred_incident"):
        compute_segmented_aid_metrics(gt_df, bad_pred_inc)

    bad_invariant = pred_df.copy()
    bad_invariant.loc[0, "alarm_state"] = 2
    bad_invariant.loc[0, "pred_incident"] = 0
    with pytest.raises(ValueError, match="invariant"):
        compute_aid_metrics(gt_df, bad_invariant)

    # 3. Unaligned gt_df / pred_df and multi-model pred_df
    unaligned_pred = pred_df.iloc[:-1].copy()
    with pytest.raises(ValueError, match="align"):
        compute_confusion_matrix(gt_df, unaligned_pred)
    with pytest.raises(ValueError, match="align"):
        compute_segmented_aid_metrics(gt_df, unaligned_pred)

    pred_two_models = pd.concat(
        [pred_df, CaliforniaOriginalDetector().detect_batch(sensor_df)],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="model_name"):
        compute_confusion_matrix(gt_df, pred_two_models)
    with pytest.raises(ValueError, match="model_name"):
        compute_segmented_aid_metrics(gt_df, pred_two_models)

    # 4. Invalid sensor_df and scenario_id mismatch between sensor_df and gt_df
    bad_sensor_flow = sensor_df.copy()
    bad_sensor_flow.loc[0, "flow_vph"] = -5.0
    with pytest.raises(ValueError, match="flow_vph"):
        compute_segmented_aid_metrics(gt_df, pred_df, sensor_df=bad_sensor_flow)

    sensor_missing_scn = sensor_df[sensor_df["scenario_id"] != "vn_bad_low_brk1"].copy()
    with pytest.raises(ValueError, match="scenario_id"):
        compute_segmented_aid_metrics(gt_df, pred_df, sensor_df=sensor_missing_scn)

    sensor_extra_scn = sensor_df.copy()
    extra_rows = sensor_df[sensor_df["scenario_id"] == "vn_bad_low_brk1"].copy()
    extra_rows["scenario_id"] = "vn_bad_extra_brk1"
    sensor_extra_scn = pd.concat([sensor_extra_scn, extra_rows], ignore_index=True)
    with pytest.raises(ValueError, match="scenario_id"):
        compute_segmented_aid_metrics(gt_df, pred_df, sensor_df=sensor_extra_scn)
