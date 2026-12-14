"""Strict TDD unit tests for TV 3 California AID family and PI-ranked Grid Search."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.common.mock_data import generate_mock_datasets
from src.common.schemas import validate_predictions
from src.tv3_california.algorithms import (
    California7Detector,
    California8Detector,
    CaliforniaOriginalDetector,
)
from src.tv3_california.grid_search import grid_search_california
from src.tv5_eval_dashboard.metrics import compute_aid_metrics


def _pair_snapshot(up_occ: float, down_occ: float) -> dict[str, dict[str, float]]:
    """Build a minimal 2-station snapshot for P00 = (S00, S01)."""
    return {
        "S00": {
            "position_m": 500.0,
            "flow_vph": 3000.0,
            "speed_kmh": 80.0,
            "occupancy_pct": float(up_occ),
            "emergency_lane_flow_vph": 0.0,
            "is_noisy": 0.0,
        },
        "S01": {
            "position_m": 1000.0,
            "flow_vph": 3000.0,
            "speed_kmh": 80.0,
            "occupancy_pct": float(down_occ),
            "emergency_lane_flow_vph": 0.0,
            "is_noisy": 0.0,
        },
    }


def _p00(preds: list[dict]) -> dict:
    matches = [p for p in preds if p["pair_id"] == "P00"]
    assert len(matches) == 1
    return matches[0]


def test_california_zero_occ_spike_rejection_and_wave_suppression() -> None:
    """Review Focus #2: zero-occ guards, 1-step spike rejection, cal_8 wave suppression & reset."""
    cal_orig = CaliforniaOriginalDetector()
    cal_7 = California7Detector()
    cal_8 = California8Detector(suppression_steps=4, persistence_steps=2)

    # 1. Zero-occupancy safety across all 3 detectors (no ZeroDivisionError, valid outputs)
    for det in (cal_orig, cal_7, cal_8):
        for step_idx in range(3):
            out = _p00(det.detect_step(30 * (step_idx + 1), _pair_snapshot(0.0, 0.0)))
            assert out["alarm_state"] == 0
            assert out["pred_incident"] == 0
            assert 0.0 <= float(out["score"]) <= 1.0

        # Asymmetric zero-occupancy edge cases must not raise or emit out-of-bounds scores
        out_zero_up = _p00(det.detect_step(120, _pair_snapshot(0.0, 20.0)))
        assert out_zero_up["alarm_state"] == 0
        assert out_zero_up["pred_incident"] == 0
        assert 0.0 <= float(out_zero_up["score"]) <= 1.0

        out_zero_down = _p00(det.detect_step(150, _pair_snapshot(20.0, 0.0)))
        assert 0.0 <= float(out_zero_down["score"]) <= 1.0

        det.reset()

    # 2. California Original state transitions (direct 0->2 on 3-test pass, 0->1 on T1&T2, hysteresis)
    cal_orig.reset()
    assert _p00(cal_orig.detect_step(30, _pair_snapshot(12.0, 12.0)))["alarm_state"] == 0
    assert _p00(cal_orig.detect_step(60, _pair_snapshot(12.0, 12.0)))["alarm_state"] == 0
    # T1 & T2 pass (OCCDF=15>=8, OCCRDF=15/27=0.55>=0.30), but DOCCTD=0 < T3(0.15) -> State 1
    out_orig_1 = _p00(cal_orig.detect_step(90, _pair_snapshot(27.0, 12.0)))
    assert out_orig_1["alarm_state"] == 1
    assert out_orig_1["pred_incident"] == 0
    # Next step still satisfies OCCRDF >= T2 and OCCDF >= 0.7*T1 -> State 2
    out_orig_2 = _p00(cal_orig.detect_step(120, _pair_snapshot(25.0, 12.0)))
    assert out_orig_2["alarm_state"] == 2
    assert out_orig_2["pred_incident"] == 1
    # Drops below 0.7 * T1 (=5.6): OCCDF=5.0 -> clears to State 0
    out_orig_clear = _p00(cal_orig.detect_step(150, _pair_snapshot(15.0, 10.0)))
    assert out_orig_clear["alarm_state"] == 0
    assert out_orig_clear["pred_incident"] == 0

    # Direct 0 -> 2 when all 3 tests pass (OCCDF>=8, OCCRDF>=0.30, DOCCTD>=0.15)
    cal_orig.reset()
    cal_orig.detect_step(30, _pair_snapshot(15.0, 15.0))
    cal_orig.detect_step(60, _pair_snapshot(15.0, 15.0))
    out_direct = _p00(cal_orig.detect_step(90, _pair_snapshot(30.0, 8.0)))
    assert out_direct["alarm_state"] == 2
    assert out_direct["pred_incident"] == 1

    # 3. Single-interval occupancy spike rejection on California #7
    cal_7.reset()
    assert _p00(cal_7.detect_step(30, _pair_snapshot(12.0, 12.0)))["alarm_state"] == 0
    # Single spike passes T1, T2, T3 -> tentative (state 1, pred_incident 0)
    spike_out = _p00(cal_7.detect_step(60, _pair_snapshot(35.0, 10.0)))
    assert spike_out["alarm_state"] == 1
    assert spike_out["pred_incident"] == 0
    # Next normal step immediately returns to 0 (no false confirmed alarm)
    post_spike_out = _p00(cal_7.detect_step(90, _pair_snapshot(12.0, 12.0)))
    assert post_spike_out["alarm_state"] == 0
    assert post_spike_out["pred_incident"] == 0

    # 4. Passing downstream compression wave triggers cal_8 suppression for suppression_steps
    #    WITHOUT infinitely resetting timer on subsequent wave steps
    cal_8.reset()
    assert _p00(cal_8.detect_step(30, _pair_snapshot(12.0, 12.0)))["alarm_state"] == 0
    assert _p00(cal_8.detect_step(60, _pair_snapshot(12.0, 12.0)))["alarm_state"] == 0

    # Step 1 of suppression (t=90): downstream wave arrives (OCC_down=30 >= T5=15, DOCCTD=-1.5 <= -T4)
    w1 = _p00(cal_8.detect_step(90, _pair_snapshot(12.0, 30.0)))
    assert w1["alarm_state"] == 0
    assert w1["pred_incident"] == 0

    # Step 2 of suppression (t=120): wave still at downstream -> timer decrements, does NOT reset
    w2 = _p00(cal_8.detect_step(120, _pair_snapshot(12.0, 30.0)))
    assert w2["alarm_state"] == 0
    assert w2["pred_incident"] == 0

    # Step 3 & 4 of suppression (t=150, 180): wave passes upstream (looks like incident) -> suppressed!
    w3 = _p00(cal_8.detect_step(150, _pair_snapshot(32.0, 12.0)))
    assert w3["alarm_state"] == 0
    assert w3["pred_incident"] == 0

    w4 = _p00(cal_8.detect_step(180, _pair_snapshot(32.0, 12.0)))
    assert w4["alarm_state"] == 0
    assert w4["pred_incident"] == 0

    # Suppression window (4 steps: t=90,120,150,180) has now expired!
    # If t=120 had erroneously reset the timer, t=210 would still be suppressed (state 0).
    # Sustained real incident must now transition 0 -> 1 -> 2 and clear to 0 once OCCRDF < T2.
    inc1 = _p00(cal_8.detect_step(210, _pair_snapshot(35.0, 10.0)))
    assert inc1["alarm_state"] == 1
    assert inc1["pred_incident"] == 0

    inc2 = _p00(cal_8.detect_step(240, _pair_snapshot(36.0, 9.0)))
    assert inc2["alarm_state"] == 2
    assert inc2["pred_incident"] == 1

    # Confirmed hysteresis holds while OCCRDF >= T2 and OCCDF >= 0.6 * T1
    inc_hold = _p00(cal_8.detect_step(270, _pair_snapshot(20.0, 12.0)))
    assert inc_hold["alarm_state"] == 2
    assert inc_hold["pred_incident"] == 1

    # Clearance once OCCRDF < T2
    cleared = _p00(cal_8.detect_step(300, _pair_snapshot(13.0, 12.0)))
    assert cleared["alarm_state"] == 0
    assert cleared["pred_incident"] == 0

    # Medium-density real incident (OCC_down drops 25 -> 12 while OCC_up surges to 36)
    # MUST NOT be falsely suppressed as a compression wave; transitions 0 -> 1 -> 2.
    cal_8_real = California8Detector(suppression_steps=4, persistence_steps=2)
    cal_8_real.detect_step(30, _pair_snapshot(25.0, 25.0))
    cal_8_real.detect_step(60, _pair_snapshot(25.0, 25.0))
    real_t1 = _p00(cal_8_real.detect_step(90, _pair_snapshot(36.0, 12.0)))
    assert real_t1["alarm_state"] == 1
    assert real_t1["pred_incident"] == 0
    real_t2 = _p00(cal_8_real.detect_step(120, _pair_snapshot(38.0, 10.0)))
    assert real_t2["alarm_state"] == 2
    assert real_t2["pred_incident"] == 1

    # 5. reset() cleanly wipes internal history, states, and suppression timers
    cal_8.detect_step(330, _pair_snapshot(12.0, 35.0))  # activate suppression timer
    cal_8.reset()
    # Immediately after reset, no leftover suppression timer blocks a fresh incident
    r1 = _p00(cal_8.detect_step(30, _pair_snapshot(35.0, 10.0)))
    assert r1["alarm_state"] == 1
    assert r1["pred_incident"] == 0
    r2 = _p00(cal_8.detect_step(60, _pair_snapshot(35.0, 10.0)))
    assert r2["alarm_state"] == 2
    assert r2["pred_incident"] == 1

    # Verify reset() also clears cal_orig & cal_7 states cleanly
    cal_7.detect_step(30, _pair_snapshot(35.0, 10.0))  # tentative state 1
    cal_7.reset()
    # After reset, first incident tick must be state 1 (not 2 from stale tentative count)
    assert _p00(cal_7.detect_step(30, _pair_snapshot(35.0, 10.0)))["alarm_state"] == 1

    cal_orig.detect_step(30, _pair_snapshot(30.0, 12.0))  # state 1
    cal_orig.reset()
    # After reset, history is empty -> DOCCTD == 0 < T3, so single T1&T2 tick gives state 1 (not 2)
    assert _p00(cal_orig.detect_step(30, _pair_snapshot(30.0, 12.0)))["alarm_state"] == 1


def test_california_family_on_mock_datasets_wave_reduction() -> None:
    """All 3 California detectors pass schema checks, achieve high DR/ROC-AUC, and cal_8 cuts wave FA."""
    sensor_df, gt_df, _vsl_df = generate_mock_datasets(duration_s=3600, seed=42)

    detectors = [
        CaliforniaOriginalDetector(),
        California7Detector(),
        California8Detector(),
    ]
    metrics_by_name: dict[str, dict] = {}

    for det in detectors:
        pred_df = det.detect_batch(sensor_df)
        validate_predictions(pred_df)
        metrics = compute_aid_metrics(gt_df, pred_df)
        metrics_by_name[det.name] = metrics

        assert metrics["DR_pct"] >= 66.0, f"{det.name} DR too low: {metrics}"
        assert metrics["ROC_AUC"] is not None
        assert metrics["ROC_AUC"] > 0.85, f"{det.name} ROC_AUC too low: {metrics}"

    assert (
        metrics_by_name["cal_8"]["wave_false_alarms"]
        < metrics_by_name["cal_orig"]["wave_false_alarms"]
    ), (
        f"Expected cal_8 wave_false_alarms ({metrics_by_name['cal_8']['wave_false_alarms']}) "
        f"< cal_orig ({metrics_by_name['cal_orig']['wave_false_alarms']})"
    )


def test_grid_search_california_ranks_by_pi_and_far_pct() -> None:
    """Grid search returns exact columns sorted ascending by (PI, FAR_pct, MTTD_s) and validates variant."""
    sensor_df, gt_df, _vsl_df = generate_mock_datasets(duration_s=3600, seed=42)

    result_df = grid_search_california(
        sensor_df,
        gt_df,
        variant="cal_8",
        t1_grid=[8.0, 10.0],
        t2_grid=[0.25, 0.30],
        t3_grid=[22.0],
    )

    expected_cols = [
        "variant",
        "T1",
        "T2",
        "T3",
        "DR_pct",
        "FAR_pct",
        "MTTD_s",
        "PI",
        "ROC_AUC",
        "wave_false_alarms",
    ]
    assert list(result_df.columns) == expected_cols
    assert len(result_df) == 4
    assert (result_df["variant"] == "cal_8").all()

    # Verify ascending sort order on (PI, FAR_pct, MTTD_s with None/NaN treated as +inf)
    sort_keys = [
        (
            float(row.PI),
            float(row.FAR_pct),
            math.inf if pd.isna(row.MTTD_s) else float(row.MTTD_s),
        )
        for row in result_df.itertuples(index=False)
    ]
    assert sort_keys == sorted(sort_keys)

    # Edge case: impossible threshold producing MTTD_s=None must still sort cleanly without error
    no_detect_df = grid_search_california(
        sensor_df,
        gt_df,
        variant="cal_8",
        t1_grid=[10.0, 99.0],
        t2_grid=[0.30],
        t3_grid=[25.0],
    )
    assert len(no_detect_df) == 2
    assert pd.isna(no_detect_df.iloc[-1]["MTTD_s"])
    assert float(no_detect_df.iloc[0]["PI"]) <= float(no_detect_df.iloc[-1]["PI"])

    # Unknown variant raises ValueError
    with pytest.raises(ValueError, match="variant"):
        grid_search_california(sensor_df, gt_df, variant="cal_unknown")
