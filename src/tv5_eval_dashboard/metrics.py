"""ITS AID and VSL evaluation metrics engine (TV 5A — Spec §5.6.1)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.common.config import SAMPLING_INTERVAL_S, STATION_IDS, load_config
from src.common.schemas import (
    validate_ground_truth,
    validate_predictions,
    validate_sensor_data,
    validate_vsl_comparison,
)

_PI_DR_FLOOR: float = 0.001
_PI_FAR_FLOOR: float = 0.01
_PI_MTTD_FLOOR: float = float(SAMPLING_INTERVAL_S) / 2.0
_PI_MTTD_FALLBACK_S: float = 3600.0

_SCENARIO_GROUP_ORDER: tuple[str, ...] = ("vn_standard", "vn_bad", "unknown")
_INCIDENT_TYPE_ORDER: tuple[str, ...] = ("breakdown_1lane", "accident_2lanes")
_FLOW_LEVEL_ORDER: tuple[str, ...] = ("low", "medium", "high", "unknown")


def _align_gt_and_pred(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and strictly align ground truth and single-model predictions on composite keys."""
    validate_ground_truth(gt_df)
    validate_predictions(pred_df)

    model_names = pred_df["model_name"].astype(str).unique()
    if len(model_names) != 1:
        raise ValueError(
            f"predictions must contain exactly one model_name for evaluation; got {sorted(model_names.tolist())}"
        )

    merge_keys = ["scenario_id", "timestamp", "pair_id"]
    merged = gt_df.merge(
        pred_df,
        on=merge_keys,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if (merged["_merge"] != "both").any():
        left_only = int((merged["_merge"] == "left_only").sum())
        right_only = int((merged["_merge"] == "right_only").sum())
        raise ValueError(
            "Ground truth and predictions are not aligned on (scenario_id, timestamp, pair_id): "
            f"gt_only={left_only}, pred_only={right_only}"
        )

    return (
        merged.drop(columns=["_merge"])
        .sort_values(["scenario_id", "pair_id", "timestamp"], kind="mergesort")
        .reset_index(drop=True)
    )


def _compute_confusion_matrix_counts(merged: pd.DataFrame) -> dict[str, int]:
    """Compute interval-pair level confusion matrix counts from aligned GT and predictions."""
    is_inc = merged["is_incident"] == 1
    pred_inc = merged["pred_incident"] == 1
    return {
        "TP": int((is_inc & pred_inc).sum()),
        "FP": int((~is_inc & pred_inc).sum()),
        "TN": int((~is_inc & ~pred_inc).sum()),
        "FN": int((is_inc & ~pred_inc).sum()),
    }


def _compute_aid_metrics_from_aligned(
    merged: pd.DataFrame,
    model_name: str,
    pi_weights: dict[str, Any],
) -> dict[str, Any]:
    """Compute AID metrics and confusion matrix counts from pre-aligned GT & prediction rows."""
    n_w = float(pi_weights["n"])
    p_w = float(pi_weights["p"])
    q_w = float(pi_weights["q"])

    # Incident-level DR & MTTD (exact (scenario_id, incident_id, pair_id) match within [start_t, end_t])
    inc_df = merged[merged["is_incident"] == 1]
    total_incidents = 0
    detected_incidents = 0
    detection_delays: list[float] = []

    if not inc_df.empty:
        for _key, grp in inc_df.groupby(["scenario_id", "incident_id", "pair_id"], sort=True):
            total_incidents += 1
            start_t = int(grp["incident_start_t"].iloc[0])
            end_t = int(grp["incident_end_t"].iloc[0])
            hits = grp[
                (grp["timestamp"] >= start_t) & (grp["timestamp"] <= end_t) & (grp["pred_incident"] == 1)
            ]
            if not hits.empty:
                detected_incidents += 1
                first_alarm_t = int(hits["timestamp"].min())
                detection_delays.append(float(first_alarm_t - start_t))

    dr_pct = (detected_incidents / total_incidents) * 100.0 if total_incidents > 0 else 0.0
    mttd_s: float | None = float(np.mean(detection_delays)) if detection_delays else None

    # Interval-pair confusion matrix & FAR across all non-incident rows
    cm = _compute_confusion_matrix_counts(merged)
    non_inc_intervals = cm["FP"] + cm["TN"]
    false_alarms = cm["FP"]
    far_pct = (false_alarms / non_inc_intervals) * 100.0 if non_inc_intervals > 0 else 0.0

    # Performance Index (lower is better; floor zero terms to avoid PI collapsing to 0)
    dr_term = max((100.0 - dr_pct) / 100.0, _PI_DR_FLOOR) ** n_w
    far_term = max(far_pct, _PI_FAR_FLOOR) ** p_w
    mttd_for_pi = _PI_MTTD_FALLBACK_S if mttd_s is None else max(float(mttd_s), _PI_MTTD_FLOOR)
    pi_val = float(dr_term * far_term * (mttd_for_pi**q_w))

    # ROC-AUC & PR-AUC (None when ground truth is single-class)
    y_true = merged["is_incident"].to_numpy(dtype=int)
    y_score = merged["score"].to_numpy(dtype=float)
    has_two_classes = len(np.unique(y_true)) >= 2
    roc_auc: float | None = float(roc_auc_score(y_true, y_score)) if has_two_classes else None
    pr_auc: float | None = float(average_precision_score(y_true, y_score)) if has_two_classes else None

    # Compression-wave false alarms (non-incident wave rows with confirmed alarm)
    wave_false_alarms = int(
        (
            (merged["is_compression_wave"] == 1)
            & (merged["is_incident"] == 0)
            & (merged["pred_incident"] == 1)
        ).sum()
    )

    return {
        "model_name": model_name,
        "total_incidents": total_incidents,
        "detected_incidents": detected_incidents,
        "false_alarms": false_alarms,
        "non_incident_intervals": non_inc_intervals,
        "TP": cm["TP"],
        "FP": cm["FP"],
        "TN": cm["TN"],
        "FN": cm["FN"],
        "DR_pct": float(dr_pct),
        "FAR_pct": float(far_pct),
        "MTTD_s": mttd_s,
        "PI": pi_val,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "wave_false_alarms": wave_false_alarms,
    }


def compute_confusion_matrix(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, int]:
    """Compute interval-pair level confusion matrix counts (TP, FP, TN, FN)."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    return _compute_confusion_matrix_counts(merged)


def compute_aid_metrics(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact-pair incident-level DR/MTTD, interval FAR, CM, PI, ROC-AUC, and wave FA."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    model_name = str(merged["model_name"].iloc[0])
    pi_weights = load_config()["evaluation"]["pi_weights"]
    return _compute_aid_metrics_from_aligned(merged, model_name=model_name, pi_weights=pi_weights)


def _classify_scenario_group(scenario_id: str) -> str:
    """Classify scenario_id into vn_standard, vn_bad, or unknown."""
    if scenario_id == "vn_standard" or scenario_id.startswith("vn_standard_"):
        return "vn_standard"
    if scenario_id == "vn_bad" or scenario_id.startswith("vn_bad_"):
        return "vn_bad"
    return "unknown"


def _classify_flow_level(
    scenario_id: str,
    sensor_mean_flows: dict[str, float] | None,
    demand_levels_vph: dict[str, Any],
) -> str:
    """Classify traffic flow level using scenario_id token first, then sensor mean flow fallback."""
    tokens = scenario_id.split("_")
    for level in ("low", "medium", "high"):
        if level in tokens:
            return level

    if sensor_mean_flows is not None and scenario_id in sensor_mean_flows:
        mean_flow = sensor_mean_flows[scenario_id]
        configured_levels = {
            str(level): float(vph)
            for level, vph in demand_levels_vph.items()
            if str(level) in ("low", "medium", "high")
        }
        if configured_levels:
            # Break exact midpoint ties toward higher demand level (matches [2700, 4400) -> medium, >= 4400 -> high)
            return min(
                configured_levels.items(),
                key=lambda item: (abs(mean_flow - item[1]), -item[1]),
            )[0]

    return "unknown"


def _infer_incident_type_from_scenario_id(scenario_id: str) -> str:
    """Fallback incident type inference from scenario_id suffix/tokens when scenario has 0 positive rows."""
    tokens = scenario_id.split("_")
    if "acc2" in tokens or scenario_id == "accident_2lanes" or scenario_id.endswith("_accident_2lanes"):
        return "accident_2lanes"
    if "brk1" in tokens or scenario_id == "breakdown_1lane" or scenario_id.endswith("_breakdown_1lane"):
        return "breakdown_1lane"
    return "none"


def _build_incident_type_slices(merged: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build per-incident-type aligned slices preserving non-incident background intervals per scenario."""
    buckets: dict[str, list[pd.DataFrame]] = {inc_type: [] for inc_type in _INCIDENT_TYPE_ORDER}

    for scenario_id, scn_df in merged.groupby("scenario_id", sort=True):
        scn_str = str(scenario_id)
        pos_df = scn_df[scn_df["is_incident"] == 1]
        if pos_df.empty:
            inferred = _infer_incident_type_from_scenario_id(scn_str)
            if inferred in buckets:
                buckets[inferred].append(scn_df)
            continue

        unique_types = [
            str(t)
            for t in pos_df["incident_type"].astype(str).unique().tolist()
            if str(t) in _INCIDENT_TYPE_ORDER
        ]
        if len(unique_types) == 1:
            buckets[unique_types[0]].append(scn_df)
        elif len(unique_types) > 1:
            neg_df = scn_df[scn_df["is_incident"] == 0]
            for inc_type in unique_types:
                type_pos = pos_df[pos_df["incident_type"].astype(str) == inc_type]
                combined = pd.concat([type_pos, neg_df], ignore_index=True)
                buckets[inc_type].append(combined)

    slices: dict[str, pd.DataFrame] = {}
    for inc_type in _INCIDENT_TYPE_ORDER:
        parts = buckets[inc_type]
        if parts:
            slices[inc_type] = (
                pd.concat(parts, ignore_index=True)
                .sort_values(["scenario_id", "pair_id", "timestamp"], kind="mergesort")
                .reset_index(drop=True)
            )
    return slices


def compute_segmented_aid_metrics(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    sensor_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute overall and segmented AID metrics across scenario group, incident type, and flow level."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    model_name = str(merged["model_name"].iloc[0])

    cfg = load_config()
    pi_weights = cfg["evaluation"]["pi_weights"]
    demand_levels_vph = cfg["simulation"]["demand_levels_vph"]

    sensor_mean_flows: dict[str, float] | None = None
    if sensor_df is not None:
        validate_sensor_data(sensor_df)
        gt_scenarios = set(merged["scenario_id"].astype(str).unique().tolist())
        sensor_scenarios = set(sensor_df["scenario_id"].astype(str).unique().tolist())
        if sensor_scenarios != gt_scenarios:
            raise ValueError(
                "sensor_df scenario_id set does not match ground_truth/predictions: "
                f"sensor={sorted(sensor_scenarios)}, eval={sorted(gt_scenarios)}"
            )
        sensor_mean_flows = {
            str(scn_id): float(mean_val)
            for scn_id, mean_val in sensor_df.groupby("scenario_id", sort=True)["flow_vph"].mean().items()
        }

    overall = _compute_aid_metrics_from_aligned(merged, model_name=model_name, pi_weights=pi_weights)

    scenario_ids_str = merged["scenario_id"].astype(str)

    # 1. By scenario group (vn_standard vs vn_bad)
    scn_group_series = scenario_ids_str.map(_classify_scenario_group)
    by_scenario_group: dict[str, dict[str, Any]] = {}
    for group_key in _SCENARIO_GROUP_ORDER:
        slice_df = merged[scn_group_series == group_key]
        if not slice_df.empty:
            by_scenario_group[group_key] = _compute_aid_metrics_from_aligned(
                slice_df.reset_index(drop=True),
                model_name=model_name,
                pi_weights=pi_weights,
            )

    # 2. By incident type (breakdown_1lane vs accident_2lanes)
    incident_slices = _build_incident_type_slices(merged)
    by_incident_type: dict[str, dict[str, Any]] = {
        inc_type: _compute_aid_metrics_from_aligned(
            slice_df,
            model_name=model_name,
            pi_weights=pi_weights,
        )
        for inc_type, slice_df in incident_slices.items()
    }

    # 3. By traffic flow level (low, medium, high)
    flow_map = {
        scn_id: _classify_flow_level(scn_id, sensor_mean_flows, demand_levels_vph)
        for scn_id in scenario_ids_str.unique().tolist()
    }
    flow_series = scenario_ids_str.map(flow_map)
    by_flow_level: dict[str, dict[str, Any]] = {}
    for flow_key in _FLOW_LEVEL_ORDER:
        slice_df = merged[flow_series == flow_key]
        if not slice_df.empty:
            by_flow_level[flow_key] = _compute_aid_metrics_from_aligned(
                slice_df.reset_index(drop=True),
                model_name=model_name,
                pi_weights=pi_weights,
            )

    return {
        "model_name": model_name,
        "overall": overall,
        "by_scenario_group": by_scenario_group,
        "by_incident_type": by_incident_type,
        "by_flow_level": by_flow_level,
    }


def compute_roc_data(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (fpr, tpr, auc_value) for plotting multi-model ROC curves."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    y_true = merged["is_incident"].to_numpy(dtype=int)
    y_score = merged["score"].to_numpy(dtype=float)

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "Cannot compute ROC curve: ground truth must contain both positive and negative classes"
        )

    fpr, tpr, _thresholds = roc_curve(y_true, y_score)
    auc_val = float(auc(fpr, tpr))
    return fpr, tpr, auc_val


def compute_pr_data(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return (recall, precision, average_precision, positive_prevalence) for PR curves."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    y_true = merged["is_incident"].to_numpy(dtype=int)
    y_score = merged["score"].to_numpy(dtype=float)

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "Cannot compute PR curve: ground truth must contain both positive and negative classes"
        )

    precision, recall, _thresholds = precision_recall_curve(y_true, y_score)
    ap_val = float(average_precision_score(y_true, y_score))
    prevalence = float(np.mean(y_true))
    return recall, precision, ap_val, prevalence


_DELAY_COLUMNS: list[str] = [
    "model_name",
    "scenario_id",
    "scenario_group",
    "incident_id",
    "pair_id",
    "incident_type",
    "incident_start_t",
    "incident_end_t",
    "detected",
    "first_alarm_t",
    "mttd_s",
]


def compute_incident_detection_delays(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return per-incident detection status and delay (MTTD_s) for boxplot/distribution plots."""
    merged = _align_gt_and_pred(gt_df, pred_df)
    model_name = str(merged["model_name"].iloc[0])
    inc_df = merged[merged["is_incident"] == 1]

    if inc_df.empty:
        return pd.DataFrame(columns=_DELAY_COLUMNS)

    rows: list[dict[str, Any]] = []
    for (scn_id, inc_id, pair_id), grp in inc_df.groupby(
        ["scenario_id", "incident_id", "pair_id"], sort=True
    ):
        scn_str = str(scn_id)
        start_t = int(grp["incident_start_t"].iloc[0])
        end_t = int(grp["incident_end_t"].iloc[0])
        inc_type = str(grp["incident_type"].iloc[0])
        hits = grp[(grp["timestamp"] >= start_t) & (grp["timestamp"] <= end_t) & (grp["pred_incident"] == 1)]
        if not hits.empty:
            hit_ts = int(hits["timestamp"].min())
            first_alarm_t: int | None = hit_ts
            mttd_s: float | None = float(hit_ts - start_t)
            detected = True
        else:
            first_alarm_t = None
            mttd_s = None
            detected = False

        rows.append(
            {
                "model_name": model_name,
                "scenario_id": scn_str,
                "scenario_group": _classify_scenario_group(scn_str),
                "incident_id": str(inc_id),
                "pair_id": str(pair_id),
                "incident_type": inc_type,
                "incident_start_t": start_t,
                "incident_end_t": end_t,
                "detected": detected,
                "first_alarm_t": first_alarm_t,
                "mttd_s": mttd_s,
            }
        )

    return pd.DataFrame(rows, columns=_DELAY_COLUMNS)


def _percentile_ci(
    samples: np.ndarray,
    *,
    point: float | None,
    ci_level: float,
) -> dict[str, float | None]:
    alpha = 1.0 - ci_level
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return {"point": point, "ci_low": None, "ci_high": None}
    low, high = np.percentile(finite, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {"point": point, "ci_low": float(low), "ci_high": float(high)}


def compute_aid_bootstrap_ci(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    n_bootstrap: int = 500,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, Any]:
    """Estimate percentile bootstrap confidence intervals for DR, FAR, MTTD, and PI."""
    if n_bootstrap < 10:
        raise ValueError(f"n_bootstrap must be >= 10; got {n_bootstrap}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be strictly inside (0, 1); got {ci_level}")

    merged = _align_gt_and_pred(gt_df, pred_df)
    model_name = str(merged["model_name"].iloc[0])
    pi_weights = load_config()["evaluation"]["pi_weights"]
    point_metrics = _compute_aid_metrics_from_aligned(merged, model_name=model_name, pi_weights=pi_weights)

    n_w = float(pi_weights["n"])
    p_w = float(pi_weights["p"])
    q_w = float(pi_weights["q"])

    inc_df = merged[merged["is_incident"] == 1]
    detected_flags: list[float] = []
    delay_vals: list[float] = []
    if not inc_df.empty:
        for _key, grp in inc_df.groupby(["scenario_id", "incident_id", "pair_id"], sort=True):
            start_t = int(grp["incident_start_t"].iloc[0])
            end_t = int(grp["incident_end_t"].iloc[0])
            hits = grp[
                (grp["timestamp"] >= start_t) & (grp["timestamp"] <= end_t) & (grp["pred_incident"] == 1)
            ]
            if not hits.empty:
                detected_flags.append(1.0)
                delay_vals.append(float(int(hits["timestamp"].min()) - start_t))
            else:
                detected_flags.append(0.0)
                delay_vals.append(np.nan)

    rng = np.random.default_rng(random_state)
    k_inc = len(detected_flags)
    if k_inc > 0:
        det_arr = np.asarray(detected_flags, dtype=float)
        del_arr = np.asarray(delay_vals, dtype=float)
        inc_idx = rng.integers(0, k_inc, size=(n_bootstrap, k_inc))
        sampled_det = det_arr[inc_idx]
        sampled_del = del_arr[inc_idx]
        dr_samples = sampled_det.mean(axis=1) * 100.0
        finite_mask = np.isfinite(sampled_del)
        finite_counts = finite_mask.sum(axis=1)
        finite_sums = np.where(finite_mask, sampled_del, 0.0).sum(axis=1)
        mttd_samples = np.where(
            finite_counts > 0,
            finite_sums / np.maximum(finite_counts, 1),
            np.nan,
        )
    else:
        dr_samples = np.zeros(n_bootstrap, dtype=float)
        mttd_samples = np.full(n_bootstrap, np.nan, dtype=float)

    n_neg = int(point_metrics["non_incident_intervals"])
    fp_count = int(point_metrics["false_alarms"])
    if n_neg > 0:
        p_fp = float(np.clip(fp_count / n_neg, 0.0, 1.0))
        fp_samples = rng.binomial(n_neg, p_fp, size=n_bootstrap)
        far_samples = (fp_samples / n_neg) * 100.0
    else:
        far_samples = np.zeros(n_bootstrap, dtype=float)

    dr_terms = np.maximum((100.0 - dr_samples) / 100.0, _PI_DR_FLOOR) ** n_w
    far_terms = np.maximum(far_samples, _PI_FAR_FLOOR) ** p_w
    mttd_for_pi = np.where(
        np.isfinite(mttd_samples),
        np.maximum(mttd_samples, _PI_MTTD_FLOOR),
        _PI_MTTD_FALLBACK_S,
    )
    pi_samples = dr_terms * far_terms * (mttd_for_pi**q_w)

    return {
        "model_name": model_name,
        "n_bootstrap": int(n_bootstrap),
        "ci_level": float(ci_level),
        "DR_pct": _percentile_ci(dr_samples, point=float(point_metrics["DR_pct"]), ci_level=ci_level),
        "FAR_pct": _percentile_ci(far_samples, point=float(point_metrics["FAR_pct"]), ci_level=ci_level),
        "MTTD_s": _percentile_ci(
            mttd_samples,
            point=float(point_metrics["MTTD_s"]) if point_metrics["MTTD_s"] is not None else None,
            ci_level=ci_level,
        ),
        "PI": _percentile_ci(pi_samples, point=float(point_metrics["PI"]), ci_level=ci_level),
    }


def compute_mcnemar_test(
    gt_df: pd.DataFrame,
    pred_df_a: pd.DataFrame,
    pred_df_b: pd.DataFrame,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run paired McNemar's test (exact binomial for discordant < 25, chi2-cc otherwise)."""
    aligned_a = _align_gt_and_pred(gt_df, pred_df_a)
    aligned_b = _align_gt_and_pred(gt_df, pred_df_b)

    model_a = str(aligned_a["model_name"].iloc[0])
    model_b = str(aligned_b["model_name"].iloc[0])

    join_keys = ["scenario_id", "timestamp", "pair_id"]
    paired = aligned_a[join_keys + ["is_incident", "pred_incident"]].merge(
        aligned_b[join_keys + ["pred_incident"]],
        on=join_keys,
        how="inner",
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )

    y_true = paired["is_incident"].to_numpy(dtype=int)
    correct_a = paired["pred_incident_a"].to_numpy(dtype=int) == y_true
    correct_b = paired["pred_incident_b"].to_numpy(dtype=int) == y_true

    n11 = int(np.sum(correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))
    n01 = int(np.sum(~correct_a & correct_b))
    n00 = int(np.sum(~correct_a & ~correct_b))
    n_samples = int(len(paired))
    discordant = n10 + n01

    if discordant == 0:
        statistic = 0.0
        p_value = 1.0
        method = "exact_binomial"
    elif discordant < 25:
        k_min = min(n10, n01)
        statistic = float(k_min)
        p_value = float(binomtest(k_min, n=discordant, p=0.5, alternative="two-sided").pvalue)
        method = "exact_binomial"
    else:
        statistic = float(((abs(n10 - n01) - 1.0) ** 2) / discordant)
        p_value = float(chi2.sf(statistic, df=1))
        method = "chi2_continuity"

    if n10 > n01:
        better_model = model_a
    elif n01 > n10:
        better_model = model_b
    else:
        better_model = "tie"

    return {
        "model_a": model_a,
        "model_b": model_b,
        "n_samples": n_samples,
        "n11_both_right": n11,
        "n10_a_only_right": n10,
        "n01_b_only_right": n01,
        "n00_both_wrong": n00,
        "discordant": discordant,
        "accuracy_a": float(np.mean(correct_a)) if n_samples > 0 else 0.0,
        "accuracy_b": float(np.mean(correct_b)) if n_samples > 0 else 0.0,
        "statistic": statistic,
        "p_value": p_value,
        "method": method,
        "alpha": float(alpha),
        "significant": bool(p_value < alpha),
        "better_model": better_model,
    }


def compute_pairwise_mcnemar_matrix(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    *,
    model_order: tuple[str, ...] | list[str] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute pairwise McNemar's test table for all unique model pairs."""
    if model_order is not None:
        ordered = [m for m in model_order if m in predictions]
    else:
        ordered = list(predictions.keys())

    rows: list[dict[str, Any]] = []
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            m_a, m_b = ordered[i], ordered[j]
            rows.append(compute_mcnemar_test(gt_df, predictions[m_a], predictions[m_b], alpha=alpha))
    return pd.DataFrame(rows)


def _sum_final_corridor_delay(group_df: pd.DataFrame) -> float:
    """Take max across stations at each timestamp, then sum each scenario's final cumulative delay."""
    corridor_by_ts = group_df.groupby(["scenario_id", "timestamp"], sort=True)["total_delay_veh_hr"].max()
    final_per_scenario = corridor_by_ts.groupby(level="scenario_id").last()
    return float(final_per_scenario.sum())


def _reduction_pct(baseline: float, treatment: float) -> float:
    """Return positive percentage reduction when treatment < baseline."""
    if baseline <= 0.0:
        return 0.0
    return float(((baseline - treatment) / baseline) * 100.0)


def compute_vsl_kpi_summary(vsl_df: pd.DataFrame) -> dict[str, Any]:
    """Compute baseline (vsl_enabled=0) vs treatment (vsl_enabled=1) VSL KPIs and positive reductions."""
    validate_vsl_comparison(vsl_df)

    present_groups = set(vsl_df["vsl_enabled"].astype(int).unique().tolist())
    if present_groups != {0, 1}:
        raise ValueError(
            "vsl_comparison must include both vsl_enabled=0 and vsl_enabled=1 groups; "
            f"got {sorted(present_groups)}"
        )

    no_vsl = vsl_df[vsl_df["vsl_enabled"] == 0]
    with_vsl = vsl_df[vsl_df["vsl_enabled"] == 1]

    delay_no_vsl = _sum_final_corridor_delay(no_vsl)
    delay_vsl = _sum_final_corridor_delay(with_vsl)

    hb_no_vsl = int(no_vsl["hard_braking_count"].sum())
    hb_vsl = int(with_vsl["hard_braking_count"].sum())

    max_queue_no_vsl = float(no_vsl["queue_length_m"].max())
    max_queue_vsl = float(with_vsl["queue_length_m"].max())

    mean_speed_no_vsl = float(no_vsl["mean_speed_kmh"].mean())
    mean_speed_vsl = float(with_vsl["mean_speed_kmh"].mean())

    return {
        "delay_no_vsl_veh_hr": delay_no_vsl,
        "delay_vsl_veh_hr": delay_vsl,
        "delay_reduction_pct": _reduction_pct(delay_no_vsl, delay_vsl),
        "hard_braking_no_vsl": hb_no_vsl,
        "hard_braking_vsl": hb_vsl,
        "hard_braking_reduction_pct": _reduction_pct(float(hb_no_vsl), float(hb_vsl)),
        "max_queue_no_vsl_m": max_queue_no_vsl,
        "max_queue_vsl_m": max_queue_vsl,
        "max_queue_reduction_pct": _reduction_pct(max_queue_no_vsl, max_queue_vsl),
        "mean_speed_no_vsl_kmh": mean_speed_no_vsl,
        "mean_speed_vsl_kmh": mean_speed_vsl,
    }


def _compute_group_smoothness_stats(
    group_df: pd.DataFrame,
    station_idx_map: dict[str, int],
    max_spatial_jump_kmh: float,
) -> tuple[float, float, float]:
    """Return (mean_spatial_speed_std, mean_adj_speed_diff, shock_rate_pct)."""
    ordered = group_df.copy()
    ordered["_sidx"] = ordered["station_id"].astype(str).map(station_idx_map)
    ordered = ordered.sort_values(["scenario_id", "timestamp", "_sidx"], kind="mergesort")

    stds = ordered.groupby(["scenario_id", "timestamp"], sort=False)["mean_speed_kmh"].std(ddof=0)
    mean_std = float(stds.dropna().mean()) if not stds.dropna().empty else 0.0

    adj_diffs: list[np.ndarray] = []
    for _key, grp in ordered.groupby(["scenario_id", "timestamp"], sort=False):
        sidx = grp["_sidx"].to_numpy(dtype=int)
        spd = grp["mean_speed_kmh"].to_numpy(dtype=float)
        if len(sidx) < 2:
            continue
        consec = np.diff(sidx) == 1
        if np.any(consec):
            adj_diffs.append(np.abs(np.diff(spd))[consec])

    if not adj_diffs:
        return mean_std, 0.0, 0.0
    all_diffs = np.concatenate(adj_diffs)
    mean_adj = float(np.mean(all_diffs))
    shock_rate = float(np.mean(all_diffs > max_spatial_jump_kmh + 1e-6) * 100.0)
    return mean_std, mean_adj, shock_rate


def compute_vsl_safety_metrics(
    vsl_df: pd.DataFrame,
    *,
    max_spatial_jump_kmh: float = 20.0,
    max_temporal_jump_kmh: float = 20.0,
) -> dict[str, Any]:
    """Evaluate VSL gantry step-change compliance (<=20 km/h) and traffic speed smoothness."""
    validate_vsl_comparison(vsl_df)
    present_groups = set(vsl_df["vsl_enabled"].astype(int).unique().tolist())
    if present_groups != {0, 1}:
        raise ValueError(
            "vsl_comparison must include both vsl_enabled=0 and vsl_enabled=1 groups; "
            f"got {sorted(present_groups)}"
        )

    station_idx_map = {sid: idx for idx, sid in enumerate(STATION_IDS)}
    no_vsl = vsl_df[vsl_df["vsl_enabled"] == 0].copy()
    with_vsl = vsl_df[vsl_df["vsl_enabled"] == 1].copy()

    std_no, adj_no, shock_no = _compute_group_smoothness_stats(no_vsl, station_idx_map, max_spatial_jump_kmh)
    std_vsl, adj_vsl, shock_vsl = _compute_group_smoothness_stats(
        with_vsl, station_idx_map, max_spatial_jump_kmh
    )

    # Spatial gantry step compliance on vsl_enabled == 1 (bidirectional + directional split)
    with_vsl["_sidx"] = with_vsl["station_id"].astype(str).map(station_idx_map)
    spatial_ordered = with_vsl.sort_values(["scenario_id", "timestamp", "_sidx"], kind="mergesort")
    spatial_jumps: list[np.ndarray] = []
    upstream_decel_jumps: list[np.ndarray] = []
    downstream_release_jumps: list[np.ndarray] = []
    for _key, grp in spatial_ordered.groupby(["scenario_id", "timestamp"], sort=False):
        sidx = grp["_sidx"].to_numpy(dtype=int)
        posted = grp["posted_speed_kmh"].to_numpy(dtype=float)
        if len(sidx) < 2:
            continue
        consec = np.diff(sidx) == 1
        if np.any(consec):
            signed_jumps = np.diff(posted)[consec]
            spatial_jumps.append(np.abs(signed_jumps))
            upstream_decel_jumps.append(np.maximum(0.0, -signed_jumps))
            downstream_release_jumps.append(np.maximum(0.0, signed_jumps))

    if spatial_jumps:
        all_sp_jumps = np.concatenate(spatial_jumps)
        all_decel_jumps = np.concatenate(upstream_decel_jumps)
        all_release_jumps = np.concatenate(downstream_release_jumps)
        total_sp_pairs = int(all_sp_jumps.size)
        sp_violations = int(np.sum(all_sp_jumps > max_spatial_jump_kmh + 1e-6))
        sp_compliance = float(((total_sp_pairs - sp_violations) / total_sp_pairs) * 100.0)
        max_sp_jump = float(np.max(all_sp_jumps))
        decel_violations = int(np.sum(all_decel_jumps > max_spatial_jump_kmh + 1e-6))
        decel_compliance = float(((total_sp_pairs - decel_violations) / total_sp_pairs) * 100.0)
        max_decel_jump = float(np.max(all_decel_jumps))
        release_violations = int(np.sum(all_release_jumps > max_spatial_jump_kmh + 1e-6))
        release_compliance = float(((total_sp_pairs - release_violations) / total_sp_pairs) * 100.0)
        max_release_jump = float(np.max(all_release_jumps))
    else:
        total_sp_pairs = 0
        sp_violations = 0
        sp_compliance = 100.0
        max_sp_jump = 0.0
        decel_violations = 0
        decel_compliance = 100.0
        max_decel_jump = 0.0
        release_violations = 0
        release_compliance = 100.0
        max_release_jump = 0.0

    # Temporal gantry step compliance on vsl_enabled == 1
    temporal_ordered = with_vsl.sort_values(["scenario_id", "station_id", "timestamp"], kind="mergesort")
    temporal_jumps: list[np.ndarray] = []
    for _key, grp in temporal_ordered.groupby(["scenario_id", "station_id"], sort=False):
        posted = grp["posted_speed_kmh"].to_numpy(dtype=float)
        if len(posted) >= 2:
            temporal_jumps.append(np.abs(np.diff(posted)))

    if temporal_jumps:
        all_tp_jumps = np.concatenate(temporal_jumps)
        total_tp_steps = int(all_tp_jumps.size)
        tp_violations = int(np.sum(all_tp_jumps > max_temporal_jump_kmh + 1e-6))
        tp_compliance = float(((total_tp_steps - tp_violations) / total_tp_steps) * 100.0)
        max_tp_jump = float(np.max(all_tp_jumps))
    else:
        total_tp_steps = 0
        tp_violations = 0
        tp_compliance = 100.0
        max_tp_jump = 0.0

    return {
        "max_spatial_jump_limit_kmh": float(max_spatial_jump_kmh),
        "max_temporal_jump_limit_kmh": float(max_temporal_jump_kmh),
        "speed_std_no_vsl_kmh": std_no,
        "speed_std_vsl_kmh": std_vsl,
        "speed_std_reduction_pct": _reduction_pct(std_no, std_vsl),
        "mean_adj_speed_diff_no_vsl_kmh": adj_no,
        "mean_adj_speed_diff_vsl_kmh": adj_vsl,
        "adj_speed_diff_reduction_pct": _reduction_pct(adj_no, adj_vsl),
        "shock_rate_no_vsl_pct": shock_no,
        "shock_rate_vsl_pct": shock_vsl,
        "shock_rate_reduction_pct": _reduction_pct(shock_no, shock_vsl),
        "total_adjacent_gantry_pairs": total_sp_pairs,
        "spatial_step_violations": sp_violations,
        "spatial_compliance_pct": sp_compliance,
        "max_spatial_gantry_jump_kmh": max_sp_jump,
        "upstream_decel_violations": decel_violations,
        "upstream_decel_compliance_pct": decel_compliance,
        "max_upstream_decel_jump_kmh": max_decel_jump,
        "downstream_release_violations": release_violations,
        "downstream_release_compliance_pct": release_compliance,
        "max_downstream_release_jump_kmh": max_release_jump,
        "total_temporal_steps": total_tp_steps,
        "temporal_step_violations": tp_violations,
        "temporal_compliance_pct": tp_compliance,
        "max_temporal_gantry_jump_kmh": max_tp_jump,
    }


def compute_fundamental_diagram_stats(
    sensor_df: pd.DataFrame,
    *,
    critical_occupancy_pct: float = 20.0,
    free_flow_speed_kmh: float = 85.0,
) -> dict[str, Any]:
    """Summarize highway fundamental diagram regimes (free_flow, transition, congested)."""
    validate_sensor_data(sensor_df)

    total = int(len(sensor_df))
    occ = sensor_df["occupancy_pct"].to_numpy(dtype=float)
    spd = sensor_df["speed_kmh"].to_numpy(dtype=float)
    flow = sensor_df["flow_vph"].to_numpy(dtype=float)

    peak_idx = int(np.argmax(flow))
    capacity_flow = float(flow[peak_idx])
    critical_occ_at_cap = float(occ[peak_idx])
    speed_at_cap = float(spd[peak_idx])

    free_flow_mask = (occ < critical_occupancy_pct * 0.6) & (spd >= free_flow_speed_kmh)
    congested_mask = occ >= critical_occupancy_pct
    transition_mask = ~(free_flow_mask | congested_mask)

    ff_count = int(np.sum(free_flow_mask))
    tr_count = int(np.sum(transition_mask))
    cg_count = int(np.sum(congested_mask))

    ff_mean_spd = float(np.mean(spd[free_flow_mask])) if ff_count > 0 else 0.0
    cg_mean_spd = float(np.mean(spd[congested_mask])) if cg_count > 0 else 0.0

    if total >= 2 and float(np.std(spd)) > 1e-12 and float(np.std(occ)) > 1e-12:
        corr = float(np.corrcoef(spd, occ)[0, 1])
    else:
        corr = 0.0

    return {
        "total_observations": total,
        "capacity_flow_vph": capacity_flow,
        "critical_occupancy_at_capacity_pct": critical_occ_at_cap,
        "speed_at_capacity_kmh": speed_at_cap,
        "free_flow_mean_speed_kmh": ff_mean_spd,
        "congested_mean_speed_kmh": cg_mean_spd,
        "speed_occupancy_corr": corr,
        "regime_counts": {
            "free_flow": ff_count,
            "transition": tr_count,
            "congested": cg_count,
        },
        "regime_shares_pct": {
            "free_flow": (ff_count / total) * 100.0 if total > 0 else 0.0,
            "transition": (tr_count / total) * 100.0 if total > 0 else 0.0,
            "congested": (cg_count / total) * 100.0 if total > 0 else 0.0,
        },
    }
