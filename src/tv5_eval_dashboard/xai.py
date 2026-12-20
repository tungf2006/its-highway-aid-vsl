"""Explainable AI (XAI) Feature Importance analysis for RF & MLP AID detectors (2D)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.common.schemas import validate_ground_truth, validate_sensor_data
from src.tv4_ml_vsl.features import FEATURE_COLUMNS, extract_pair_features
from src.tv4_ml_vsl.ml_models import VALID_MODEL_TYPES, MLIncidentDetector

FEATURE_METADATA: dict[str, tuple[str, str]] = {
    "occ_up": ("Độ chiếm dụng thượng lưu (occ_up)", "spatial"),
    "occ_down": ("Độ chiếm dụng hạ lưu (occ_down)", "spatial"),
    "occ_diff": ("Chênh lệch chiếm dụng (OCCDF)", "california"),
    "occ_rel_diff": ("Chênh lệch chiếm dụng tương đối (OCCRDF)", "california"),
    "speed_up": ("Tốc độ thượng lưu (speed_up)", "spatial"),
    "speed_down": ("Tốc độ hạ lưu (speed_down)", "spatial"),
    "speed_diff": ("Chênh lệch tốc độ (speed_diff)", "spatial"),
    "flow_up": ("Lưu lượng thượng lưu (flow_up)", "flow"),
    "flow_down": ("Lưu lượng hạ lưu (flow_down)", "flow"),
    "emg_flow_up": ("Lưu lượng làn khẩn cấp thượng lưu (Đặc trưng VN)", "vietnam_specific"),
    "occ_up_lag1": ("Chiếm dụng thượng lưu t-30s", "temporal"),
    "occ_up_lag2": ("Chiếm dụng thượng lưu t-60s", "temporal"),
    "occ_down_lag1": ("Chiếm dụng hạ lưu t-30s", "temporal"),
    "occ_down_lag2": ("Chiếm dụng hạ lưu t-60s", "temporal"),
    "occ_diff_delta": ("Biến thiên OCCDF (t − (t-30s))", "temporal"),
}


def compute_ml_feature_importance(
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    *,
    model_type: str = "rf",
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute feature importance (Gini MDI mean ± SE across trees for 'rf'; permutation AP scoring for 'mlp')."""
    if model_type not in VALID_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type: {model_type!r}; expected one of {sorted(VALID_MODEL_TYPES)}."
        )
    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)

    feat_df = extract_pair_features(sensor_df)
    merged = feat_df.merge(
        gt_df[["scenario_id", "timestamp", "pair_id", "is_incident"]],
        on=["scenario_id", "timestamp", "pair_id"],
        how="inner",
    )
    if merged.empty:
        raise ValueError("No overlapping rows between sensor_df and gt_df for XAI analysis")

    scenarios_with_pos = sorted(
        merged.loc[merged["is_incident"] == 1, "scenario_id"].astype(str).unique().tolist()
    )
    all_scenarios = sorted(merged["scenario_id"].astype(str).unique().tolist())

    # Use a scenario-aware holdout split when feasible to avoid optimistic in-sample scores.
    use_holdout = len(all_scenarios) >= 2 and len(scenarios_with_pos) >= 2
    if use_holdout:
        val_scns = set(scenarios_with_pos[: max(1, len(scenarios_with_pos) // 3)])
        train_scns = [s for s in all_scenarios if s not in val_scns]
        train_gt = gt_df[gt_df["scenario_id"].astype(str).isin(train_scns)]
        if int((train_gt["is_incident"] == 1).sum()) > 0:
            train_sensor = sensor_df[sensor_df["scenario_id"].astype(str).isin(train_scns)]
            eval_df = merged[merged["scenario_id"].astype(str).isin(val_scns)].reset_index(drop=True)
            detector = MLIncidentDetector(model_type=model_type, random_state=random_state)
            detector.fit(train_sensor, train_gt)
        else:
            detector = MLIncidentDetector(model_type=model_type, random_state=random_state)
            detector.fit(sensor_df, gt_df)
            eval_df = merged.reset_index(drop=True)
    else:
        detector = MLIncidentDetector(model_type=model_type, random_state=random_state)
        detector.fit(sensor_df, gt_df)
        eval_df = merged.reset_index(drop=True)

    assert detector._model is not None
    if model_type == "rf" and hasattr(detector._model, "feature_importances_"):
        # RF Gini (MDI) importance stays stable even with correlated traffic features.
        # Note: permutation_importance on a single small scenario can mask redundant signals.
        tree_imps = np.asarray(
            [est.feature_importances_ for est in detector._model.estimators_],
            dtype=float,
        )
        imp_mean = np.mean(tree_imps, axis=0)
        imp_std = np.std(tree_imps, axis=0) / np.sqrt(max(1, len(tree_imps)))
    else:
        X_eval = eval_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_eval = eval_df["is_incident"].to_numpy(dtype=int)
        if len(np.unique(y_eval)) >= 2:
            perm = permutation_importance(
                detector._model,
                X_eval,
                y_eval,
                scoring="average_precision",
                n_repeats=max(1, int(n_repeats)),
                random_state=random_state,
                n_jobs=1,
            )
            imp_mean = np.asarray(perm.importances_mean, dtype=float)
            imp_std = np.asarray(perm.importances_std, dtype=float)
        else:
            imp_mean = np.zeros(len(FEATURE_COLUMNS), dtype=float)
            imp_std = np.zeros(len(FEATURE_COLUMNS), dtype=float)

    pos_scores = np.maximum(imp_mean, 0.0)
    if float(pos_scores.sum()) <= 1e-12:
        # If permutation on holdout has all <=0 values, evaluate on full dataset (MLP fallback)
        X_full = merged[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_full = merged["is_incident"].to_numpy(dtype=int)
        if len(np.unique(y_full)) >= 2:
            perm_full = permutation_importance(
                detector._model,
                X_full,
                y_full,
                scoring="average_precision",
                n_repeats=max(1, int(n_repeats)),
                random_state=random_state,
                n_jobs=1,
            )
            imp_mean = np.asarray(perm_full.importances_mean, dtype=float)
            imp_std = np.asarray(perm_full.importances_std, dtype=float)
            pos_scores = np.maximum(imp_mean, 0.0)

    total_pos = float(pos_scores.sum())
    if total_pos > 1e-12:
        imp_pct = (pos_scores / total_pos) * 100.0
    else:
        imp_pct = np.full(len(FEATURE_COLUMNS), 100.0 / len(FEATURE_COLUMNS), dtype=float)

    rows: list[dict[str, object]] = []
    for idx, feat in enumerate(FEATURE_COLUMNS):
        label_vi, category = FEATURE_METADATA.get(feat, (feat, "other"))
        rows.append(
            {
                "feature": feat,
                "label_vi": label_vi,
                "category": category,
                "is_vn_specific": bool(category == "vietnam_specific"),
                "importance_mean": float(imp_mean[idx]),
                "importance_std": float(imp_std[idx]),
                "importance_pct": float(imp_pct[idx]),
                "model_type": model_type,
            }
        )

    out_df = (
        pd.DataFrame(rows)
        .sort_values(by=["importance_mean", "importance_pct", "feature"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    out_df.insert(0, "rank", np.arange(1, len(out_df) + 1, dtype=int))
    return out_df
