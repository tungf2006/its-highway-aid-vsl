"""Causal Machine Learning AID benchmark (Random Forest & MLP) with LOSO evaluation."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.config import PAIR_IDS, STATION_PAIRS
from src.common.interfaces import BaseIncidentDetector
from src.common.schemas import (
    PREDICTION_COLUMNS,
    validate_ground_truth,
    validate_predictions,
    validate_sensor_data,
)
from src.tv4_ml_vsl.features import (
    FEATURE_COLUMNS,
    build_pair_feature_dict,
    extract_pair_features,
)

VALID_MODEL_TYPES: frozenset[str] = frozenset({"rf", "mlp"})


class MLIncidentDetector(BaseIncidentDetector):
    """Dual-mode (offline batch & online step) ML incident detector (RF or MLP)."""

    def __init__(
        self,
        model_type: str = "mlp",
        threshold: float = 0.5,
        persistence_steps: int = 2,
        random_state: int = 42,
        balance_classes: bool = True,
    ) -> None:
        if model_type not in VALID_MODEL_TYPES:
            raise ValueError(
                f"Unsupported model_type: {model_type!r}. "
                f"Expected one of {sorted(VALID_MODEL_TYPES)}."
            )
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must be within [0.0, 1.0], got {threshold}")
        if persistence_steps < 1:
            raise ValueError(f"persistence_steps must be >= 1, got {persistence_steps}")

        self.model_type: str = model_type
        self.name: str = model_type
        self.threshold: float = float(threshold)
        self.persistence_steps: int = int(persistence_steps)
        self.random_state: int = int(random_state)
        self.balance_classes: bool = bool(balance_classes)

        self._model: RandomForestClassifier | Pipeline | None = None
        self._is_fitted: bool = False
        self._station_history: dict[str, deque[dict[str, float]]] = {}
        self._pair_streaks: dict[str, int] = {}
        self._pair_states: dict[str, int] = {}
        self.reset()

    def _build_estimator(self) -> RandomForestClassifier | Pipeline:
        if self.model_type == "rf":
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=1,
            )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        alpha=1e-3,
                        max_iter=500,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def reset(self) -> None:
        """Reset all online causal lag histories and per-pair persistence streaks."""
        self._station_history = {}
        self._pair_streaks = {pair_id: 0 for pair_id in PAIR_IDS}
        self._pair_states = {pair_id: 0 for pair_id in PAIR_IDS}

    def fit(self, sensor_df: pd.DataFrame, gt_df: pd.DataFrame) -> MLIncidentDetector:
        """Fit the ML classifier on causal pair-level features aligned with ground_truth."""
        validate_sensor_data(sensor_df)
        validate_ground_truth(gt_df)

        feat_df = extract_pair_features(sensor_df)
        merged = feat_df.merge(
            gt_df[["scenario_id", "timestamp", "pair_id", "is_incident"]],
            on=["scenario_id", "timestamp", "pair_id"],
            how="inner",
        )
        if merged.empty:
            raise ValueError(
                "No overlapping (scenario_id, timestamp, pair_id) rows between sensor_df and gt_df"
            )

        X = merged[FEATURE_COLUMNS].to_numpy(dtype=float)
        y = merged["is_incident"].to_numpy(dtype=int)

        if self.model_type == "mlp" and self.balance_classes:
            pos_idx = np.flatnonzero(y == 1)
            neg_idx = np.flatnonzero(y == 0)
            if len(pos_idx) > 0 and len(neg_idx) > 0 and len(pos_idx) < 0.25 * len(neg_idx):
                target_pos = max(len(pos_idx), len(neg_idx) // 3)
                n_extra = target_pos - len(pos_idx)
                rng = np.random.default_rng(self.random_state)
                extra_idx = rng.choice(pos_idx, size=n_extra, replace=True)
                all_idx = np.concatenate([np.arange(len(y)), extra_idx])
                rng.shuffle(all_idx)
                X = X[all_idx]
                y = y[all_idx]

        estimator = self._build_estimator()
        estimator.fit(X, y)
        self._model = estimator
        self._is_fitted = True
        self.reset()
        return self

    def _predict_positive_proba(self, X: np.ndarray) -> np.ndarray:
        assert self._model is not None
        proba = self._model.predict_proba(X)
        classes = list(self._model.classes_)
        if 1 in classes:
            pos_idx = classes.index(1)
            return np.asarray(proba[:, pos_idx], dtype=float)
        return np.zeros(X.shape[0], dtype=float)

    def detect_step(
        self,
        timestamp: int,
        station_snapshot: dict[str, dict[str, float]],
    ) -> list[dict[str, Any]]:
        """Score all available station pairs causally for one 30-second snapshot."""
        if not self._is_fitted or self._model is None:
            raise RuntimeError(
                "MLIncidentDetector must be fitted via fit() before calling detect_step()."
            )

        for sid, reading in station_snapshot.items():
            hist = self._station_history.setdefault(sid, deque(maxlen=3))
            hist.append(
                {
                    "flow_vph": float(reading["flow_vph"]),
                    "speed_kmh": float(reading["speed_kmh"]),
                    "occupancy_pct": float(reading["occupancy_pct"]),
                    "emergency_lane_flow_vph": float(
                        reading.get("emergency_lane_flow_vph", 0.0)
                    ),
                }
            )

        active_pairs: list[str] = []
        feature_rows: list[list[float]] = []

        for pair_id, up_s, down_s in STATION_PAIRS:
            if up_s not in station_snapshot or down_s not in station_snapshot:
                continue
            up_hist = self._station_history[up_s]
            down_hist = self._station_history[down_s]

            feat = build_pair_feature_dict(
                up_now=up_hist[-1],
                down_now=down_hist[-1],
                up_lag1=up_hist[-2] if len(up_hist) >= 2 else None,
                up_lag2=up_hist[-3] if len(up_hist) >= 3 else None,
                down_lag1=down_hist[-2] if len(down_hist) >= 2 else None,
                down_lag2=down_hist[-3] if len(down_hist) >= 3 else None,
            )
            active_pairs.append(pair_id)
            feature_rows.append([feat[col] for col in FEATURE_COLUMNS])

        if not active_pairs:
            return []

        X_step = np.asarray(feature_rows, dtype=float)
        probs = self._predict_positive_proba(X_step)

        results: list[dict[str, Any]] = []
        for pair_id, prob in zip(active_pairs, probs):
            score = float(np.clip(prob, 0.0, 1.0))
            if score >= self.threshold:
                streak = self._pair_streaks.get(pair_id, 0) + 1
                self._pair_streaks[pair_id] = streak
                alarm_state = 2 if streak >= self.persistence_steps else 1
            else:
                self._pair_streaks[pair_id] = 0
                alarm_state = 0

            self._pair_states[pair_id] = alarm_state
            results.append(
                {
                    "pair_id": pair_id,
                    "alarm_state": alarm_state,
                    "pred_incident": 1 if alarm_state == 2 else 0,
                    "score": score,
                }
            )

        return results

    def save(self, path: str | Path) -> Path:
        """Persist a fitted MLIncidentDetector (MLP or RF) via joblib for Sim-to-Real inference."""
        if not self._is_fitted or self._model is None:
            raise RuntimeError("Cannot save an unfitted MLIncidentDetector; call fit() first.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model_type": self.model_type,
            "threshold": self.threshold,
            "persistence_steps": self.persistence_steps,
            "random_state": self.random_state,
            "balance_classes": self.balance_classes,
            "estimator": self._model,
        }
        joblib.dump(bundle, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> MLIncidentDetector:
        """Load a previously saved MLIncidentDetector bundle and reset online states."""
        bundle = joblib.load(Path(path))
        detector = cls(
            model_type=bundle["model_type"],
            threshold=bundle["threshold"],
            persistence_steps=bundle["persistence_steps"],
            random_state=bundle["random_state"],
            balance_classes=bundle.get("balance_classes", True),
        )
        detector._model = bundle["estimator"]
        detector._is_fitted = True
        detector.reset()
        return detector


def evaluate_leave_one_scenario_out(
    model_type: str,
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    threshold: float = 0.5,
    persistence_steps: int = 2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate RF or MLP using strict Leave-One-Scenario-Out cross-validation.

    Prevents temporal data leakage by training only on other scenarios and testing
    sequentially on each held-out scenario. Requires at least 2 distinct scenarios.
    """
    if model_type not in VALID_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type: {model_type!r}. "
            f"Expected one of {sorted(VALID_MODEL_TYPES)}."
        )

    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)

    sensor_scenarios = set(sensor_df["scenario_id"].astype(str).unique())
    gt_scenarios = set(gt_df["scenario_id"].astype(str).unique())
    scenarios = sorted(sensor_scenarios & gt_scenarios)

    if len(scenarios) < 2:
        raise ValueError(
            "evaluate_leave_one_scenario_out requires at least 2 distinct scenarios "
            f"to prevent data leakage, found {len(scenarios)}."
        )

    fold_predictions: list[pd.DataFrame] = []
    for test_scenario in scenarios:
        train_sensor = sensor_df[sensor_df["scenario_id"].astype(str) != test_scenario]
        train_gt = gt_df[gt_df["scenario_id"].astype(str) != test_scenario]
        test_sensor = sensor_df[sensor_df["scenario_id"].astype(str) == test_scenario]

        detector = MLIncidentDetector(
            model_type=model_type,
            threshold=threshold,
            persistence_steps=persistence_steps,
            random_state=random_state,
        )
        detector.fit(train_sensor, train_gt)
        fold_pred = detector.detect_batch(test_sensor)
        fold_predictions.append(fold_pred)

    combined = (
        pd.concat(fold_predictions, ignore_index=True)
        .sort_values(by=["scenario_id", "timestamp", "pair_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    combined = combined[PREDICTION_COLUMNS]
    validate_predictions(combined)
    return combined
