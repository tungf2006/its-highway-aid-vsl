"""TV 4: Random Forest & MLP Incident Detectors adhering to `BaseIncidentDetector`."""

from __future__ import annotations

from collections import deque
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.config import PAIR_IDS, STATION_PAIRS
from src.common.interfaces import BaseIncidentDetector
from src.tv4_ml_vsl.features import FEATURE_COLUMNS, build_pair_feature_dict, extract_pair_features


class MLIncidentDetector(BaseIncidentDetector):
    """Unified scikit-learn detector (`rf` or `mlp`) usable both offline and in live TraCI VSL."""

    def __init__(
        self,
        model_type: str = "rf",
        threshold: float = 0.5,
        persistence_steps: int = 2,
        random_state: int = 42,
    ) -> None:
        if model_type not in {"rf", "mlp"}:
            raise ValueError("model_type must be 'rf' or 'mlp'.")
        self.name = model_type
        self.threshold = float(threshold)
        self.persistence_steps = int(persistence_steps)
        self.random_state = int(random_state)

        if model_type == "rf":
            self.pipeline = Pipeline(
                [
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=120,
                            max_depth=10,
                            class_weight="balanced",
                            random_state=self.random_state,
                            n_jobs=-1,
                        ),
                    )
                ]
            )
        else:
            self.pipeline = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(64, 32),
                            max_iter=300,
                            early_stopping=False,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            )

        self._is_fitted = False
        self._snap_history: deque[dict[str, dict[str, float]]] = deque(maxlen=3)
        self._consec_hits: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self._snap_history = deque(maxlen=3)
        self._consec_hits = {pid: 0 for pid in PAIR_IDS}

    def fit(self, sensor_df: pd.DataFrame, gt_df: pd.DataFrame) -> "MLIncidentDetector":
        """Train ML classifier on scenario-grouped training data.

        IMPORTANT (Data-Leakage Guard for TV 4):
        Always split train/test by `scenario_id` (e.g., GroupKFold), NEVER random row-level split!
        """
        feat_df = extract_pair_features(sensor_df)
        merged = feat_df.merge(
            gt_df[["scenario_id", "timestamp", "pair_id", "is_incident"]],
            on=["scenario_id", "timestamp", "pair_id"],
            how="inner",
        )
        X = merged[FEATURE_COLUMNS]
        y = merged["is_incident"].astype(int)
        self.pipeline.fit(X, y)
        self._is_fitted = True
        return self

    def detect_step(
        self, timestamp: int, station_snapshot: dict[str, dict[str, float]]
    ) -> list[dict[str, Any]]:
        if not self._is_fitted:
            raise RuntimeError(f"MLIncidentDetector('{self.name}') must be fitted before detection.")

        lag1 = self._snap_history[-1] if len(self._snap_history) >= 1 else station_snapshot
        lag2 = self._snap_history[-2] if len(self._snap_history) >= 2 else lag1
        self._snap_history.append(station_snapshot)

        feat_rows = [
            build_pair_feature_dict(
                station_snapshot[up_s],
                station_snapshot[down_s],
                lag1[up_s],
                lag2[up_s],
                lag1[down_s],
                lag2[down_s],
            )
            for _, up_s, down_s in STATION_PAIRS
        ]
        X_step = pd.DataFrame(feat_rows, columns=FEATURE_COLUMNS)
        probs = self.pipeline.predict_proba(X_step)[:, 1]

        outputs: list[dict[str, Any]] = []
        for idx, (pair_id, _, _) in enumerate(STATION_PAIRS):
            score = float(probs[idx])
            if score >= self.threshold:
                self._consec_hits[pair_id] += 1
            else:
                self._consec_hits[pair_id] = 0

            if self._consec_hits[pair_id] >= self.persistence_steps:
                alarm_state = 2
            elif self._consec_hits[pair_id] == 1:
                alarm_state = 1
            else:
                alarm_state = 0

            outputs.append(
                {
                    "pair_id": pair_id,
                    "alarm_state": alarm_state,
                    "pred_incident": 1 if alarm_state == 2 else 0,
                    "score": round(score, 4),
                }
            )
        return outputs
