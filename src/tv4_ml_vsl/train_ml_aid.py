"""CLI pipeline for TV 4 ML AID training, LOSO evaluation, and feature importance."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

from src.common.schemas import (
    validate_ground_truth,
    validate_predictions,
    validate_sensor_data,
)
from src.tv4_ml_vsl.features import FEATURE_COLUMNS, extract_pair_features
from src.tv4_ml_vsl.ml_models import MLIncidentDetector, evaluate_leave_one_scenario_out


def compute_feature_importance(
    detector: MLIncidentDetector,
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    random_state: int = 42,
    n_repeats: int = 5,
) -> pd.DataFrame:
    """Compute feature importance for a fitted RF or MLP incident detector."""
    estimator = getattr(detector, "_estimator", None)
    is_fitted = bool(getattr(detector, "_is_fitted", False))
    if not is_fitted or estimator is None:
        raise RuntimeError("Detector must be fitted before computing importance.")

    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)

    feat_df = extract_pair_features(sensor_df)
    aligned = feat_df.merge(
        gt_df[["scenario_id", "timestamp", "pair_id", "is_incident"]],
        on=["scenario_id", "timestamp", "pair_id"],
        how="inner",
    )
    if aligned.empty:
        raise ValueError("No aligned rows between sensor features and ground truth.")

    if detector.model_type == "rf":
        importances = estimator.feature_importances_
        rows = [
            {
                "feature": col,
                "importance_mean": float(val),
                "importance_std": 0.0,
                "method": "mdi",
                "model_type": "rf",
            }
            for col, val in zip(FEATURE_COLUMNS, importances, strict=True)
        ]
    else:
        x_mat = aligned[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_vec = aligned["is_incident"].to_numpy(dtype=int)
        scoring = "f1" if len(set(y_vec.tolist())) > 1 else "accuracy"
        perm = permutation_importance(
            estimator,
            x_mat,
            y_vec,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=1,
        )
        rows = [
            {
                "feature": col,
                "importance_mean": float(mean_val),
                "importance_std": float(std_val),
                "method": "permutation",
                "model_type": detector.model_type,
            }
            for col, mean_val, std_val in zip(
                FEATURE_COLUMNS,
                perm.importances_mean,
                perm.importances_std,
                strict=True,
            )
        ]

    result = pd.DataFrame(rows)
    return result.sort_values(
        by=["importance_mean", "feature"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def run_training_pipeline(
    sensor_csv: Path,
    gt_csv: Path,
    output_dir: Path,
    models_dir: Path,
    threshold: float = 0.5,
    persistence_steps: int = 2,
    random_state: int = 42,
    n_repeats: int = 5,
) -> dict[str, Path]:
    """Run LOSO evaluation for MLP and RF, save model bundle and feature importance."""
    sensor_df = pd.read_csv(sensor_csv)
    gt_df = pd.read_csv(gt_csv)
    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)

    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    mlp_preds = evaluate_leave_one_scenario_out(
        model_type="mlp",
        sensor_df=sensor_df,
        gt_df=gt_df,
        threshold=threshold,
        persistence_steps=persistence_steps,
        random_state=random_state,
    )
    validate_predictions(mlp_preds)
    mlp_pred_path = output_dir / "predictions_mlp.csv"
    mlp_preds.to_csv(mlp_pred_path, index=False)

    rf_preds = evaluate_leave_one_scenario_out(
        model_type="rf",
        sensor_df=sensor_df,
        gt_df=gt_df,
        threshold=threshold,
        persistence_steps=persistence_steps,
        random_state=random_state,
    )
    validate_predictions(rf_preds)
    rf_pred_path = output_dir / "predictions_rf.csv"
    rf_preds.to_csv(rf_pred_path, index=False)

    mlp_detector = MLIncidentDetector(
        model_type="mlp",
        threshold=threshold,
        persistence_steps=persistence_steps,
        random_state=random_state,
    ).fit(sensor_df, gt_df)
    mlp_model_path = models_dir / "mlp_model.joblib"
    mlp_detector.save(mlp_model_path)

    version_path = models_dir / "sklearn_version.txt"
    version_path.write_text(f"{sklearn.__version__}\n", encoding="utf-8")

    rf_detector = MLIncidentDetector(
        model_type="rf",
        threshold=threshold,
        persistence_steps=persistence_steps,
        random_state=random_state,
    ).fit(sensor_df, gt_df)

    rf_imp = compute_feature_importance(
        rf_detector,
        sensor_df,
        gt_df,
        random_state=random_state,
        n_repeats=n_repeats,
    )
    mlp_imp = compute_feature_importance(
        mlp_detector,
        sensor_df,
        gt_df,
        random_state=random_state,
        n_repeats=n_repeats,
    )
    fi_df = pd.concat([rf_imp, mlp_imp], ignore_index=True)
    fi_path = output_dir / "feature_importance_ml.csv"
    fi_df.to_csv(fi_path, index=False)

    return {
        "predictions_mlp": mlp_pred_path,
        "predictions_rf": rf_pred_path,
        "mlp_model": mlp_model_path,
        "sklearn_version": version_path,
        "feature_importance": fi_path,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build argument parser for TV 4 ML AID training CLI."""
    parser = argparse.ArgumentParser(
        description="Run TV 4 LOSO ML evaluation, model export, and feature importance."
    )
    parser.add_argument(
        "--sensor-csv",
        type=Path,
        default=Path("data/processed/sensor_data.csv"),
        help="Path to processed sensor_data.csv.",
    )
    parser.add_argument(
        "--gt-csv",
        type=Path,
        default=Path("data/processed/ground_truth.csv"),
        help="Path to processed ground_truth.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/outputs"),
        help="Directory for predictions and feature importance CSVs.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory for mlp_model.joblib and sklearn_version.txt.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--persistence-steps", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-repeats", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for TV 4 ML AID training pipeline."""
    args = build_arg_parser().parse_args(argv)
    artifacts = run_training_pipeline(
        sensor_csv=args.sensor_csv,
        gt_csv=args.gt_csv,
        output_dir=args.output_dir,
        models_dir=args.models_dir,
        threshold=args.threshold,
        persistence_steps=args.persistence_steps,
        random_state=args.random_state,
        n_repeats=args.n_repeats,
    )
    for name, path in artifacts.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
