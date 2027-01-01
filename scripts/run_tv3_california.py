"""CLI pipeline for TV3 California AID: split by scenario_id, grid search, and export outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.tv3_california.algorithms import (
    California7Detector,
    California8Detector,
    CaliforniaOriginalDetector,
)
from src.tv3_california.grid_search import grid_search_california
from src.tv5_eval_dashboard.metrics import compute_aid_metrics

_DETECTOR_REGISTRY = {
    "cal_orig": CaliforniaOriginalDetector,
    "cal_7": California7Detector,
    "cal_8": California8Detector,
}


def split_by_scenario(
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Split sensor and ground-truth DataFrames by scenario_id to prevent data leakage."""
    scenarios = sorted(set(sensor_df["scenario_id"].unique()) & set(gt_df["scenario_id"].unique()))
    if len(scenarios) < 2:
        raise ValueError(f"Need at least 2 common scenarios to split, got {len(scenarios)}")

    rng = pd.Series(scenarios).sample(frac=1.0, random_state=seed).tolist()
    n_test = max(1, int(round(len(rng) * test_ratio)))
    test_ids = sorted(rng[:n_test])
    train_ids = sorted(rng[n_test:])

    train_sensor = sensor_df[sensor_df["scenario_id"].isin(train_ids)].reset_index(drop=True)
    test_sensor = sensor_df[sensor_df["scenario_id"].isin(test_ids)].reset_index(drop=True)
    train_gt = gt_df[gt_df["scenario_id"].isin(train_ids)].reset_index(drop=True)
    test_gt = gt_df[gt_df["scenario_id"].isin(test_ids)].reset_index(drop=True)
    return train_sensor, test_sensor, train_gt, test_gt, train_ids, test_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TV3 California AID grid search and export predictions.")
    parser.add_argument("--sensor", type=Path, default=Path("data/processed/sensor_data.csv"))
    parser.add_argument("--gt", type=Path, default=Path("data/processed/ground_truth.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/outputs"))
    parser.add_argument("--test-ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sensor_df = pd.read_csv(args.sensor)
    gt_df = pd.read_csv(args.gt)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_sensor, test_sensor, train_gt, test_gt, train_ids, test_ids = split_by_scenario(
        sensor_df, gt_df, test_ratio=args.test_ratio, seed=args.seed
    )
    print(f"Train scenarios ({len(train_ids)}): {train_ids}")
    print(f"Test  scenarios ({len(test_ids)}): {test_ids}\n")

    summary: dict[str, dict] = {}
    for variant in ("cal_orig", "cal_7", "cal_8"):
        print(f"=== Running grid search for {variant} ===")
        gs_df = grid_search_california(train_sensor, train_gt, variant=variant)
        gs_df.to_csv(args.out_dir / f"grid_search_{variant}.csv", index=False)

        best = gs_df.iloc[0]
        t1, t2, t3 = float(best["T1"]), float(best["T2"]), float(best["T3"])
        detector = _DETECTOR_REGISTRY[variant](t1=t1, t2=t2, t3=t3)

        # Predict on test split and evaluate
        test_pred = detector.detect_batch(test_sensor)
        test_metrics = compute_aid_metrics(test_gt, test_pred)

        # Export predictions on test split
        pred_path = args.out_dir / f"predictions_{variant}.csv"
        test_pred.to_csv(pred_path, index=False)

        summary[variant] = {
            "best_params": {"T1": t1, "T2": t2, "T3": t3},
            "train_metrics": {
                "DR_pct": float(best["DR_pct"]),
                "FAR_pct": float(best["FAR_pct"]),
                "MTTD_s": None if pd.isna(best["MTTD_s"]) else float(best["MTTD_s"]),
                "PI": float(best["PI"]),
            },
            "test_metrics": test_metrics,
        }
        print(
            f"  Best (T1={t1}, T2={t2}, T3={t3}) | "
            f"Train PI={best['PI']:.4f} | "
            f"Test DR={test_metrics['DR_pct']:.2f}%, FAR={test_metrics['FAR_pct']:.2f}%, "
            f"MTTD={test_metrics['MTTD_s']}, PI={test_metrics['PI']:.4f}\n"
        )

    cal8_params = {
        "variant": "cal_8",
        "T1": summary["cal_8"]["best_params"]["T1"],
        "T2": summary["cal_8"]["best_params"]["T2"],
        "T3": summary["cal_8"]["best_params"]["T3"],
        "train_scenarios": train_ids,
        "test_scenarios": test_ids,
        "train_metrics": summary["cal_8"]["train_metrics"],
        "test_metrics": summary["cal_8"]["test_metrics"],
    }
    params_path = args.out_dir / "cal8_params.json"
    params_path.write_text(json.dumps(cal8_params, indent=2), encoding="utf-8")

    print(f"Saved: {params_path}")
    print(f"Saved: {args.out_dir}/predictions_cal_orig.csv, predictions_cal_7.csv, predictions_cal_8.csv")


if __name__ == "__main__":
    main()
