"""CLI pipeline for TV3 California AID using Leave-One-Scenario-Out (LOSO) CV."""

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


def run_loso_for_variant(
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    scenarios: list[str],
    variant: str,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]], dict]:
    """Run Leave-One-Scenario-Out grid search & out-of-fold prediction across all scenarios."""
    oof_preds: list[pd.DataFrame] = []
    fold_params: dict[str, dict[str, float]] = {}

    for idx, test_sc in enumerate(scenarios, start=1):
        train_sensor = sensor_df[sensor_df["scenario_id"] != test_sc].reset_index(drop=True)
        train_gt = gt_df[gt_df["scenario_id"] != test_sc].reset_index(drop=True)
        test_sensor = sensor_df[sensor_df["scenario_id"] == test_sc].reset_index(drop=True)

        gs_df = grid_search_california(train_sensor, train_gt, variant=variant)
        best = gs_df.iloc[0]
        t1, t2, t3 = float(best["T1"]), float(best["T2"]), float(best["T3"])

        detector = _DETECTOR_REGISTRY[variant](t1=t1, t2=t2, t3=t3)
        pred_df = detector.detect_batch(test_sensor)
        oof_preds.append(pred_df)
        fold_params[test_sc] = {"T1": t1, "T2": t2, "T3": t3}
        print(f"  [{variant}] Fold {idx:02d}/{len(scenarios)} ({test_sc}) -> T1={t1}, T2={t2}, T3={t3}")

    full_pred = pd.concat(oof_preds, ignore_index=True)
    eval_gt = gt_df[gt_df["scenario_id"].isin(scenarios)].reset_index(drop=True)
    loso_metrics = compute_aid_metrics(eval_gt, full_pred)
    return full_pred, fold_params, loso_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TV3 California AID with LOSO across all scenarios.")
    parser.add_argument("--sensor", type=Path, default=Path("data/processed/sensor_data.csv"))
    parser.add_argument("--gt", type=Path, default=Path("data/processed/ground_truth.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/outputs"))
    args = parser.parse_args()

    sensor_df = pd.read_csv(args.sensor)
    gt_df = pd.read_csv(args.gt)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = sorted(set(sensor_df["scenario_id"].unique()) & set(gt_df["scenario_id"].unique()))
    print(f"Running LOSO across {len(scenarios)} scenarios: {scenarios}\n")

    summary: dict[str, dict] = {}
    for variant in ("cal_orig", "cal_7", "cal_8"):
        print(f"=== {variant} (LOSO) ===")
        full_pred, fold_params, loso_metrics = run_loso_for_variant(sensor_df, gt_df, scenarios, variant)

        pred_path = args.out_dir / f"predictions_{variant}.csv"
        full_pred.to_csv(pred_path, index=False)

        # Full-data grid search to record single recommended deployment parameter set
        full_gs = grid_search_california(sensor_df, gt_df, variant=variant)
        full_gs.to_csv(args.out_dir / f"grid_search_{variant}.csv", index=False)
        best_full = full_gs.iloc[0]

        summary[variant] = {
            "recommended_params": {
                "T1": float(best_full["T1"]),
                "T2": float(best_full["T2"]),
                "T3": float(best_full["T3"]),
            },
            "loso_metrics": loso_metrics,
            "loso_fold_params": fold_params,
        }
        print(
            f"  => LOSO (15/15 scenarios): DR={loso_metrics['DR_pct']:.2f}%, "
            f"FAR={loso_metrics['FAR_pct']:.2f}%, MTTD={loso_metrics['MTTD_s']}, "
            f"PI={loso_metrics['PI']:.4f}\n"
        )

    cal8_params = {
        "variant": "cal_8",
        "evaluation_method": "LOSO",
        "n_scenarios": len(scenarios),
        "scenarios": scenarios,
        "T1": summary["cal_8"]["recommended_params"]["T1"],
        "T2": summary["cal_8"]["recommended_params"]["T2"],
        "T3": summary["cal_8"]["recommended_params"]["T3"],
        "loso_metrics": summary["cal_8"]["loso_metrics"],
        "loso_fold_params": summary["cal_8"]["loso_fold_params"],
    }
    params_path = args.out_dir / "cal8_params.json"
    params_path.write_text(json.dumps(cal8_params, indent=2), encoding="utf-8")

    print(f"Saved: {params_path}")
    print(f"Saved: {args.out_dir}/predictions_cal_orig.csv, predictions_cal_7.csv, predictions_cal_8.csv")


if __name__ == "__main__":
    main()
