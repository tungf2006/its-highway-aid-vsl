"""End-to-End Offline Demo Pipeline (Mock Data -> TV 3 California -> TV 4 ML -> TV 5 Metrics).

Run from project root:
    python scripts/run_pipeline_demo.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import OUTPUT_DATA_DIR, PROCESSED_DATA_DIR
from src.common.mock_data import save_mock_datasets
from src.tv3_california import California7Detector, California8Detector, CaliforniaOriginalDetector
from src.tv4_ml_vsl import MLIncidentDetector
from src.tv5_eval_dashboard import compute_aid_metrics, compute_vsl_kpi_summary


def run_leave_one_scenario_out_ml(
    model_type: str, sensor_df: pd.DataFrame, gt_df: pd.DataFrame
) -> pd.DataFrame:
    """Evaluate ML detector with strict scenario-level split (zero time-series data leakage)."""
    scenarios = sensor_df["scenario_id"].unique().tolist()
    fold_preds: list[pd.DataFrame] = []
    for test_sc in scenarios:
        train_s = sensor_df[sensor_df["scenario_id"] != test_sc]
        train_g = gt_df[gt_df["scenario_id"] != test_sc]
        test_s = sensor_df[sensor_df["scenario_id"] == test_sc]

        model = MLIncidentDetector(model_type=model_type, random_state=42)
        model.fit(train_s, train_g)
        fold_preds.append(model.detect_batch(test_s))

    return pd.concat(fold_preds, ignore_index=True)


def main() -> None:
    print("=== [1/4] Generating Schema-Validated Mock Datasets ===")
    sensor_path, gt_path, vsl_path = save_mock_datasets(PROCESSED_DATA_DIR, OUTPUT_DATA_DIR)
    sensor_df = pd.read_csv(sensor_path)
    gt_df = pd.read_csv(gt_path)
    vsl_df = pd.read_csv(vsl_path)
    print(f"    Loaded sensor_data: {len(sensor_df)} rows | ground_truth: {len(gt_df)} rows")

    print("\n=== [2/4] Running TV 3 California Detectors (Orig, #7, #8) ===")
    metrics_rows: list[dict] = []
    for detector in (
        CaliforniaOriginalDetector(),
        California7Detector(),
        California8Detector(),
    ):
        pred_df = detector.detect_batch(sensor_df)
        out_path = OUTPUT_DATA_DIR / f"predictions_{detector.name}.csv"
        pred_df.to_csv(out_path, index=False)
        metrics_rows.append(compute_aid_metrics(gt_df, pred_df))

    print("=== [3/4] Running TV 4 ML Benchmark (RF & MLP — Leave-One-Scenario-Out) ===")
    for model_type in ("rf", "mlp"):
        pred_df = run_leave_one_scenario_out_ml(model_type, sensor_df, gt_df)
        out_path = OUTPUT_DATA_DIR / f"predictions_{model_type}.csv"
        pred_df.to_csv(out_path, index=False)
        metrics_rows.append(compute_aid_metrics(gt_df, pred_df))

    print("\n=== [4/4] TV 5 Evaluation Summary ===")
    summary_df = pd.DataFrame(metrics_rows)
    summary_path = OUTPUT_DATA_DIR / "metrics_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(summary_df.to_string(index=False))

    vsl_kpi = compute_vsl_kpi_summary(vsl_df)
    print("\n=== VSL Control Effectiveness (Mock Closed-loop Comparison) ===")
    for k, v in vsl_kpi.items():
        print(f"    {k}: {v}")
    print(f"\n[DONE] Ready to launch Dashboard: streamlit run src/tv5_eval_dashboard/app.py")


if __name__ == "__main__":
    main()
