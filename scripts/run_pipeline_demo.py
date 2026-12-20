"""End-to-end demo runner: mock datasets -> 5 AID models -> metrics & VSL KPI summary."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import (  # noqa: E402
    OUTPUT_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLING_INTERVAL_S,
)
from src.common.mock_data import save_mock_datasets  # noqa: E402
from src.tv3_california.algorithms import (  # noqa: E402
    California7Detector,
    California8Detector,
    CaliforniaOriginalDetector,
)
from src.tv4_ml_vsl.ml_models import evaluate_leave_one_scenario_out  # noqa: E402
from src.tv5_eval_dashboard.manifest import (  # noqa: E402
    build_experiment_manifest,
    write_experiment_manifest,
)
from src.tv5_eval_dashboard.metrics import (  # noqa: E402
    compute_aid_metrics,
    compute_vsl_kpi_summary,
)


def main(
    processed_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
    duration_s: int = 3600,
    interval_s: int = SAMPLING_INTERVAL_S,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate mock data, run 5 AID models, persist predictions & summary metrics."""
    proc_path = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    out_path = Path(output_dir) if output_dir is not None else OUTPUT_DATA_DIR
    proc_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)

    sensor_path, gt_path, vsl_path = save_mock_datasets(
        processed_dir=proc_path,
        output_dir=out_path,
        duration_s=duration_s,
        interval_s=interval_s,
        seed=seed,
    )

    sensor_df = pd.read_csv(sensor_path)
    gt_df = pd.read_csv(gt_path, keep_default_na=False)
    vsl_df = pd.read_csv(vsl_path)

    model_predictions: dict[str, pd.DataFrame] = {
        "cal_orig": CaliforniaOriginalDetector().detect_batch(sensor_df),
        "cal_7": California7Detector().detect_batch(sensor_df),
        "cal_8": California8Detector().detect_batch(sensor_df),
        "rf": evaluate_leave_one_scenario_out("rf", sensor_df, gt_df, random_state=seed),
        "mlp": evaluate_leave_one_scenario_out("mlp", sensor_df, gt_df, random_state=seed),
    }

    metrics_rows: list[dict[str, Any]] = []
    prediction_paths: dict[str, Path] = {}
    for model_name, pred_df in model_predictions.items():
        pred_path = out_path / f"predictions_{model_name}.csv"
        pred_df.to_csv(pred_path, index=False)
        prediction_paths[model_name] = pred_path
        metrics_rows.append(compute_aid_metrics(gt_df, pred_df))

    summary_df = (
        pd.DataFrame(metrics_rows)
        .sort_values(
            by=["PI", "FAR_pct", "MTTD_s"],
            ascending=[True, True, True],
            na_position="last",
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    summary_path = out_path / "metrics_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    vsl_kpi = compute_vsl_kpi_summary(vsl_df)
    manifest = build_experiment_manifest(
        processed_dir=proc_path,
        output_dir=out_path,
        sensor_df=sensor_df,
        gt_df=gt_df,
        predictions_map=model_predictions,
        summary_df=summary_df,
        vsl_df=vsl_df,
        vsl_kpi=vsl_kpi,
    )
    manifest_path = write_experiment_manifest(manifest, out_path)

    print("=== ITS Highway AID Benchmark Summary (sorted by PI ascending) ===")
    display_cols = [
        "model_name",
        "DR_pct",
        "FAR_pct",
        "MTTD_s",
        "PI",
        "ROC_AUC",
        "wave_false_alarms",
    ]
    print(summary_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== VSL Control KPI Summary (Baseline vs VSL Enabled) ===")
    print(
        f"Total Delay   : {vsl_kpi['delay_no_vsl_veh_hr']:.2f} -> "
        f"{vsl_kpi['delay_vsl_veh_hr']:.2f} veh-hr "
        f"(-{vsl_kpi['delay_reduction_pct']:.2f}%)"
    )
    print(
        f"Hard Braking  : {vsl_kpi['hard_braking_no_vsl']} -> "
        f"{vsl_kpi['hard_braking_vsl']} events "
        f"(-{vsl_kpi['hard_braking_reduction_pct']:.2f}%)"
    )
    print(
        f"Max Queue     : {vsl_kpi['max_queue_no_vsl_m']:.1f} -> "
        f"{vsl_kpi['max_queue_vsl_m']:.1f} m "
        f"(-{vsl_kpi['max_queue_reduction_pct']:.2f}%)"
    )

    return {
        "sensor_path": sensor_path,
        "gt_path": gt_path,
        "vsl_path": vsl_path,
        "prediction_paths": prediction_paths,
        "summary_path": summary_path,
        "manifest_path": manifest_path,
        "metrics_summary": summary_df,
        "vsl_kpi": vsl_kpi,
        "manifest": manifest,
    }


if __name__ == "__main__":
    main()
