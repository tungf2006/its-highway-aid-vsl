"""Real-data TV 5 evaluation runner: validate CSVs, compute metrics, segments, and VSL KPIs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import OUTPUT_DATA_DIR, PROCESSED_DATA_DIR, load_config  # noqa: E402
from src.common.schemas import (  # noqa: E402
    validate_ground_truth,
    validate_predictions,
    validate_sensor_data,
    validate_vsl_comparison,
)
from src.tv5_eval_dashboard.manifest import (  # noqa: E402
    build_experiment_manifest,
    write_experiment_manifest,
)
from src.tv5_eval_dashboard.metrics import (  # noqa: E402
    compute_aid_bootstrap_ci,
    compute_pairwise_mcnemar_matrix,
    compute_segmented_aid_metrics,
    compute_vsl_kpi_summary,
    compute_vsl_safety_metrics,
)

CANONICAL_MODELS: tuple[str, ...] = ("cal_orig", "cal_7", "cal_8", "rf", "mlp")
SEGMENTED_COLUMNS: list[str] = [
    "dimension",
    "segment",
    "model_name",
    "total_incidents",
    "detected_incidents",
    "TP",
    "FP",
    "TN",
    "FN",
    "DR_pct",
    "FAR_pct",
    "MTTD_s",
    "PI",
    "ROC_AUC",
    "PR_AUC",
    "wave_false_alarms",
]


def _discover_prediction_files(
    output_dir: Path,
    strict_all_models: bool = False,
) -> list[tuple[str, Path]]:
    """Discover prediction CSVs in output_dir (canonical first, plus extras excluding video)."""
    discovered: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()
    missing_canonical: list[str] = []

    for model_name in CANONICAL_MODELS:
        pred_path = output_dir / f"predictions_{model_name}.csv"
        if pred_path.is_file() and pred_path.stat().st_size > 0:
            discovered.append((model_name, pred_path))
            seen_paths.add(pred_path.resolve())
        else:
            missing_canonical.append(model_name)

    if strict_all_models and missing_canonical:
        raise FileNotFoundError(
            "Missing required canonical prediction CSV(s): "
            + ", ".join(f"predictions_{m}.csv" for m in missing_canonical)
            + f" in {output_dir}"
        )

    for extra_path in sorted(output_dir.glob("predictions_*.csv")):
        if extra_path.name.startswith("predictions_video_"):
            continue
        resolved = extra_path.resolve()
        if resolved in seen_paths or not extra_path.is_file() or extra_path.stat().st_size == 0:
            continue
        model_slug = extra_path.stem.removeprefix("predictions_")
        discovered.append((model_slug, extra_path))
        seen_paths.add(resolved)

    if not discovered:
        raise FileNotFoundError(f"No prediction CSV files (predictions_*.csv) found in {output_dir}")

    return discovered


def run_full_evaluation(
    processed_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
    strict_all_models: bool = False,
) -> dict[str, Any]:
    """Load real team CSVs, validate Data Contracts, and export AID/segmented/VSL reports."""
    proc_path = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    out_path = Path(output_dir) if output_dir is not None else OUTPUT_DATA_DIR

    sensor_path = proc_path / "sensor_data.csv"
    gt_path = proc_path / "ground_truth.csv"
    if not sensor_path.is_file() or sensor_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty sensor_data.csv: {sensor_path}")
    if not gt_path.is_file() or gt_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty ground_truth.csv: {gt_path}")

    out_path.mkdir(parents=True, exist_ok=True)

    sensor_df = pd.read_csv(sensor_path)
    gt_df = pd.read_csv(gt_path, keep_default_na=False)
    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)

    pred_files = _discover_prediction_files(out_path, strict_all_models=strict_all_models)

    overall_rows: list[dict[str, Any]] = []
    segmented_rows: list[dict[str, Any]] = []
    predictions_map: dict[str, pd.DataFrame] = {}

    for _slug, pred_path in pred_files:
        pred_df = pd.read_csv(pred_path)
        validate_predictions(pred_df)
        model_key = str(pred_df["model_name"].iloc[0])
        predictions_map[model_key] = pred_df

        seg_result = compute_segmented_aid_metrics(gt_df, pred_df, sensor_df=sensor_df)
        overall_rows.append(seg_result["overall"])

        for dimension in ("by_scenario_group", "by_incident_type", "by_flow_level"):
            dim_map = seg_result[dimension]
            for segment_name, seg_metrics in dim_map.items():
                segmented_rows.append(
                    {
                        "dimension": dimension,
                        "segment": segment_name,
                        "model_name": seg_metrics["model_name"],
                        "total_incidents": seg_metrics["total_incidents"],
                        "detected_incidents": seg_metrics["detected_incidents"],
                        "TP": seg_metrics["TP"],
                        "FP": seg_metrics["FP"],
                        "TN": seg_metrics["TN"],
                        "FN": seg_metrics["FN"],
                        "DR_pct": seg_metrics["DR_pct"],
                        "FAR_pct": seg_metrics["FAR_pct"],
                        "MTTD_s": seg_metrics["MTTD_s"],
                        "PI": seg_metrics["PI"],
                        "ROC_AUC": seg_metrics["ROC_AUC"],
                        "PR_AUC": seg_metrics["PR_AUC"],
                        "wave_false_alarms": seg_metrics["wave_false_alarms"],
                    }
                )

    summary_df = (
        pd.DataFrame(overall_rows)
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

    if segmented_rows:
        segmented_df = (
            pd.DataFrame(segmented_rows, columns=SEGMENTED_COLUMNS)
            .sort_values(
                by=["dimension", "segment", "PI", "FAR_pct"],
                ascending=[True, True, True, True],
                na_position="last",
                kind="mergesort",
            )
            .reset_index(drop=True)
        )
    else:
        segmented_df = pd.DataFrame(columns=SEGMENTED_COLUMNS)

    segmented_path = out_path / "metrics_segmented.csv"
    segmented_df.to_csv(segmented_path, index=False)

    # Statistical tests (2A): Bootstrap CI & Pairwise McNemar (parameters from highway_config.yaml)
    boot_cfg = load_config().get("evaluation", {}).get("bootstrap", {})
    n_bootstrap = int(boot_cfg.get("n_bootstrap", 500))
    ci_level = float(boot_cfg.get("ci_level", 0.95))
    random_state = int(boot_cfg.get("random_state", 42))
    bootstrap_results = {
        m_name: compute_aid_bootstrap_ci(
            gt_df,
            p_df,
            n_bootstrap=n_bootstrap,
            ci_level=ci_level,
            random_state=random_state,
        )
        for m_name, p_df in predictions_map.items()
    }
    mcnemar_df = compute_pairwise_mcnemar_matrix(gt_df, predictions_map, model_order=CANONICAL_MODELS)
    stats_payload = {
        "bootstrap_ci": bootstrap_results,
        "mcnemar_pairwise": mcnemar_df.to_dict(orient="records"),
    }
    stats_path = out_path / "statistical_tests.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    vsl_path = out_path / "vsl_comparison.csv"
    vsl_df: pd.DataFrame | None = None
    vsl_kpi: dict[str, Any] | None = None
    vsl_kpi_path: Path | None = None
    vsl_safety: dict[str, Any] | None = None
    vsl_safety_path: Path | None = None
    if vsl_path.is_file() and vsl_path.stat().st_size > 0:
        vsl_df = pd.read_csv(vsl_path)
        validate_vsl_comparison(vsl_df)
        vsl_kpi = compute_vsl_kpi_summary(vsl_df)
        vsl_kpi_path = out_path / "vsl_kpi_summary.json"
        vsl_kpi_path.write_text(json.dumps(vsl_kpi, indent=2), encoding="utf-8")
        vsl_safety = compute_vsl_safety_metrics(vsl_df)
        vsl_safety_path = out_path / "vsl_safety_summary.json"
        vsl_safety_path.write_text(json.dumps(vsl_safety, indent=2), encoding="utf-8")

    manifest_payload = build_experiment_manifest(
        processed_dir=proc_path,
        output_dir=out_path,
        sensor_df=sensor_df,
        gt_df=gt_df,
        predictions_map=predictions_map,
        summary_df=summary_df,
        vsl_df=vsl_df,
        vsl_kpi=vsl_kpi,
    )
    manifest_path = write_experiment_manifest(manifest_payload, out_path)

    return {
        "summary_path": summary_path,
        "segmented_path": segmented_path,
        "statistical_tests_path": stats_path,
        "vsl_kpi_path": vsl_kpi_path,
        "vsl_safety_path": vsl_safety_path,
        "manifest_path": manifest_path,
        "metrics_summary": summary_df,
        "metrics_segmented": segmented_df,
        "statistical_tests": stats_payload,
        "vsl_kpi": vsl_kpi,
        "vsl_safety": vsl_safety,
        "manifest": manifest_payload,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run full TV 5 AID & VSL evaluation on real CSV artifacts.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory containing sensor_data.csv and ground_truth.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DATA_DIR,
        help="Directory containing predictions_*.csv and optional vsl_comparison.csv",
    )
    parser.add_argument(
        "--strict-all-models",
        action="store_true",
        help="Require all 5 canonical prediction CSVs (cal_orig, cal_7, cal_8, rf, mlp)",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    result = run_full_evaluation(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        strict_all_models=args.strict_all_models,
    )

    summary_df: pd.DataFrame = result["metrics_summary"]
    segmented_df: pd.DataFrame = result["metrics_segmented"]
    vsl_kpi: dict[str, Any] | None = result["vsl_kpi"]

    print("=== TV 5 Full AID Evaluation Summary (sorted by PI ascending) ===")
    display_cols = [
        c
        for c in [
            "model_name",
            "TP",
            "FP",
            "TN",
            "FN",
            "DR_pct",
            "FAR_pct",
            "MTTD_s",
            "PI",
            "ROC_AUC",
            "PR_AUC",
            "wave_false_alarms",
        ]
        if c in summary_df.columns
    ]
    print(summary_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if not segmented_df.empty:
        print(f"\n=== Segmented Breakdown ({len(segmented_df)} rows -> {result['segmented_path']}) ===")
        seg_cols = ["dimension", "segment", "model_name", "DR_pct", "FAR_pct", "PI", "wave_false_alarms"]
        print(segmented_df[seg_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if vsl_kpi is not None:
        print(f"\n=== VSL Control KPI Summary (-> {result['vsl_kpi_path']}) ===")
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
    else:
        print("\n[Info] vsl_comparison.csv not found; skipped vsl_kpi_summary.json.")

    manifest = result["manifest"]
    print(
        f"\nManifest: {result['manifest_path']} "
        f"| source={manifest['data_source']['label']} "
        f"| git={manifest['git']['short_sha']}"
    )


if __name__ == "__main__":
    main()
