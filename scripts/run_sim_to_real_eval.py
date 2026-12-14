"""Sim-to-Real evaluation runner: compare SUMO-tuned Cal #8 vs. SUMO-trained MLP on CCTV CSV.

Usage:
    python scripts/run_sim_to_real_eval.py ^
        --video-csv data/processed/video_sensor_data.csv ^
        --cal8-json data/outputs/cal8_params.json ^
        --mlp-joblib data/outputs/mlp_model.joblib ^
        --out-dir data/outputs/sim_to_real
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.schemas import validate_predictions, validate_sensor_data  # noqa: E402
from src.tv3_california.algorithms import California8Detector  # noqa: E402
from src.tv4_ml_vsl.ml_models import MLIncidentDetector  # noqa: E402
from src.tv4_ml_vsl.vsl_controller import RuleBasedVSLController  # noqa: E402


def _build_advisory_vsl_rows(pred_df: pd.DataFrame, detector_label: str) -> list[dict[str, object]]:
    """Generate Advisory VSL recommendations (100 -> 80 -> 60 km/h) from video detections."""
    rows: list[dict[str, object]] = []
    for scenario_id, group in pred_df.groupby("scenario_id", sort=True):
        vsl = RuleBasedVSLController()
        for timestamp, ts_group in group.groupby("timestamp", sort=True):
            pair_alarms = ts_group[["pair_id", "alarm_state", "pred_incident", "score"]].to_dict(
                orient="records"
            )
            active_count = int((ts_group["pred_incident"] == 1).sum())
            speeds = vsl.compute_speed_limits(int(timestamp), pair_alarms, {})
            max_score = float(ts_group["score"].max())
            rows.append(
                {
                    "scenario_id": str(scenario_id),
                    "timestamp": int(timestamp),
                    "model_name": detector_label,
                    "active_incident": int(active_count > 0),
                    "advisory_vsl_s00_kmh": float(speeds["S00"]),
                    "score": max_score,
                }
            )
    return rows


def run_sim_to_real_comparison(
    video_sensor_df: pd.DataFrame,
    cal8_detector: California8Detector,
    mlp_detector: MLIncidentDetector,
    output_dir: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Run California #8 and MLP in parallel on CCTV virtual-loop data + Advisory VSL."""
    validate_sensor_data(video_sensor_df)

    pred_cal8 = cal8_detector.detect_batch(video_sensor_df)
    pred_mlp = mlp_detector.detect_batch(video_sensor_df)
    validate_predictions(pred_cal8)
    validate_predictions(pred_mlp)

    advisory_rows = _build_advisory_vsl_rows(pred_cal8, "cal_8") + _build_advisory_vsl_rows(
        pred_mlp, mlp_detector.name
    )
    advisory_vsl_df = (
        pd.DataFrame(advisory_rows)
        .sort_values(by=["scenario_id", "timestamp", "model_name"], kind="mergesort")
        .reset_index(drop=True)
    )

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        pred_cal8.to_csv(out / "predictions_video_cal_8.csv", index=False)
        pred_mlp.to_csv(out / "predictions_video_mlp.csv", index=False)
        advisory_vsl_df.to_csv(out / "advisory_vsl_video.csv", index=False)

    return {
        "pred_cal8": pred_cal8,
        "pred_mlp": pred_mlp,
        "advisory_vsl": advisory_vsl_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Sim-to-Real AID comparison (Cal #8 vs. MLP) on CCTV virtual-loop CSV."
    )
    parser.add_argument("--video-csv", required=True, help="Path to video_sensor_data.csv")
    parser.add_argument("--cal8-json", required=True, help="Path to saved cal8_params.json")
    parser.add_argument("--mlp-joblib", required=True, help="Path to saved mlp_model.joblib")
    parser.add_argument(
        "--out-dir",
        default="data/outputs/sim_to_real",
        help="Directory to write comparison CSV outputs",
    )
    args = parser.parse_args()

    video_df = pd.read_csv(args.video_csv)
    cal8 = California8Detector.load_thresholds(args.cal8_json)
    mlp = MLIncidentDetector.load(args.mlp_joblib)

    results = run_sim_to_real_comparison(video_df, cal8, mlp, output_dir=args.out_dir)
    print(
        f"Sim-to-Real complete: cal_8 alarms={int(results['pred_cal8']['pred_incident'].sum())}, "
        f"mlp alarms={int(results['pred_mlp']['pred_incident'].sum())} -> saved to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
