"""Cached data loaders, Sim-to-Real helpers, and causal VSL timeline builders (TV 5)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.common.config import OUTPUT_DATA_DIR, PROCESSED_DATA_DIR, STATION_IDS
from src.tv2_sensor_pipeline.video_virtual_loop import (
    FrameDetection,
    VirtualLoopAggregator,
    VirtualLoopZone,
)
from src.tv3_california.algorithms import California8Detector
from src.tv4_ml_vsl.vsl_controller import RuleBasedVSLController
from src.tv5_eval_dashboard.alarm_console import build_alarm_event_log
from src.tv5_eval_dashboard.calibration import (
    compute_calibration_metrics,
    optimize_decision_threshold,
)
from src.tv5_eval_dashboard.drift import compute_traffic_distribution_shift
from src.tv5_eval_dashboard.error_analysis import (
    extract_failure_cases,
    summarize_failure_taxonomy,
)
from src.tv5_eval_dashboard.manifest import (
    MANIFEST_FILENAME,
    SOURCE_METADATA_FILENAME,
    evaluate_data_health,
)
from src.tv5_eval_dashboard.metrics import (
    compute_aid_bootstrap_ci,
    compute_fundamental_diagram_stats,
    compute_pairwise_mcnemar_matrix,
    compute_segmented_aid_metrics,
)
from src.tv5_eval_dashboard.theme import MODEL_ORDER
from src.tv5_eval_dashboard.what_if import (
    evaluate_california_what_if,
    evaluate_ml_threshold_what_if,
)
from src.tv5_eval_dashboard.xai import compute_ml_feature_importance


def resolve_data_dirs() -> tuple[Path, Path]:
    """Resolve processed and output directories with optional env var overrides."""
    processed_env = os.environ.get("ITS_PROCESSED_DIR")
    output_env = os.environ.get("ITS_OUTPUT_DIR")
    processed_dir = Path(processed_env) if processed_env else PROCESSED_DATA_DIR
    output_dir = Path(output_env) if output_env else OUTPUT_DATA_DIR
    return processed_dir, output_dir


def compute_files_signature(paths: Sequence[Path]) -> tuple[tuple[str, int, int], ...]:
    """Build an mtime/size signature tuple so Streamlit cache invalidates when CSVs change."""
    sig: list[tuple[str, int, int]] = []
    for path in paths:
        if path.is_file():
            stat = path.stat()
            sig.append((str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size)))
    return tuple(sorted(sig))


_CSV_READ_ERRORS = (
    pd.errors.EmptyDataError,
    pd.errors.ParserError,
    UnicodeDecodeError,
    OSError,
)


def _required_dataset_paths(processed_dir: Path, output_dir: Path | None = None) -> list[Path]:
    """Return canonical required CSV paths for dataset loading and safety checks."""
    paths = [
        processed_dir / "sensor_data.csv",
        processed_dir / "ground_truth.csv",
    ]
    if output_dir is not None:
        paths.extend(
            [
                output_dir / "vsl_comparison.csv",
                output_dir / "metrics_summary.csv",
                *(output_dir / f"predictions_{m}.csv" for m in MODEL_ORDER),
            ]
        )
    return paths


def find_corrupt_or_nonempty_required_files(
    processed_dir: Path,
    output_dir: Path | None = None,
) -> list[Path]:
    """Return existing non-empty (size > 0) required CSV files across data dirs."""
    return [
        p for p in _required_dataset_paths(processed_dir, output_dir) if p.is_file() and p.stat().st_size > 0
    ]


def find_unreadable_csv_files(paths: Sequence[Path]) -> list[Path]:
    """Return subset of CSV paths that fail to parse or decode cleanly."""
    unreadable: list[Path] = []
    for path in paths:
        try:
            pd.read_csv(path)
        except _CSV_READ_ERRORS:
            unreadable.append(path)
    return unreadable


@st.cache_data(max_entries=16, show_spinner=False)
def _load_datasets_cached(
    processed_dir_str: str,
    output_dir_str: str,
    file_sig: tuple[tuple[str, int, int], ...],
) -> (
    tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
        dict[str, pd.DataFrame],
    ]
    | None
):
    """Internal cached CSV loader keyed on directory paths and file mtime/size signature."""
    del file_sig  # Participates solely in the cache key.
    processed_dir = Path(processed_dir_str)
    output_dir = Path(output_dir_str)

    sensor_path = processed_dir / "sensor_data.csv"
    gt_path = processed_dir / "ground_truth.csv"
    vsl_path = output_dir / "vsl_comparison.csv"
    summary_path = output_dir / "metrics_summary.csv"

    required_files = [sensor_path, gt_path, vsl_path, summary_path]
    if any(not p.is_file() or p.stat().st_size == 0 for p in required_files):
        return None

    try:
        predictions: dict[str, pd.DataFrame] = {}
        for model_name in MODEL_ORDER:
            pred_path = output_dir / f"predictions_{model_name}.csv"
            if pred_path.is_file() and pred_path.stat().st_size > 0:
                predictions[model_name] = pd.read_csv(pred_path)

        if not predictions:
            return None

        sensor_df = pd.read_csv(sensor_path)
        gt_df = pd.read_csv(gt_path, keep_default_na=False)
        vsl_df = pd.read_csv(vsl_path)
        summary_df = pd.read_csv(summary_path)
    except _CSV_READ_ERRORS:
        return None

    return sensor_df, gt_df, vsl_df, summary_df, predictions


def load_datasets(
    processed_dir: Path,
    output_dir: Path,
) -> (
    tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
        dict[str, pd.DataFrame],
    ]
    | None
):
    """Load required CSV artifacts with mtime-aware caching; return None if missing."""
    required_files = [
        processed_dir / "sensor_data.csv",
        processed_dir / "ground_truth.csv",
        output_dir / "vsl_comparison.csv",
        output_dir / "metrics_summary.csv",
    ]
    if any(not p.is_file() or p.stat().st_size == 0 for p in required_files):
        return None

    pred_paths = [output_dir / f"predictions_{m}.csv" for m in MODEL_ORDER]
    file_sig = compute_files_signature([*required_files, *pred_paths])
    return _load_datasets_cached(str(processed_dir), str(output_dir), file_sig)


def compute_gantry_timeline(
    scenario_sensor_df: pd.DataFrame,
    scenario_pred_df: pd.DataFrame,
) -> dict[int, dict[str, float]]:
    """Run RuleBasedVSLController once across all sorted scenario timestamps."""
    controller = RuleBasedVSLController()
    if scenario_sensor_df.empty:
        return {}

    pred_by_ts: dict[int, list[dict[str, Any]]] = {}
    if not scenario_pred_df.empty:
        pred_by_ts = {
            int(ts): grp[["pair_id", "alarm_state", "pred_incident"]].to_dict("records")
            for ts, grp in scenario_pred_df.groupby("timestamp", sort=True)
        }

    timeline: dict[int, dict[str, float]] = {}
    for ts, grp in scenario_sensor_df.groupby("timestamp", sort=True):
        ts_int = int(ts)
        snapshot = {
            str(row["station_id"]): {
                "flow_vph": float(row["flow_vph"]),
                "speed_kmh": float(row["speed_kmh"]),
                "occupancy_pct": float(row["occupancy_pct"]),
            }
            for _, row in grp.iterrows()
        }
        alarms = pred_by_ts.get(ts_int, [])
        limits = controller.compute_speed_limits(ts_int, alarms, snapshot)
        timeline[ts_int] = {sid: float(limits.get(sid, 100.0)) for sid in STATION_IDS}
    return timeline


@st.cache_data(max_entries=64, show_spinner=False)
def get_cached_gantry_timeline(
    scenario_sensor_df: pd.DataFrame,
    scenario_pred_df: pd.DataFrame,
) -> dict[int, dict[str, float]]:
    """Cached wrapper around compute_gantry_timeline for instant O(1) replay frames."""
    return compute_gantry_timeline(scenario_sensor_df, scenario_pred_df)


def compute_gantry_speeds_at_timestamp(
    scenario_sensor_df: pd.DataFrame,
    scenario_pred_df: pd.DataFrame,
    selected_ts: int,
    *,
    timeline: dict[int, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Return S00..S10 gantry speed limits at the latest timestamp <= selected_ts."""
    resolved_timeline = (
        timeline if timeline is not None else compute_gantry_timeline(scenario_sensor_df, scenario_pred_df)
    )
    if not resolved_timeline:
        return {sid: 100.0 for sid in STATION_IDS}

    eligible = [ts for ts in resolved_timeline if ts <= int(selected_ts)]
    if not eligible:
        return {sid: 100.0 for sid in STATION_IDS}
    latest_ts = max(eligible)
    return dict(resolved_timeline[latest_ts])


def build_segmented_dataframe(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    sensor_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build multi-model segmented AID metrics table across behavior, incident type, and flow."""
    safe_sensor: pd.DataFrame | None = None
    if sensor_df is not None:
        gt_scns = set(gt_df["scenario_id"].astype(str).unique().tolist())
        sensor_scns = set(sensor_df["scenario_id"].astype(str).unique().tolist())
        if sensor_scns == gt_scns:
            safe_sensor = sensor_df

    rows: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        if model_name not in predictions:
            continue
        seg_res = compute_segmented_aid_metrics(
            gt_df,
            predictions[model_name],
            sensor_df=safe_sensor,
        )
        for dimension in ("by_scenario_group", "by_incident_type", "by_flow_level"):
            for segment_name, seg_metrics in seg_res[dimension].items():
                rows.append(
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
    return pd.DataFrame(rows)


@st.cache_data(max_entries=16, show_spinner=False)
def get_cached_segmented_dataframe(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    sensor_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Cached wrapper around build_segmented_dataframe."""
    return build_segmented_dataframe(gt_df, predictions, sensor_df=sensor_df)


def build_demo_sim_to_real_bundle() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate a deterministic 300s (10-bucket) CCTV virtual-loop demo trace for Tab 4."""
    up_zone = VirtualLoopZone(station_id="S00", x1=0.10, y1=0.60, x2=0.80, y2=0.85)
    down_zone = VirtualLoopZone(station_id="S01", x1=0.20, y1=0.25, x2=0.75, y2=0.45)
    emg_zone = VirtualLoopZone(station_id="S00", x1=0.82, y1=0.60, x2=0.98, y2=0.85)

    agg = VirtualLoopAggregator(
        scenario_id="demo_cctv_hcm_ltdg",
        upstream_zone=up_zone,
        downstream_zone=down_zone,
        emergency_zone=emg_zone,
        fps=1.0,
    )
    for sec in range(300):
        dets: list[FrameDetection] = []
        if sec < 90 or sec >= 240:
            if sec % 10 == 0:
                dets.append(FrameDetection(track_id=sec + 1, cx_norm=0.45, cy_norm=0.70, speed_kmh=94.0))
                dets.append(FrameDetection(track_id=sec + 1000, cx_norm=0.45, cy_norm=0.35, speed_kmh=95.0))
        else:
            dets.append(
                FrameDetection(track_id=2000 + (sec // 5), cx_norm=0.45, cy_norm=0.72, speed_kmh=19.0)
            )
            if sec % 12 == 0:
                dets.append(FrameDetection(track_id=5000 + sec, cx_norm=0.90, cy_norm=0.72, speed_kmh=42.0))
            if sec % 15 == 0:
                dets.append(FrameDetection(track_id=3000 + sec, cx_norm=0.45, cy_norm=0.35, speed_kmh=89.0))
        agg.update_frame(sec, dets)

    video_df = agg.to_dataframe()
    cal8 = California8Detector()
    pred_cal8 = cal8.detect_batch(video_df)

    mlp_rows: list[dict[str, Any]] = []
    streak = 0
    for ts, grp in video_df.groupby("timestamp", sort=True):
        s00 = grp[grp["station_id"] == "S00"].iloc[0]
        s01 = grp[grp["station_id"] == "S01"].iloc[0]
        occ_diff = max(0.0, float(s00["occupancy_pct"]) - float(s01["occupancy_pct"]))
        spd_drop = max(0.0, (100.0 - float(s00["speed_kmh"])) / 100.0)
        emg_boost = min(0.18, float(s00["emergency_lane_flow_vph"]) / 1000.0)
        score = float(min(0.99, max(0.02, 0.55 * (occ_diff / 100.0) + 0.35 * spd_drop + emg_boost)))
        if score >= 0.5:
            streak += 1
            alarm_state = 2 if streak >= 2 else 1
        else:
            streak = 0
            alarm_state = 0
        mlp_rows.append(
            {
                "scenario_id": str(s00["scenario_id"]),
                "timestamp": int(ts),
                "pair_id": "P00",
                "model_name": "mlp",
                "alarm_state": alarm_state,
                "pred_incident": 1 if alarm_state == 2 else 0,
                "score": score,
            }
        )
    pred_mlp = pd.DataFrame(mlp_rows)

    advisory_rows: list[dict[str, Any]] = []
    for label, p_df in (("cal_8", pred_cal8), ("mlp", pred_mlp)):
        vsl = RuleBasedVSLController()
        for ts, ts_grp in p_df.groupby("timestamp", sort=True):
            alarms = ts_grp[["pair_id", "alarm_state", "pred_incident", "score"]].to_dict(orient="records")
            speeds = vsl.compute_speed_limits(int(ts), alarms, {})
            advisory_rows.append(
                {
                    "scenario_id": str(ts_grp["scenario_id"].iloc[0]),
                    "timestamp": int(ts),
                    "model_name": label,
                    "active_incident": int((ts_grp["pred_incident"] == 1).sum() > 0),
                    "advisory_vsl_s00_kmh": float(speeds["S00"]),
                    "score": float(ts_grp["score"].max()),
                }
            )
    advisory_df = pd.DataFrame(advisory_rows)
    return video_df, pred_cal8, pred_mlp, advisory_df


@st.cache_data(max_entries=16, show_spinner=False)
def _load_sim_to_real_cached(
    processed_dir_str: str,
    output_dir_str: str,
    file_sig: tuple[tuple[str, int, int], ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    del file_sig
    processed_dir = Path(processed_dir_str)
    output_dir = Path(output_dir_str)
    s2r_dir = output_dir / "sim_to_real"
    video_csv = processed_dir / "video_sensor_data.csv"
    cal8_csv = s2r_dir / "predictions_video_cal_8.csv"
    mlp_csv = s2r_dir / "predictions_video_mlp.csv"
    vsl_csv = s2r_dir / "advisory_vsl_video.csv"

    if all(p.is_file() and p.stat().st_size > 0 for p in (video_csv, cal8_csv, mlp_csv, vsl_csv)):
        try:
            return (
                pd.read_csv(video_csv),
                pd.read_csv(cal8_csv),
                pd.read_csv(mlp_csv),
                pd.read_csv(vsl_csv),
                True,
            )
        except _CSV_READ_ERRORS:
            pass

    video_df, pred_cal8, pred_mlp, advisory_df = build_demo_sim_to_real_bundle()
    return video_df, pred_cal8, pred_mlp, advisory_df, False


def load_sim_to_real_bundle(
    processed_dir: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Load real Sim-to-Real CCTV CSV outputs if present; otherwise return demo trace."""
    s2r_dir = output_dir / "sim_to_real"
    candidate_paths = (
        processed_dir / "video_sensor_data.csv",
        s2r_dir / "predictions_video_cal_8.csv",
        s2r_dir / "predictions_video_mlp.csv",
        s2r_dir / "advisory_vsl_video.csv",
    )
    if all(p.is_file() and p.stat().st_size > 0 for p in candidate_paths):
        file_sig = compute_files_signature(candidate_paths)
        return _load_sim_to_real_cached(str(processed_dir), str(output_dir), file_sig)
    video_df, pred_cal8, pred_mlp, advisory_df = build_demo_sim_to_real_bundle()
    return video_df, pred_cal8, pred_mlp, advisory_df, False


def filter_sim_to_real_clip(
    video_df: pd.DataFrame,
    pred_cal8: pd.DataFrame,
    pred_mlp: pd.DataFrame,
    adv_vsl_df: pd.DataFrame,
    clip_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filter all Sim-to-Real DataFrames cleanly to a single CCTV clip scenario_id."""
    return (
        video_df[video_df["scenario_id"].astype(str) == clip_id].copy(),
        pred_cal8[pred_cal8["scenario_id"].astype(str) == clip_id].copy(),
        pred_mlp[pred_mlp["scenario_id"].astype(str) == clip_id].copy(),
        adv_vsl_df[adv_vsl_df["scenario_id"].astype(str) == clip_id].copy(),
    )


def build_sim_to_real_detail_table(
    video_clip_df: pd.DataFrame,
    pred_clip_cal8: pd.DataFrame,
    pred_clip_mlp: pd.DataFrame,
) -> pd.DataFrame:
    """Build 30s comparison table for a single CCTV clip without Cartesian duplication."""
    s00_tbl = video_clip_df[video_clip_df["station_id"] == "S00"][
        ["timestamp", "occupancy_pct", "speed_kmh", "emergency_lane_flow_vph"]
    ].rename(
        columns={
            "timestamp": "t (s)",
            "occupancy_pct": "S00 Occ (%)",
            "speed_kmh": "S00 Speed (km/h)",
            "emergency_lane_flow_vph": "Làn KC (vph)",
        }
    )
    c8_tbl = pred_clip_cal8[["timestamp", "pred_incident", "score"]].rename(
        columns={"timestamp": "t (s)", "pred_incident": "Cal#8 Alarm", "score": "Cal#8 Score"}
    )
    mlp_tbl = pred_clip_mlp[["timestamp", "pred_incident", "score"]].rename(
        columns={"timestamp": "t (s)", "pred_incident": "MLP Alarm", "score": "MLP Score"}
    )
    return s00_tbl.merge(c8_tbl, on="t (s)").merge(mlp_tbl, on="t (s)")


@st.cache_data(max_entries=16, show_spinner=False)
def get_cached_bootstrap_summary(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    n_bootstrap: int = 300,
) -> pd.DataFrame:
    """Cache Bootstrap 95% CI summary table across all available models."""
    rows: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        if model_name not in predictions:
            continue
        ci = compute_aid_bootstrap_ci(
            gt_df, predictions[model_name], n_bootstrap=n_bootstrap, random_state=42
        )
        rows.append(
            {
                "model_name": model_name,
                "DR_point": ci["DR_pct"]["point"],
                "DR_ci_low": ci["DR_pct"]["ci_low"],
                "DR_ci_high": ci["DR_pct"]["ci_high"],
                "FAR_point": ci["FAR_pct"]["point"],
                "FAR_ci_low": ci["FAR_pct"]["ci_low"],
                "FAR_ci_high": ci["FAR_pct"]["ci_high"],
                "MTTD_point": ci["MTTD_s"]["point"],
                "MTTD_ci_low": ci["MTTD_s"]["ci_low"],
                "MTTD_ci_high": ci["MTTD_s"]["ci_high"],
                "PI_point": ci["PI"]["point"],
                "PI_ci_low": ci["PI"]["ci_low"],
                "PI_ci_high": ci["PI"]["ci_high"],
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(max_entries=16, show_spinner=False)
def get_cached_mcnemar_matrix(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Cache pairwise McNemar's test matrix across available models."""
    return compute_pairwise_mcnemar_matrix(gt_df, predictions, model_order=MODEL_ORDER)


@st.cache_data(max_entries=16, show_spinner=False)
def get_cached_feature_importance(
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    model_type: str = "rf",
) -> pd.DataFrame:
    """Cache ML permutation feature importance for RF or MLP."""
    return compute_ml_feature_importance(
        sensor_df, gt_df, model_type=model_type, n_repeats=5, random_state=42
    )


@st.cache_data(max_entries=32, show_spinner=False)
def get_cached_california_what_if(
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    model_name: str,
    t1: float,
    t2: float,
    t3: float,
    persistence_steps: int,
) -> dict[str, Any]:
    """Cache interactive California What-If simulation results."""
    return evaluate_california_what_if(
        sensor_df,
        gt_df,
        model_name=model_name,
        t1=t1,
        t2=t2,
        t3=t3,
        persistence_steps=persistence_steps,
    )


@st.cache_data(max_entries=32, show_spinner=False)
def get_cached_ml_threshold_what_if(
    gt_df: pd.DataFrame,
    base_pred_df: pd.DataFrame,
    prob_threshold: float,
    persistence_steps: int,
) -> dict[str, Any]:
    """Cache interactive ML probability/persistence What-If simulation results."""
    return evaluate_ml_threshold_what_if(
        gt_df,
        base_pred_df,
        prob_threshold=prob_threshold,
        persistence_steps=persistence_steps,
    )


@st.cache_data(max_entries=32, show_spinner=False)
def get_cached_alarm_event_log(
    scn_sensor: pd.DataFrame,
    scn_gt: pd.DataFrame,
    scn_pred: pd.DataFrame,
    model_label: str,
) -> pd.DataFrame:
    """Cache TMC alarm event console log for a scenario and model."""
    timeline = compute_gantry_timeline(scn_sensor, scn_pred)
    return build_alarm_event_log(
        scn_sensor,
        scn_gt,
        scn_pred,
        timeline,
        model_label=model_label,
    )


@st.cache_data(max_entries=16, show_spinner=False)
def _compute_data_health_cached(
    processed_dir_str: str,
    output_dir_str: str,
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    vsl_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    file_sig: tuple[tuple[str, int, int], ...],
) -> dict[str, Any]:
    """Internal cached Data Health evaluator keyed on file & manifest mtime/size signature."""
    del file_sig  # Participates solely in the cache key.
    return evaluate_data_health(
        processed_dir=Path(processed_dir_str),
        output_dir=Path(output_dir_str),
        sensor_df=sensor_df,
        gt_df=gt_df,
        vsl_df=vsl_df,
        predictions=predictions,
    )


def get_cached_data_health(
    processed_dir: Path,
    output_dir: Path,
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    vsl_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Compute Data Health badge status with cache invalidation on CSV/manifest changes."""
    tracked_paths = [
        processed_dir / "sensor_data.csv",
        processed_dir / "ground_truth.csv",
        processed_dir / SOURCE_METADATA_FILENAME,
        output_dir / "vsl_comparison.csv",
        output_dir / MANIFEST_FILENAME,
        *(output_dir / f"predictions_{m}.csv" for m in sorted(predictions)),
    ]
    file_sig = compute_files_signature(tracked_paths)
    return _compute_data_health_cached(
        str(processed_dir),
        str(output_dir),
        sensor_df,
        gt_df,
        vsl_df,
        predictions,
        file_sig,
    )


def clear_data_loader_caches() -> None:
    """Clear Streamlit dataset and Data Health caches after live demo bootstrap."""
    _load_datasets_cached.clear()
    _compute_data_health_cached.clear()


@st.cache_data(max_entries=16, show_spinner=False)
def get_cached_fundamental_diagram(sensor_df: pd.DataFrame) -> dict[str, Any]:
    """Cache highway Fundamental Diagram statistics for a sensor dataset."""
    return compute_fundamental_diagram_stats(sensor_df)


@st.cache_data(max_entries=16, show_spinner=False)
def get_cached_calibration_bundle(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    n_bins: int = 10,
) -> dict[str, dict[str, Any]]:
    """Cache calibration diagnostics (ECE, MCE, Brier, bins) across all models."""
    results: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_ORDER:
        if model_name not in predictions:
            continue
        try:
            results[model_name] = compute_calibration_metrics(
                gt_df, predictions[model_name], n_bins=n_bins, require_unit_interval=False
            )
        except ValueError:
            continue
    return results


@st.cache_data(max_entries=16, show_spinner=False)
def get_cached_threshold_optimization(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    objective: str = "f1",
) -> dict[str, Any]:
    """Cache post-hoc probability threshold scan for one model and objective."""
    return optimize_decision_threshold(gt_df, pred_df, objective=objective, grid_size=41)


@st.cache_data(max_entries=16, show_spinner=False)
def get_cached_traffic_shift(
    ref_sensor_df: pd.DataFrame,
    target_sensor_df: pd.DataFrame,
    include_pair_features: bool = True,
) -> pd.DataFrame:
    """Cache PSI/KS traffic distribution shift comparison between two sensor frames."""
    return compute_traffic_distribution_shift(
        ref_sensor_df,
        target_sensor_df,
        include_pair_features=include_pair_features,
    )


@st.cache_data(max_entries=32, show_spinner=False)
def get_cached_failure_analysis(
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    late_mttd_threshold_s: float = 60.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cache failure case extraction and ITS root-cause taxonomy summary."""
    cases = extract_failure_cases(
        sensor_df,
        gt_df,
        pred_df,
        late_mttd_threshold_s=late_mttd_threshold_s,
    )
    taxonomy = summarize_failure_taxonomy(cases)
    return cases, taxonomy
