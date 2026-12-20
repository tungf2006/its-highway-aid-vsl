"""Experiment manifest builder and Data Health verification engine (TV 5 — Tier 3B)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import (
    CONFIG_PATH,
    NUM_STATIONS,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SAMPLING_INTERVAL_S,
    SPEED_LIMIT_KMH,
)
from src.common.mock_data import DEFAULT_MOCK_SCENARIOS
from src.common.schemas import (
    validate_ground_truth,
    validate_predictions,
    validate_sensor_data,
    validate_vsl_comparison,
)

MANIFEST_SCHEMA_VERSION: str = "1.0"
MANIFEST_FILENAME: str = "experiment_manifest.json"
SOURCE_METADATA_FILENAME: str = "source_metadata.json"
MOCK_SCENARIO_IDS: frozenset[str] = frozenset(spec.scenario_id for spec in DEFAULT_MOCK_SCENARIOS)

_OPTIONAL_OUTPUT_ARTIFACTS: tuple[str, ...] = (
    "metrics_summary.csv",
    "metrics_segmented.csv",
    "statistical_tests.json",
    "vsl_kpi_summary.json",
    "vsl_safety_summary.json",
)


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file using streaming 64 KiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git_command(args: list[str], cwd: Path) -> str | None:
    """Execute a short git command safely, returning stripped stdout or None on failure."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def get_git_metadata(project_root: Path | None = None) -> dict[str, Any]:
    """Return git commit SHA, branch, and dirty flag; gracefully degrade outside git repos."""
    root = project_root if project_root is not None else PROJECT_ROOT
    unknown: dict[str, Any] = {
        "commit_sha": "unknown",
        "short_sha": "unknown",
        "branch": "unknown",
        "is_dirty": None,
    }
    full_sha_out = _run_git_command(["rev-parse", "HEAD"], root)
    branch_out = _run_git_command(["rev-parse", "--abbrev-ref", "HEAD"], root)
    status_out = _run_git_command(["status", "--porcelain"], root)
    if full_sha_out is None or branch_out is None or status_out is None:
        return unknown

    full_sha = full_sha_out.strip()
    branch = branch_out.strip()
    if not full_sha:
        return unknown

    return {
        "commit_sha": full_sha,
        "short_sha": full_sha[:7],
        "branch": branch or "unknown",
        "is_dirty": bool(status_out.strip()),
    }


def infer_data_source(
    sensor_df: pd.DataFrame,
    processed_dir: Path,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Classify dataset source as 'mock' or 'sumo_real' with an explanation."""
    scenario_ids = (
        set(sensor_df["scenario_id"].astype(str).unique().tolist())
        if "scenario_id" in sensor_df.columns and not sensor_df.empty
        else set()
    )
    row_count = int(len(sensor_df))

    meta_path = processed_dir / SOURCE_METADATA_FILENAME
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = None
        if isinstance(meta, dict) and meta.get("source") in {"mock", "sumo_real"}:
            src_type = str(meta["source"])
            label = "SUMO Real Data" if src_type == "sumo_real" else "Mock Data (Demo)"
            reason = str(meta.get("reason") or f"Declared by {SOURCE_METADATA_FILENAME}")
            return {
                "source_type": src_type,
                "label": label,
                "reason": reason,
                "scenario_count": len(scenario_ids),
                "row_count": row_count,
            }

    if raw_dir is not None:
        effective_raw_dir = raw_dir
    elif processed_dir.resolve() == PROCESSED_DATA_DIR.resolve():
        effective_raw_dir = RAW_DATA_DIR
    else:
        effective_raw_dir = processed_dir.parent / "raw"
    xml_files = list(effective_raw_dir.glob("*.xml")) if effective_raw_dir.is_dir() else []

    if scenario_ids and scenario_ids.issubset(MOCK_SCENARIO_IDS) and not xml_files:
        return {
            "source_type": "mock",
            "label": "Mock Data (Demo)",
            "reason": "All scenario IDs match DEFAULT_MOCK_SCENARIOS and no SUMO XML files were found.",
            "scenario_count": len(scenario_ids),
            "row_count": row_count,
        }

    if xml_files:
        reason = f"Detected {len(xml_files)} SUMO XML file(s) in {effective_raw_dir.name}/."
    elif scenario_ids:
        extra = sorted(scenario_ids - MOCK_SCENARIO_IDS)
        reason = f"Contains non-mock scenario ID(s): {', '.join(extra[:3])}" + (
            "..." if len(extra) > 3 else "."
        )
    else:
        reason = "Empty scenario set; defaulted to non-mock classification."

    return {
        "source_type": "sumo_real",
        "label": "SUMO Real Data",
        "reason": reason,
        "scenario_count": len(scenario_ids),
        "row_count": row_count,
    }


def _file_entry(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    """Build manifest metadata entry for an input or output file."""
    if not path.is_file():
        entry: dict[str, Any] = {
            "exists": False,
            "size_bytes": 0,
            "sha256": None,
        }
        if rows is not None:
            entry["rows"] = 0
        return entry

    entry = {
        "exists": True,
        "size_bytes": int(path.stat().st_size),
        "sha256": compute_file_sha256(path),
    }
    if rows is not None:
        entry["rows"] = int(rows)
    return entry


def build_experiment_manifest(
    *,
    processed_dir: Path,
    output_dir: Path,
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    predictions_map: dict[str, pd.DataFrame],
    summary_df: pd.DataFrame | None = None,
    vsl_df: pd.DataFrame | None = None,
    vsl_kpi: dict[str, Any] | None = None,
    config_path: Path | None = None,
    raw_dir: Path | None = None,
    project_root: Path | None = None,
    contract_errors: list[str] | None = None,
) -> dict[str, Any]:
    """Build a reproducibility manifest (schema v1.0) with git, config, hashes, and KPIs."""
    cfg_path = config_path if config_path is not None else CONFIG_PATH
    cfg_entry = _file_entry(cfg_path)
    cfg_info: dict[str, Any] = {
        "path": cfg_path.name,
        "exists": cfg_entry["exists"],
        "sha256": cfg_entry["sha256"],
        "sampling_interval_s": int(SAMPLING_INTERVAL_S),
        "num_stations": int(NUM_STATIONS),
        "speed_limit_kmh": float(SPEED_LIMIT_KMH),
    }

    inputs: dict[str, dict[str, Any]] = {
        "sensor_data.csv": _file_entry(processed_dir / "sensor_data.csv", rows=len(sensor_df)),
        "ground_truth.csv": _file_entry(processed_dir / "ground_truth.csv", rows=len(gt_df)),
    }
    for model_name in sorted(predictions_map):
        filename = f"predictions_{model_name}.csv"
        inputs[filename] = _file_entry(output_dir / filename, rows=len(predictions_map[model_name]))

    vsl_path = output_dir / "vsl_comparison.csv"
    if vsl_df is not None or vsl_path.is_file():
        vsl_rows = len(vsl_df) if vsl_df is not None else None
        inputs["vsl_comparison.csv"] = _file_entry(vsl_path, rows=vsl_rows)

    outputs: dict[str, dict[str, Any]] = {}
    for artifact_name in _OPTIONAL_OUTPUT_ARTIFACTS:
        artifact_path = output_dir / artifact_name
        if artifact_path.is_file():
            outputs[artifact_name] = _file_entry(artifact_path)

    checked_tables: list[str] = ["sensor_data", "ground_truth"]
    checked_tables.extend(f"predictions_{m}" for m in sorted(predictions_map))
    if "vsl_comparison.csv" in inputs:
        checked_tables.append("vsl_comparison")
    errors = list(contract_errors) if contract_errors is not None else []

    scenarios = (
        sorted(sensor_df["scenario_id"].astype(str).unique().tolist())
        if "scenario_id" in sensor_df.columns and not sensor_df.empty
        else []
    )
    best_model_by_pi: str | None = None
    best_pi: float | None = None
    if summary_df is not None and not summary_df.empty and "PI" in summary_df.columns:
        sorted_summary = summary_df.sort_values(
            by=["PI"],
            ascending=[True],
            na_position="last",
            kind="mergesort",
        )
        top_row = sorted_summary.iloc[0]
        if "model_name" in sorted_summary.columns:
            best_model_by_pi = str(top_row["model_name"])
        pi_val = top_row["PI"]
        if pd.notna(pi_val):
            best_pi = float(pi_val)

    vsl_delay_red: float | None = None
    if vsl_kpi is not None and "delay_reduction_pct" in vsl_kpi:
        vsl_delay_red = float(vsl_kpi["delay_reduction_pct"])

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": get_git_metadata(project_root=project_root),
        "config": cfg_info,
        "data_source": infer_data_source(sensor_df, processed_dir, raw_dir=raw_dir),
        "inputs": inputs,
        "outputs": outputs,
        "contract_validation": {
            "passed": len(errors) == 0,
            "checked_tables": checked_tables,
            "errors": errors,
        },
        "summary": {
            "models": sorted(predictions_map),
            "scenarios": scenarios,
            "best_model_by_pi": best_model_by_pi,
            "best_pi": best_pi,
            "vsl_delay_reduction_pct": vsl_delay_red,
        },
    }


def write_experiment_manifest(manifest: dict[str, Any], output_dir: Path) -> Path:
    """Persist experiment manifest JSON to output_dir/experiment_manifest.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def load_experiment_manifest(output_dir: Path) -> dict[str, Any] | None:
    """Load experiment_manifest.json from output_dir; return None if absent or malformed."""
    manifest_path = output_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _resolve_input_path(filename: str, processed_dir: Path, output_dir: Path) -> Path:
    """Map canonical input CSV filename to its expected directory."""
    if filename in {"sensor_data.csv", "ground_truth.csv"}:
        return processed_dir / filename
    return output_dir / filename


def evaluate_data_health(
    *,
    processed_dir: Path,
    output_dir: Path,
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    vsl_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate all loaded datasets against Data Contract v1.0 and manifest hashes."""
    table_status: dict[str, str] = {}
    errors: list[str] = []

    validators = [
        ("sensor_data", validate_sensor_data, sensor_df),
        ("ground_truth", validate_ground_truth, gt_df),
        ("vsl_comparison", validate_vsl_comparison, vsl_df),
    ]
    for name, fn, df in validators:
        try:
            fn(df)
            table_status[name] = "PASS"
        except ValueError as exc:
            msg = str(exc)
            table_status[name] = f"FAIL: {msg}"
            errors.append(msg)

    for model_name in sorted(predictions):
        table_key = f"predictions_{model_name}"
        try:
            validate_predictions(predictions[model_name])
            table_status[table_key] = "PASS"
        except ValueError as exc:
            msg = str(exc)
            table_status[table_key] = f"FAIL: {msg}"
            errors.append(msg)

    data_source = infer_data_source(sensor_df, processed_dir, raw_dir=raw_dir)
    manifest = load_experiment_manifest(output_dir)

    manifest_present = manifest is not None
    manifest_in_sync: bool | None = None
    manifest_generated_at: str | None = None
    manifest_git_sha: str | None = None
    manifest_config_sha: str | None = None
    manifest_schema_version: str | None = None

    if manifest is not None:
        manifest_generated_at = str(manifest.get("generated_at_utc") or "") or None
        manifest_schema_version = str(manifest.get("schema_version") or "") or None
        git_obj = manifest.get("git")
        if isinstance(git_obj, dict):
            manifest_git_sha = str(git_obj.get("short_sha") or git_obj.get("commit_sha") or "unknown")
        cfg_obj = manifest.get("config")
        if isinstance(cfg_obj, dict) and cfg_obj.get("sha256"):
            manifest_config_sha = str(cfg_obj["sha256"])

        inputs_obj = manifest.get("inputs")
        if isinstance(inputs_obj, dict) and inputs_obj:
            in_sync = True
            for filename, recorded in inputs_obj.items():
                if not isinstance(recorded, dict):
                    in_sync = False
                    break
                target_path = _resolve_input_path(filename, processed_dir, output_dir)
                recorded_sha = recorded.get("sha256")
                if not target_path.is_file() or not recorded_sha:
                    in_sync = False
                    break
                if compute_file_sha256(target_path) != str(recorded_sha):
                    in_sync = False
                    break
            manifest_in_sync = in_sync
        else:
            manifest_in_sync = False

    checked_count = len(table_status)
    passed_count = sum(1 for status in table_status.values() if status == "PASS")

    return {
        "source_type": data_source["source_type"],
        "source_label": data_source["label"],
        "source_reason": data_source["reason"],
        "contract_passed": len(errors) == 0,
        "checked_count": checked_count,
        "passed_count": passed_count,
        "table_status": table_status,
        "errors": errors,
        "scenario_count": data_source["scenario_count"],
        "model_count": len(predictions),
        "manifest_present": manifest_present,
        "manifest_in_sync": manifest_in_sync,
        "manifest_generated_at": manifest_generated_at,
        "manifest_git_sha": manifest_git_sha,
        "manifest_config_sha": manifest_config_sha,
        "manifest_schema_version": manifest_schema_version,
    }
