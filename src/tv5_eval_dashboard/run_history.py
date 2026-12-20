"""Evaluation run snapshot persistence and multi-run diffing for TV5 Tech Lead tools."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.tv5_eval_dashboard.manifest import load_experiment_manifest

DEFAULT_HISTORY_SUBDIR = "run_history"
_SAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def resolve_history_dir(output_dir: Path, history_dir: Path | None = None) -> Path:
    """Return the run snapshot directory (default: ``output_dir / 'run_history'``)."""
    return history_dir if history_dir is not None else output_dir / DEFAULT_HISTORY_SUBDIR


def _sanitize_label(label: str | None) -> str:
    if not label:
        return "run"
    cleaned = _SAFE_LABEL_RE.sub("-", label.strip()).strip("-")
    return cleaned[:48] or "run"


def save_run_snapshot(
    output_dir: Path,
    *,
    history_dir: Path | None = None,
    label: str | None = None,
) -> Path:
    """Persist a compact JSON snapshot of metrics_summary, VSL KPIs, and manifest metadata."""
    summary_path = output_dir / "metrics_summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Missing metrics_summary.csv in {output_dir}; run full evaluation before saving snapshot."
        )

    summary_df = pd.read_csv(summary_path)
    models_payload: dict[str, dict[str, float | int | None]] = {}
    for _, row in summary_df.iterrows():
        m_name = str(row["model_name"])
        models_payload[m_name] = {
            "DR_pct": float(row["DR_pct"]) if pd.notna(row.get("DR_pct")) else None,
            "FAR_pct": float(row["FAR_pct"]) if pd.notna(row.get("FAR_pct")) else None,
            "MTTD_s": float(row["MTTD_s"]) if pd.notna(row.get("MTTD_s")) else None,
            "PI": float(row["PI"]) if pd.notna(row.get("PI")) else None,
            "ROC_AUC": float(row["ROC_AUC"]) if pd.notna(row.get("ROC_AUC")) else None,
            "PR_AUC": float(row["PR_AUC"]) if pd.notna(row.get("PR_AUC")) else None,
            "wave_false_alarms": (
                int(row["wave_false_alarms"]) if pd.notna(row.get("wave_false_alarms")) else None
            ),
        }

    vsl_kpi: dict[str, Any] = {}
    vsl_kpi_path = output_dir / "vsl_kpi_summary.json"
    if vsl_kpi_path.is_file():
        raw_vsl = json.loads(vsl_kpi_path.read_text(encoding="utf-8"))
        if isinstance(raw_vsl, dict):
            vsl_kpi = raw_vsl

    manifest = load_experiment_manifest(output_dir) or {}
    now = datetime.now(timezone.utc)
    ts_slug = now.strftime("%Y%m%dT%H%M%SZ")
    safe_label = _sanitize_label(label)
    snapshot_id = f"{ts_slug}_{safe_label}"

    snapshot: dict[str, Any] = {
        "snapshot_id": snapshot_id,
        "label": label or safe_label,
        "created_at": now.isoformat(),
        "source_type": str((manifest.get("data_source") or {}).get("type", "unknown")),
        "git_sha": str((manifest.get("git") or {}).get("short_sha", "unknown")),
        "config_sha256": str((manifest.get("config") or {}).get("sha256", "")),
        "models": models_payload,
        "vsl_kpi": vsl_kpi,
    }

    target_dir = resolve_history_dir(output_dir, history_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    snap_path = target_dir / f"{snapshot_id}.json"
    snap_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    return snap_path


def list_run_snapshots(history_dir: Path) -> list[dict[str, Any]]:
    """List saved snapshot metadata sorted newest first."""
    if not history_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(history_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or "snapshot_id" not in data:
            continue
        entries.append(
            {
                "snapshot_id": str(data["snapshot_id"]),
                "label": str(data.get("label", data["snapshot_id"])),
                "created_at": str(data.get("created_at", "")),
                "source_type": str(data.get("source_type", "unknown")),
                "git_sha": str(data.get("git_sha", "unknown")),
                "path": path,
            }
        )
    return entries


def load_run_snapshot(snapshot_path: Path) -> dict[str, Any]:
    """Load a run snapshot JSON file from disk."""
    data = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "models" not in data:
        raise ValueError(f"Invalid snapshot payload in {snapshot_path}")
    return data


def _num_delta(base_val: Any, target_val: Any) -> float | None:
    if base_val is None or target_val is None:
        return None
    try:
        return float(target_val) - float(base_val)
    except (TypeError, ValueError):
        return None


def diff_run_snapshots(
    base_snap: dict[str, Any],
    target_snap: dict[str, Any],
) -> dict[str, Any]:
    """Compute metric deltas (target - base) across AID models and VSL KPIs."""
    base_models: dict[str, dict[str, Any]] = base_snap.get("models", {})
    target_models: dict[str, dict[str, Any]] = target_snap.get("models", {})
    all_models = sorted(set(base_models) | set(target_models))

    model_rows: list[dict[str, Any]] = []
    for m_name in all_models:
        bm = base_models.get(m_name, {})
        tm = target_models.get(m_name, {})
        row: dict[str, Any] = {"model_name": m_name}
        for key in ("DR_pct", "FAR_pct", "MTTD_s", "PI", "PR_AUC", "wave_false_alarms"):
            row[f"{key}_base"] = bm.get(key)
            row[f"{key}_target"] = tm.get(key)
            row[f"{key}_delta"] = _num_delta(bm.get(key), tm.get(key))
        model_rows.append(row)

    base_vsl: dict[str, Any] = base_snap.get("vsl_kpi", {})
    target_vsl: dict[str, Any] = target_snap.get("vsl_kpi", {})
    vsl_deltas: dict[str, dict[str, float | None]] = {}
    for key in (
        "delay_reduction_pct",
        "hard_braking_reduction_pct",
        "max_queue_reduction_pct",
    ):
        vsl_deltas[key] = {
            "base": float(base_vsl[key]) if key in base_vsl and base_vsl[key] is not None else None,
            "target": float(target_vsl[key]) if key in target_vsl and target_vsl[key] is not None else None,
            "delta": _num_delta(base_vsl.get(key), target_vsl.get(key)),
        }

    return {
        "base_id": str(base_snap.get("snapshot_id", "base")),
        "target_id": str(target_snap.get("snapshot_id", "target")),
        "models_diff": pd.DataFrame(model_rows),
        "vsl_diff": vsl_deltas,
    }


__all__ = [
    "DEFAULT_HISTORY_SUBDIR",
    "diff_run_snapshots",
    "list_run_snapshots",
    "load_run_snapshot",
    "resolve_history_dir",
    "save_run_snapshot",
]
