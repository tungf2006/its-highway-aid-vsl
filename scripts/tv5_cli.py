"""Unified TV5 Tech Lead CLI for evaluation, report asset export, CSV validation, and health checks."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_report_assets import DEFAULT_ASSETS_DIR, export_report_assets  # noqa: E402
from scripts.run_full_evaluation import run_full_evaluation  # noqa: E402
from src.common.config import OUTPUT_DATA_DIR, PROCESSED_DATA_DIR  # noqa: E402
from src.common.schemas import (  # noqa: E402
    validate_ground_truth,
    validate_predictions,
    validate_sensor_data,
    validate_vsl_comparison,
)
from src.tv5_eval_dashboard.data_loader import load_datasets  # noqa: E402
from src.tv5_eval_dashboard.manifest import evaluate_data_health  # noqa: E402
from src.tv5_eval_dashboard.run_history import save_run_snapshot  # noqa: E402

SCHEMA_VALIDATORS: dict[str, Callable[[pd.DataFrame], None]] = {
    "sensor_data": validate_sensor_data,
    "ground_truth": validate_ground_truth,
    "predictions": validate_predictions,
    "vsl_comparison": validate_vsl_comparison,
}


def _cmd_evaluate(args: argparse.Namespace) -> int:
    processed_dir = Path(args.processed_dir)
    output_dir = Path(args.output_dir)
    run_full_evaluation(
        processed_dir=processed_dir,
        output_dir=output_dir,
        strict_all_models=bool(args.strict_all_models),
    )
    if args.save_snapshot:
        snap_path = save_run_snapshot(output_dir, label=args.label)
        print(f"Snapshot saved: {snap_path}")
    return 0


def _cmd_export_assets(args: argparse.Namespace) -> int:
    formats = tuple(fmt.strip().lower() for fmt in str(args.formats).split(",") if fmt.strip())
    manifest = export_report_assets(
        processed_dir=Path(args.processed_dir),
        output_dir=Path(args.output_dir),
        assets_dir=Path(args.assets_dir),
        formats=formats or ("png", "svg"),
    )
    print(
        f"Exported {len(manifest.get('figures', []))} figures and {len(manifest.get('tables', []))} tables."
    )
    return 0


def _cmd_validate_csv(args: argparse.Namespace) -> int:
    csv_path = Path(args.path)
    if not csv_path.is_file():
        print(f"FAIL: file not found: {csv_path}", file=sys.stderr)
        return 1
    try:
        df = pd.read_csv(csv_path)
        SCHEMA_VALIDATORS[args.schema](df)
    except (ValueError, KeyError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        print(f"FAIL [{args.schema}] {csv_path}: {exc}", file=sys.stderr)
        return 1
    print(f"PASS [{args.schema}] {csv_path} ({len(df)} rows)")
    return 0


def _cmd_health(args: argparse.Namespace) -> int:
    processed_dir = Path(args.processed_dir)
    output_dir = Path(args.output_dir)
    loaded = load_datasets(processed_dir, output_dir)
    if loaded is None:
        payload = {
            "contract_passed": False,
            "manifest_in_sync": False,
            "error": f"Required CSV artifacts missing or unreadable in {processed_dir} / {output_dir}",
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"FAIL: {payload['error']}", file=sys.stderr)
        return 1

    sensor_df, gt_df, vsl_df, _summary_df, predictions = loaded
    health = evaluate_data_health(
        processed_dir=processed_dir,
        output_dir=output_dir,
        sensor_df=sensor_df,
        gt_df=gt_df,
        vsl_df=vsl_df,
        predictions=predictions,
    )
    if args.json:
        print(json.dumps(health, indent=2, ensure_ascii=False))
    else:
        print(
            f"Source: {health['source_label']} | "
            f"Contract: {health['passed_count']}/{health['checked_count']} "
            f"({'PASS' if health['contract_passed'] else 'FAIL'}) | "
            f"Manifest synced: {health['manifest_in_sync']} | "
            f"Git: {health.get('manifest_git_sha') or 'unknown'}"
        )
    ok = bool(health.get("contract_passed", False)) and (health.get("manifest_in_sync") is True)
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level TV5 CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="tv5-cli",
        description="TV5 unified CLI: evaluate, export-assets, validate-csv, and health.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Run full TV5 evaluation and write experiment_manifest.json.")
    p_eval.add_argument("--processed-dir", default=str(PROCESSED_DATA_DIR))
    p_eval.add_argument("--output-dir", default=str(OUTPUT_DATA_DIR))
    p_eval.add_argument("--strict-all-models", action="store_true")
    p_eval.add_argument("--save-snapshot", action="store_true")
    p_eval.add_argument("--label", default=None)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_exp = sub.add_parser("export-assets", help="Export 300 DPI Light-Theme figures and report tables.")
    p_exp.add_argument("--processed-dir", default=str(PROCESSED_DATA_DIR))
    p_exp.add_argument("--output-dir", default=str(OUTPUT_DATA_DIR))
    p_exp.add_argument("--assets-dir", default=str(DEFAULT_ASSETS_DIR))
    p_exp.add_argument("--formats", default="png,svg")
    p_exp.set_defaults(func=_cmd_export_assets)

    p_val = sub.add_parser("validate-csv", help="Validate a single CSV file against Data Contract schemas.")
    p_val.add_argument("--schema", required=True, choices=sorted(SCHEMA_VALIDATORS.keys()))
    p_val.add_argument("--path", required=True)
    p_val.set_defaults(func=_cmd_validate_csv)

    p_health = sub.add_parser("health", help="Inspect Data Health contract and manifest hash sync.")
    p_health.add_argument("--processed-dir", default=str(PROCESSED_DATA_DIR))
    p_health.add_argument("--output-dir", default=str(OUTPUT_DATA_DIR))
    p_health.add_argument("--json", action="store_true")
    p_health.set_defaults(func=_cmd_health)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python scripts/tv5_cli.py``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
