"""Publication-ready Light-Theme report asset exporter (300 DPI PNG/SVG + Markdown/LaTeX tables)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import OUTPUT_DATA_DIR, PROCESSED_DATA_DIR, load_config  # noqa: E402
from src.tv5_eval_dashboard.charts import (  # noqa: E402
    build_confusion_matrix_figure,
    build_corridor_profile_figure,
    build_feature_importance_figure,
    build_mttd_distribution_figure,
    build_pr_figure,
    build_roc_figure,
    build_segmented_bar_figure,
    build_sim_to_real_timeline_figure,
    build_space_time_heatmap_figure,
    build_vsl_delay_figure,
    build_vsl_safety_smoothness_figure,
    build_vsl_station_impact_figure,
)
from src.tv5_eval_dashboard.data_loader import (  # noqa: E402
    build_segmented_dataframe,
    load_datasets,
    load_sim_to_real_bundle,
)
from src.tv5_eval_dashboard.metrics import (  # noqa: E402
    compute_aid_bootstrap_ci,
    compute_confusion_matrix,
    compute_pairwise_mcnemar_matrix,
    compute_vsl_kpi_summary,
    compute_vsl_safety_metrics,
)
from src.tv5_eval_dashboard.tabs.tab_corridor import resolve_default_timestamp  # noqa: E402
from src.tv5_eval_dashboard.theme import MODEL_LABELS, MODEL_ORDER  # noqa: E402
from src.tv5_eval_dashboard.xai import compute_ml_feature_importance  # noqa: E402

DEFAULT_ASSETS_DIR: Path = PROJECT_ROOT / "docs" / "report_assets"


def _format_cell(val: Any, *, is_int_col: bool = False) -> str:
    if val is None or pd.isna(val):
        return "—"
    if isinstance(val, (bool, np.bool_)):
        return "Có" if bool(val) else "Không"
    if is_int_col or isinstance(val, (int, np.integer)):
        return f"{int(val):,}"
    if isinstance(val, (float, np.floating)):
        val_f = float(val)
        if val_f == 0.0:
            return "0"
        abs_v = abs(val_f)
        if abs_v < 1.0:
            if abs_v < 0.0001:
                return f"{val_f:.2e}" if abs_v < 1e-6 else f"{val_f:.6f}".rstrip("0").rstrip(".")
            if abs_v >= 0.99995:
                return f"{val_f:.6f}"
            return f"{val_f:.4f}"
        if val_f.is_integer() and abs_v >= 100:
            return f"{int(val_f):,}"
        if abs_v < 10.0:
            return f"{val_f:.3f}".rstrip("0").rstrip(".")
        return f"{val_f:.2f}"
    return str(val)


def _escape_latex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a pandas DataFrame as a GitHub-Flavored Markdown table (zero extra deps)."""
    cols = list(df.columns)
    int_cols = {c: bool(pd.api.types.is_integer_dtype(df[c].dtype)) for c in cols}
    headers = [str(c) for c in cols]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row_idx in range(len(df)):
        cells = [_format_cell(df[c].iloc[row_idx], is_int_col=int_cols[c]).replace("|", "\\|") for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def dataframe_to_latex(df: pd.DataFrame, *, caption: str, label: str) -> str:
    """Render a pandas DataFrame as a clean booktabs LaTeX table."""
    cols = list(df.columns)
    int_cols = {c: bool(pd.api.types.is_integer_dtype(df[c].dtype)) for c in cols}
    col_spec = "l" + "r" * max(0, len(cols) - 1)
    header_row = " & ".join(_escape_latex(str(c)) for c in cols) + r" \\"
    body_rows = [
        " & ".join(_escape_latex(_format_cell(df[c].iloc[row_idx], is_int_col=int_cols[c])) for c in cols)
        + r" \\"
        for row_idx in range(len(df))
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{_escape_latex(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header_row,
        r"\midrule",
        *body_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def _write_table_pair(
    df: pd.DataFrame,
    assets_dir: Path,
    stem: str,
    *,
    caption: str,
    label: str,
) -> list[str]:
    md_path = assets_dir / f"{stem}.md"
    tex_path = assets_dir / f"{stem}.tex"
    md_path.write_text(dataframe_to_markdown(df), encoding="utf-8")
    tex_path.write_text(
        dataframe_to_latex(df, caption=caption, label=label),
        encoding="utf-8",
    )
    return [md_path.name, tex_path.name]


def _write_figures_batch(
    figures_to_export: list[tuple[str, go.Figure, int]],
    assets_dir: Path,
    *,
    formats: tuple[str, ...],
    width: int,
    scale: float,
    allow_html_fallback: bool,
) -> list[dict[str, Any]]:
    entries_by_stem: dict[str, dict[str, Any]] = {
        stem: {"stem": stem, "files": []} for stem, _fig, _fig_h in figures_to_export
    }

    for fmt in formats:
        fmt_lower = fmt.lower().lstrip(".")
        if fmt_lower == "html":
            for stem, fig, _fig_h in figures_to_export:
                target = assets_dir / f"{stem}.html"
                fig.write_html(str(target), include_plotlyjs="cdn")
                files_list = entries_by_stem[stem]["files"]
                if target.name not in files_list:
                    files_list.append(target.name)
            continue

        if not figures_to_export:
            continue

        figs = [fig for _stem, fig, _fig_h in figures_to_export]
        targets = [assets_dir / f"{stem}.{fmt_lower}" for stem, _fig, _fig_h in figures_to_export]
        widths = [width] * len(figs)
        heights = [fig_h for _stem, _fig, fig_h in figures_to_export]
        fmt_scale = scale if fmt_lower == "png" else 1.0

        try:
            pio.write_images(
                fig=figs,
                file=targets,
                format=fmt_lower,
                scale=fmt_scale,
                width=widths,
                height=heights,
            )
            for (stem, _fig, _fig_h), target in zip(figures_to_export, targets, strict=True):
                entries_by_stem[stem]["files"].append(target.name)
        except Exception as exc:
            if not allow_html_fallback:
                raise RuntimeError(
                    f"Failed to batch-export '{fmt_lower}' figures via kaleido/Plotly. "
                    "Ensure `kaleido` and a local Chrome/Edge binary are available, "
                    "or pass `--allow-html-fallback`."
                ) from exc
            for stem, fig, _fig_h in figures_to_export:
                fallback_path = assets_dir / f"{stem}.html"
                files_list = entries_by_stem[stem]["files"]
                if fallback_path.name not in files_list:
                    fig.write_html(str(fallback_path), include_plotlyjs="cdn")
                    files_list.append(fallback_path.name)
                entries_by_stem[stem]["fallback"] = "html"

    return [entries_by_stem[stem] for stem, _fig, _fig_h in figures_to_export]


def _write_figure(
    fig: go.Figure,
    assets_dir: Path,
    stem: str,
    *,
    formats: tuple[str, ...],
    width: int,
    height: int,
    scale: float,
    allow_html_fallback: bool,
) -> dict[str, Any]:
    return _write_figures_batch(
        [(stem, fig, height)],
        assets_dir,
        formats=formats,
        width=width,
        scale=scale,
        allow_html_fallback=allow_html_fallback,
    )[0]


def export_report_assets(
    processed_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
    assets_dir: Path | str | None = None,
    *,
    scenario_id: str | None = None,
    primary_model: str = "cal_8",
    compare_model: str | None = "mlp",
    formats: tuple[str, ...] = ("png", "svg"),
    width: int = 1200,
    height: int = 620,
    scale: float = 3.0,
    allow_html_fallback: bool = False,
) -> dict[str, Any]:
    """Export all Light-Theme 300 DPI report figures, Markdown/LaTeX tables, and manifest."""
    proc_path = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    out_path = Path(output_dir) if output_dir is not None else OUTPUT_DATA_DIR
    dst_path = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
    dst_path.mkdir(parents=True, exist_ok=True)

    loaded = load_datasets(proc_path, out_path)
    if loaded is None:
        raise FileNotFoundError(
            f"Required evaluation CSV artifacts not found in '{proc_path}' / '{out_path}'. "
            "Run `python scripts/run_pipeline_demo.py` or `scripts/run_full_evaluation.py` first."
        )

    sensor_df, gt_df, vsl_df, summary_df, predictions = loaded
    scenarios = sorted(sensor_df["scenario_id"].astype(str).unique().tolist())
    if scenario_id is not None:
        if scenario_id not in scenarios:
            raise ValueError(f"Scenario {scenario_id!r} not found. Available: {scenarios}")
        chosen_scenario = scenario_id
    else:
        chosen_scenario = "vn_bad_high_acc2" if "vn_bad_high_acc2" in scenarios else scenarios[0]

    if primary_model not in predictions:
        available = [m for m in MODEL_ORDER if m in predictions]
        primary_model = available[0]

    resolved_compare: str | None = None
    if compare_model and compare_model in predictions and compare_model != primary_model:
        resolved_compare = compare_model

    scn_sensor = sensor_df[sensor_df["scenario_id"].astype(str) == chosen_scenario]
    scn_gt = gt_df[gt_df["scenario_id"].astype(str) == chosen_scenario]
    scn_pred = predictions[primary_model]
    scn_pred = scn_pred[scn_pred["scenario_id"].astype(str) == chosen_scenario]
    scn_compare = None
    compare_label = None
    if resolved_compare is not None:
        comp_all = predictions[resolved_compare]
        scn_compare = comp_all[comp_all["scenario_id"].astype(str) == chosen_scenario]
        compare_label = MODEL_LABELS.get(resolved_compare, resolved_compare)

    timestamps = sorted(int(t) for t in scn_sensor["timestamp"].unique().tolist())
    showcase_ts = resolve_default_timestamp(timestamps, scn_gt)
    snap_df = scn_sensor[scn_sensor["timestamp"] == showcase_ts]
    pred_snap = scn_pred[scn_pred["timestamp"] == showcase_ts]
    active_alarm_pairs = pred_snap[pred_snap["pred_incident"] == 1]["pair_id"].astype(str).tolist()
    primary_label = MODEL_LABELS.get(primary_model, primary_model)

    seg_df = build_segmented_dataframe(gt_df, predictions, sensor_df=sensor_df)
    vsl_kpi = compute_vsl_kpi_summary(vsl_df)
    video_df, pred_v_cal8, pred_v_mlp, _adv_df, is_real_s2r = load_sim_to_real_bundle(proc_path, out_path)
    first_clip = sorted(video_df["scenario_id"].astype(str).unique().tolist())[0]
    v_clip = video_df[video_df["scenario_id"].astype(str) == first_clip]
    c8_clip = pred_v_cal8[pred_v_cal8["scenario_id"].astype(str) == first_clip]
    mlp_clip = pred_v_mlp[pred_v_mlp["scenario_id"].astype(str) == first_clip]

    figures_to_export: list[tuple[str, go.Figure, int]] = [
        (
            "fig01_corridor_profile",
            build_corridor_profile_figure(snap_df, active_alarm_pairs, theme="light"),
            height,
        ),
        (
            "fig02_spacetime_speed",
            build_space_time_heatmap_figure(
                scn_sensor,
                scn_gt,
                scn_pred,
                metric="speed_kmh",
                current_ts=showcase_ts,
                compare_pred=scn_compare,
                model_label=primary_label,
                compare_label=compare_label,
                theme="light",
            ),
            height + 40,
        ),
        (
            "fig03_spacetime_occupancy",
            build_space_time_heatmap_figure(
                scn_sensor,
                scn_gt,
                scn_pred,
                metric="occupancy_pct",
                current_ts=showcase_ts,
                compare_pred=scn_compare,
                model_label=primary_label,
                compare_label=compare_label,
                theme="light",
            ),
            height + 40,
        ),
        ("fig04_roc_comparison", build_roc_figure(gt_df, predictions, theme="light"), height),
        (
            f"fig05_confusion_matrix_{primary_model}",
            build_confusion_matrix_figure(
                compute_confusion_matrix(gt_df, predictions[primary_model]),
                primary_label,
                theme="light",
            ),
            height,
        ),
    ]

    if resolved_compare is not None:
        figures_to_export.append(
            (
                f"fig05b_confusion_matrix_{resolved_compare}",
                build_confusion_matrix_figure(
                    compute_confusion_matrix(gt_df, predictions[resolved_compare]),
                    compare_label or resolved_compare,
                    theme="light",
                ),
                height,
            )
        )

    figures_to_export.extend(
        [
            (
                "fig06_segmented_far_behavior",
                build_segmented_bar_figure(seg_df, "by_scenario_group", "FAR_pct", "FAR (%)", theme="light"),
                height,
            ),
            (
                "fig07_vsl_cumulative_delay",
                build_vsl_delay_figure(vsl_df, theme="light"),
                height,
            ),
            (
                "fig08_vsl_station_impact",
                build_vsl_station_impact_figure(vsl_df, theme="light"),
                height,
            ),
            (
                "fig09_sim_to_real_timeline",
                build_sim_to_real_timeline_figure(v_clip, c8_clip, mlp_clip, theme="light"),
                height + 100,
            ),
            (
                "fig11_pr_comparison",
                build_pr_figure(gt_df, predictions, theme="light"),
                height,
            ),
            (
                "fig12_mttd_distribution",
                build_mttd_distribution_figure(gt_df, predictions, group_by="incident_type", theme="light"),
                height,
            ),
            (
                "fig13_feature_importance_rf",
                build_feature_importance_figure(
                    compute_ml_feature_importance(sensor_df, gt_df, model_type="rf", n_repeats=5),
                    model_label="Random Forest (LOSO)",
                    theme="light",
                ),
                height + 40,
            ),
            (
                "fig14_vsl_safety_smoothness",
                build_vsl_safety_smoothness_figure(vsl_df, theme="light"),
                height,
            ),
        ]
    )

    figure_entries = _write_figures_batch(
        figures_to_export,
        dst_path,
        formats=formats,
        width=width,
        scale=scale,
        allow_html_fallback=allow_html_fallback,
    )

    # Export Markdown & LaTeX tables
    bench_df = summary_df.copy()
    bench_df["Thuật toán"] = bench_df["model_name"].map(lambda m: MODEL_LABELS.get(str(m), str(m)))
    bench_cols = [
        "Thuật toán",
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
    bench_df = bench_df[[c for c in bench_cols if c in bench_df.columns]]

    seg_behavior_df = seg_df[seg_df["dimension"] == "by_scenario_group"].copy()
    seg_behavior_df = seg_behavior_df[
        ["segment", "model_name", "DR_pct", "FAR_pct", "MTTD_s", "PI", "wave_false_alarms"]
    ]

    vsl_kpi_df = pd.DataFrame([vsl_kpi])

    table_files: list[str] = []
    table_files.extend(
        _write_table_pair(
            bench_df,
            dst_path,
            "table01_aid_benchmark",
            caption="Bảng tổng hợp hiệu năng các mô hình phát hiện sự cố AID",
            label="tab:aid_benchmark",
        )
    )
    table_files.extend(
        _write_table_pair(
            seg_behavior_df,
            dst_path,
            "table02_segmented_behavior",
            caption="Phân tích hiệu năng AID phân tầng theo hành vi lái xe (vn_standard vs vn_bad)",
            label="tab:segmented_behavior",
        )
    )
    table_files.extend(
        _write_table_pair(
            vsl_kpi_df,
            dst_path,
            "table03_vsl_kpi_summary",
            caption="Tổng hợp KPI hiệu quả điều tiết tốc độ biến thiên VSL",
            label="tab:vsl_kpi",
        )
    )

    boot_cfg = load_config().get("evaluation", {}).get("bootstrap", {})
    n_bootstrap = int(boot_cfg.get("n_bootstrap", 500))
    ci_level = float(boot_cfg.get("ci_level", 0.95))
    random_state = int(boot_cfg.get("random_state", 42))
    ci_rows: list[dict[str, Any]] = []
    for m_name in MODEL_ORDER:
        if m_name not in predictions:
            continue
        ci = compute_aid_bootstrap_ci(
            gt_df,
            predictions[m_name],
            n_bootstrap=n_bootstrap,
            ci_level=ci_level,
            random_state=random_state,
        )
        ci_rows.append(
            {
                "model_name": m_name,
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
    ci_df = pd.DataFrame(ci_rows)
    table_files.extend(
        _write_table_pair(
            ci_df,
            dst_path,
            "table04_bootstrap_ci",
            caption="Khoảng tin cậy Bootstrap 95% cho các chỉ số AID (DR, FAR, MTTD, PI)",
            label="tab:bootstrap_ci",
        )
    )

    mcnemar_df = compute_pairwise_mcnemar_matrix(gt_df, predictions, model_order=MODEL_ORDER)
    table_files.extend(
        _write_table_pair(
            mcnemar_df,
            dst_path,
            "table05_mcnemar_pairwise",
            caption="Kết quả kiểm định cặp McNemar giữa các mô hình AID",
            label="tab:mcnemar_pairwise",
        )
    )

    vsl_safety_df = pd.DataFrame([compute_vsl_safety_metrics(vsl_df)])
    table_files.extend(
        _write_table_pair(
            vsl_safety_df,
            dst_path,
            "table06_vsl_safety_compliance",
            caption="Kiểm định an toàn chuyển bậc gantry (<= 20 km/h) và độ mượt tốc độ VSL",
            label="tab:vsl_safety",
        )
    )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "processed_dir": str(proc_path),
        "output_dir": str(out_path),
        "assets_dir": str(dst_path),
        "scenario_id": chosen_scenario,
        "showcase_timestamp_s": showcase_ts,
        "primary_model": primary_model,
        "compare_model": resolved_compare,
        "sim_to_real_source": "real_csv" if is_real_s2r else "demo_trace",
        "formats": list(formats),
        "width_px": width,
        "height_px": height,
        "scale": scale,
        "effective_dpi_approx": int(round(scale * 100)),
        "figures": figure_entries,
        "tables": table_files,
    }
    manifest_path = dst_path / "asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Light-Theme 300 DPI Plotly report figures and Markdown/LaTeX tables."
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DATA_DIR)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--scenario-id", type=str, default=None)
    parser.add_argument("--primary-model", type=str, default="cal_8")
    parser.add_argument("--compare-model", type=str, default="mlp")
    parser.add_argument("--formats", nargs="+", default=["png", "svg"])
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=620)
    parser.add_argument("--scale", type=float, default=3.0)
    parser.add_argument("--allow-html-fallback", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cmp_model = None if str(args.compare_model).lower() == "none" else args.compare_model
    manifest = export_report_assets(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        assets_dir=args.assets_dir,
        scenario_id=args.scenario_id,
        primary_model=args.primary_model,
        compare_model=cmp_model,
        formats=tuple(args.formats),
        width=args.width,
        height=args.height,
        scale=args.scale,
        allow_html_fallback=args.allow_html_fallback,
    )
    print(
        f"Exported {len(manifest['figures'])} figures and {len(manifest['tables'])} tables "
        f"to {manifest['assets_dir']}"
    )


if __name__ == "__main__":
    main()
