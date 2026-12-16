"""TMC Streamlit Control Room Dashboard for Vietnam Expressway AID & VSL (TV 5B)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import (  # noqa: E402
    OUTPUT_DATA_DIR,
    PROCESSED_DATA_DIR,
    STATION_IDS,
    STATION_PAIRS,
    STATION_POSITIONS_M,
)
from src.tv2_sensor_pipeline.video_virtual_loop import (  # noqa: E402
    FrameDetection,
    VirtualLoopAggregator,
    VirtualLoopZone,
)
from src.tv3_california.algorithms import California8Detector  # noqa: E402
from src.tv4_ml_vsl.vsl_controller import RuleBasedVSLController  # noqa: E402
from src.tv5_eval_dashboard.metrics import (  # noqa: E402
    compute_confusion_matrix,
    compute_roc_data,
    compute_segmented_aid_metrics,
    compute_vsl_kpi_summary,
)

MODEL_ORDER: tuple[str, ...] = ("cal_orig", "cal_7", "cal_8", "rf", "mlp")
MODEL_LABELS: dict[str, str] = {
    "cal_orig": "California Original",
    "cal_7": "California #7 (Persistence)",
    "cal_8": "California #8 (Wave Suppression)",
    "rf": "Random Forest (LOSO)",
    "mlp": "MLP Neural Net (LOSO)",
}
MODEL_COLORS: dict[str, str] = {
    "cal_orig": "#94A3B8",
    "cal_7": "#F59E0B",
    "cal_8": "#10B981",
    "rf": "#38BDF8",
    "mlp": "#A78BFA",
}

TMC_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

section[data-testid="stSidebar"] {
    background-color: #0F172A;
    border-right: 1px solid #1E293B;
}

div[data-testid="stMetric"] {
    background: linear-gradient(180deg, #111C33 0%, #0F172A 100%);
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 14px 18px;
    box-shadow: 0 4px 14px rgba(2, 6, 23, 0.45);
}

div[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    color: #F8FAFC;
}

div[data-testid="stMetricLabel"] p {
    color: #94A3B8;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}

.tmc-header {
    background: linear-gradient(135deg, #0F172A 0%, #172554 55%, #0F172A 100%);
    border: 1px solid #1E3A8A;
    border-radius: 14px;
    padding: 18px 24px;
    margin-bottom: 18px;
}

.tmc-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0;
    letter-spacing: -0.01em;
}

.tmc-subtitle {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #93C5FD;
    margin-top: 6px;
}

.gantry-strip {
    display: grid;
    grid-template-columns: repeat(11, minmax(58px, 1fr));
    gap: 8px;
    width: 100%;
    max-width: 100%;
    box-sizing: border-box;
    background-color: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 16px 12px;
    margin: 12px 0 18px 0;
    overflow-x: auto;
}

@media (max-width: 1024px) {
    .gantry-strip {
        grid-template-columns: repeat(auto-fit, minmax(70px, 1fr));
    }
}

.gantry-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
}

.vsl-sign {
    width: 56px;
    height: 56px;
    border-radius: 50%;
    background-color: #F8FAFC;
    color: #0F172A;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 700;
}

.vsl-sign-normal {
    border: 5px solid #10B981;
    box-shadow: 0 0 12px rgba(16, 185, 129, 0.35);
}

.vsl-sign-restricted {
    border: 5px solid #EF4444;
    box-shadow: 0 0 16px rgba(239, 68, 68, 0.65);
}

.gantry-station {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    color: #E2E8F0;
}

.gantry-km {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #64748B;
}
</style>
"""


def _resolve_data_dirs() -> tuple[Path, Path]:
    """Resolve processed and output directories with optional env var overrides."""
    processed_env = os.environ.get("ITS_PROCESSED_DIR")
    output_env = os.environ.get("ITS_OUTPUT_DIR")
    processed_dir = Path(processed_env) if processed_env else PROCESSED_DATA_DIR
    output_dir = Path(output_env) if output_env else OUTPUT_DATA_DIR
    return processed_dir, output_dir


def _format_reduction_delta(pct: float) -> str:
    """Format a VSL reduction percentage so reductions display as '-X.X%'."""
    if pct >= 0.0:
        return f"-{pct:.1f}%"
    return f"+{abs(pct):.1f}%"


def _load_datasets(
    processed_dir: Path,
    output_dir: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, pd.DataFrame],
] | None:
    """Load required CSV artifacts; return None if any required file is missing."""
    sensor_path = processed_dir / "sensor_data.csv"
    gt_path = processed_dir / "ground_truth.csv"
    vsl_path = output_dir / "vsl_comparison.csv"
    summary_path = output_dir / "metrics_summary.csv"

    required_files = [sensor_path, gt_path, vsl_path, summary_path]
    if any(not p.is_file() or p.stat().st_size == 0 for p in required_files):
        return None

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
    return sensor_df, gt_df, vsl_df, summary_df, predictions


def _compute_gantry_speeds_at_timestamp(
    scenario_sensor_df: pd.DataFrame,
    scenario_pred_df: pd.DataFrame,
    selected_ts: int,
) -> dict[str, float]:
    """Run RuleBasedVSLController causally up to selected_ts to get S00..S10 signs."""
    controller = RuleBasedVSLController()
    sensor_upto = scenario_sensor_df[scenario_sensor_df["timestamp"] <= selected_ts]
    pred_upto = scenario_pred_df[scenario_pred_df["timestamp"] <= selected_ts]

    pred_by_ts: dict[int, list[dict[str, Any]]] = {
        int(ts): grp[["pair_id", "alarm_state", "pred_incident"]].to_dict("records")
        for ts, grp in pred_upto.groupby("timestamp", sort=True)
    }

    latest_limits: dict[str, float] = {sid: 100.0 for sid in STATION_IDS}
    for ts, grp in sensor_upto.groupby("timestamp", sort=True):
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
        latest_limits = controller.compute_speed_limits(ts_int, alarms, snapshot)
    return latest_limits


def _render_gantry_html(gantry_speeds: dict[str, float]) -> str:
    """Render 11 circular VSL gantry signs (100 green ring; 80/60 red ring)."""
    items: list[str] = []
    for sid in STATION_IDS:
        limit = int(round(gantry_speeds.get(sid, 100.0)))
        sign_cls = "vsl-sign-normal" if limit >= 100 else "vsl-sign-restricted"
        km_label = f"{STATION_POSITIONS_M[sid] / 1000.0:.1f} km"
        items.append(
            f'<div class="gantry-item">'
            f'<div class="vsl-sign {sign_cls}">{limit}</div>'
            f'<div class="gantry-station">{sid}</div>'
            f'<div class="gantry-km">{km_label}</div>'
            f"</div>"
        )
    return f'<div class="gantry-strip">{"".join(items)}</div>'


def _build_corridor_profile_figure(
    snap_df: pd.DataFrame,
    active_alarm_pairs: list[str],
) -> go.Figure:
    """Create dual-axis Plotly Occupancy (bar) + Speed (line) corridor profile."""
    ordered = snap_df.set_index("station_id").reindex(STATION_IDS).reset_index()
    occ_vals = ordered["occupancy_pct"].to_numpy(dtype=float)
    spd_vals = ordered["speed_kmh"].to_numpy(dtype=float)

    bar_colors = [
        "#EF4444" if occ >= 30.0 else "#F59E0B" if occ >= 20.0 else "#0EA5E9"
        for occ in occ_vals
    ]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=STATION_IDS,
            y=occ_vals,
            name="Chiếm dụng (%)",
            marker_color=bar_colors,
            opacity=0.82,
            hovertemplate="Trạm %{x}<br>Occupancy: %{y:.1f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=STATION_IDS,
            y=spd_vals,
            name="Tốc độ (km/h)",
            mode="lines+markers",
            line={"color": "#38BDF8", "width": 3},
            marker={"size": 8, "color": "#E0F2FE", "line": {"color": "#0284C7", "width": 2}},
            hovertemplate="Trạm %{x}<br>Tốc độ: %{y:.1f} km/h<extra></extra>",
        ),
        secondary_y=True,
    )

    pair_lookup = {pair_id: (up_s, down_s) for pair_id, up_s, down_s in STATION_PAIRS}
    for pair_id in active_alarm_pairs:
        if pair_id in pair_lookup:
            up_s, down_s = pair_lookup[pair_id]
            fig.add_vrect(
                x0=up_s,
                x1=down_s,
                fillcolor="rgba(239, 68, 68, 0.16)",
                line_width=1,
                line_color="rgba(239, 68, 68, 0.7)",
                annotation_text=f"Sự cố {pair_id}",
                annotation_position="top left",
                annotation_font_color="#FCA5A5",
            )

    fig.update_layout(
        title="Hồ sơ Chiếm dụng & Tốc độ dọc tuyến 5 km (S00 → S10)",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1120",
        font={"family": "Inter, sans-serif", "color": "#E2E8F0"},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.26,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 48, "r": 48, "t": 56, "b": 96},
        height=440,
    )
    fig.update_xaxes(title_text="Trạm cảm biến vòng từ E1", gridcolor="#1E293B")
    fig.update_yaxes(
        title_text="Tỷ lệ chiếm dụng (%)",
        range=[0, 100],
        gridcolor="#1E293B",
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Tốc độ trung bình (km/h)",
        range=[0, 115],
        showgrid=False,
        secondary_y=True,
    )
    return fig


def _build_roc_figure(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
) -> go.Figure:
    """Create multi-model Plotly ROC curve figure."""
    fig = go.Figure()
    for model_name in MODEL_ORDER:
        if model_name not in predictions:
            continue
        try:
            fpr, tpr, auc_val = compute_roc_data(gt_df, predictions[model_name])
        except ValueError:
            continue
        label = f"{MODEL_LABELS.get(model_name, model_name)} (AUC = {auc_val:.4f})"
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=label,
                line={"color": MODEL_COLORS.get(model_name, "#38BDF8"), "width": 2.6},
                hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>" + label + "</extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Ngẫu nhiên (AUC = 0.50)",
            line={"color": "#475569", "width": 1.5, "dash": "dash"},
        )
    )

    fig.update_layout(
        title="Đường cong ROC — So sánh 5 mô hình AID (California vs ML)",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1120",
        font={"family": "Inter, sans-serif", "color": "#E2E8F0"},
        xaxis={"title": "False Positive Rate (FPR)", "range": [0, 1], "gridcolor": "#1E293B"},
        yaxis={"title": "True Positive Rate (TPR)", "range": [0, 1.02], "gridcolor": "#1E293B"},
        legend={"yanchor": "bottom", "y": 0.04, "xanchor": "right", "x": 0.98},
        margin={"l": 50, "r": 30, "t": 54, "b": 46},
        height=430,
    )
    return fig


def _build_vsl_delay_figure(vsl_df: pd.DataFrame) -> go.Figure:
    """Plot cumulative corridor delay comparing VSL OFF vs VSL ON (multi-scenario safe)."""
    agg = (
        vsl_df.groupby(["vsl_enabled", "scenario_id", "timestamp"], sort=True)
        .agg({"total_delay_veh_hr": "max"})
        .groupby(["vsl_enabled", "timestamp"], sort=True)
        .sum()
        .reset_index()
    )

    no_vsl = agg[agg["vsl_enabled"] == 0]
    with_vsl = agg[agg["vsl_enabled"] == 1]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=no_vsl["timestamp"] / 60.0,
            y=no_vsl["total_delay_veh_hr"],
            mode="lines",
            name="Không VSL (Baseline)",
            line={"color": "#EF4444", "width": 2.8, "dash": "dot"},
            hovertemplate="t = %{x:.1f} phút<br>Độ trễ: %{y:.2f} xe·giờ<extra>Không VSL</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=with_vsl["timestamp"] / 60.0,
            y=with_vsl["total_delay_veh_hr"],
            mode="lines",
            name="Có VSL (Điều tiết tự động 100→80→60)",
            line={"color": "#10B981", "width": 3.0},
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.14)",
            hovertemplate="t = %{x:.1f} phút<br>Độ trễ: %{y:.2f} xe·giờ<extra>Có VSL</extra>",
        )
    )

    fig.update_layout(
        title={"text": "Độ trễ tích lũy toàn tuyến: Không VSL vs Có VSL", "y": 0.96, "x": 0.0, "xanchor": "left"},
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1120",
        font={"family": "Inter, sans-serif", "color": "#E2E8F0"},
        xaxis={"title": "Thời gian mô phỏng (phút)", "gridcolor": "#1E293B"},
        yaxis={"title": "Tổng độ trễ tích lũy (xe·giờ)", "gridcolor": "#1E293B"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        margin={"l": 52, "r": 30, "t": 88, "b": 46},
        height=430,
    )
    return fig


def _build_confusion_matrix_figure(cm: dict[str, int], model_label: str) -> go.Figure:
    """Create a dark-theme 2x2 Confusion Matrix heatmap for interval-pair predictions."""
    z_vals = [
        [int(cm["TN"]), int(cm["FP"])],
        [int(cm["FN"]), int(cm["TP"])],
    ]
    text_labels = [
        [f"TN<br><b>{cm['TN']:,}</b>", f"FP<br><b>{cm['FP']:,}</b>"],
        [f"FN<br><b>{cm['FN']:,}</b>", f"TP<br><b>{cm['TP']:,}</b>"],
    ]
    x_labels = ["Dự đoán: 0 (BT)", "Dự đoán: 1 (Sự cố)"]
    y_labels = ["Thực tế: 0 (BT)", "Thực tế: 1 (Sự cố)"]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=y_labels,
            text=text_labels,
            texttemplate="%{text}",
            textfont={"size": 15, "color": "#F8FAFC", "family": "JetBrains Mono, monospace"},
            colorscale=[[0.0, "#111827"], [0.5, "#1E3A8A"], [1.0, "#0284C7"]],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Số chu kỳ: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": f"Confusion Matrix<br><sup>{model_label}</sup>", "y": 0.95},
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1120",
        font={"family": "Inter, sans-serif", "color": "#E2E8F0"},
        yaxis={"autorange": "reversed"},
        margin={"l": 16, "r": 16, "t": 68, "b": 40},
        height=430,
    )
    return fig


def _build_segmented_dataframe(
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
                        "wave_false_alarms": seg_metrics["wave_false_alarms"],
                    }
                )
    return pd.DataFrame(rows)


def _build_segmented_bar_figure(
    seg_df: pd.DataFrame,
    dimension: str,
    metric_col: str,
    metric_label: str,
) -> go.Figure:
    """Create grouped bar chart comparing models across segments in one dimension."""
    sub = seg_df[seg_df["dimension"] == dimension].copy()
    fig = go.Figure()
    for model_name in MODEL_ORDER:
        m_df = sub[sub["model_name"] == model_name]
        if m_df.empty:
            continue
        y_vals = pd.to_numeric(m_df[metric_col], errors="coerce").fillna(0.0)
        fig.add_trace(
            go.Bar(
                x=m_df["segment"],
                y=y_vals,
                name=MODEL_LABELS.get(model_name, model_name),
                marker_color=MODEL_COLORS.get(model_name, "#38BDF8"),
                hovertemplate=(
                    "Phân nhóm: %{x}<br>"
                    + f"{metric_label}: "
                    + "%{y:.4f}<extra>"
                    + MODEL_LABELS.get(model_name, model_name)
                    + "</extra>"
                ),
            )
        )

    fig.update_layout(
        title=f"So sánh theo phân tầng — {metric_label}",
        barmode="group",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1120",
        font={"family": "Inter, sans-serif", "color": "#E2E8F0"},
        xaxis={"title": "Phân nhóm kịch bản", "gridcolor": "#1E293B"},
        yaxis={"title": metric_label, "gridcolor": "#1E293B"},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.32,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 50, "r": 25, "t": 54, "b": 130},
        height=460,
    )
    return fig


def _build_vsl_station_impact_figure(vsl_df: pd.DataFrame) -> go.Figure:
    """Plot per-station (S00..S10) max queue length and total hard braking: VSL OFF vs ON."""
    grouped = (
        vsl_df.groupby(["vsl_enabled", "station_id"], sort=True)
        .agg({"queue_length_m": "max", "hard_braking_count": "sum"})
        .reset_index()
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Chiều dài hàng chờ tối đa theo trạm (m)",
            "Tổng số lượt phanh gấp theo trạm (lượt)",
        ),
    )

    for vsl_flag, label, color in (
        (0, "Không VSL (Baseline)", "#EF4444"),
        (1, "Có VSL (100→80→60)", "#10B981"),
    ):
        sub = (
            grouped[grouped["vsl_enabled"] == vsl_flag]
            .set_index("station_id")
            .reindex(STATION_IDS)
            .fillna(0.0)
            .reset_index()
        )
        fig.add_trace(
            go.Bar(
                x=sub["station_id"],
                y=sub["queue_length_m"],
                name=label,
                marker_color=color,
                opacity=0.88,
                showlegend=True,
                hovertemplate="Trạm %{x}<br>Hàng chờ max: %{y:.1f} m<extra>" + label + "</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=sub["station_id"],
                y=sub["hard_braking_count"],
                name=label,
                marker_color=color,
                opacity=0.88,
                showlegend=False,
                hovertemplate="Trạm %{x}<br>Phanh gấp: %{y:,} lượt<extra>" + label + "</extra>",
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        barmode="group",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1120",
        font={"family": "Inter, sans-serif", "color": "#E2E8F0"},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 48, "r": 28, "t": 56, "b": 96},
        height=420,
    )
    fig.update_xaxes(title_text="Trạm cảm biến", gridcolor="#1E293B", row=1, col=1)
    fig.update_xaxes(title_text="Trạm cảm biến", gridcolor="#1E293B", row=1, col=2)
    fig.update_yaxes(title_text="Hàng chờ (m)", gridcolor="#1E293B", row=1, col=1)
    fig.update_yaxes(title_text="Số lượt phanh gấp", gridcolor="#1E293B", row=1, col=2)
    return fig


def _build_demo_sim_to_real_bundle() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
            dets.append(FrameDetection(track_id=2000 + (sec // 5), cx_norm=0.45, cy_norm=0.72, speed_kmh=19.0))
            if sec % 12 == 0:
                dets.append(FrameDetection(track_id=5000 + sec, cx_norm=0.90, cy_norm=0.72, speed_kmh=42.0))
            if sec % 15 == 0:
                dets.append(FrameDetection(track_id=3000 + sec, cx_norm=0.45, cy_norm=0.35, speed_kmh=89.0))
        agg.update_frame(sec, dets)

    video_df = agg.to_dataframe()
    cal8 = California8Detector()
    pred_cal8 = cal8.detect_batch(video_df)

    # Synthetic calibrated MLP reference scores aligned with virtual-loop contrast + emergency flow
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


def _load_sim_to_real_bundle(
    processed_dir: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Load real Sim-to-Real CCTV CSV outputs if present; otherwise return demo trace."""
    s2r_dir = output_dir / "sim_to_real"
    video_csv = processed_dir / "video_sensor_data.csv"
    cal8_csv = s2r_dir / "predictions_video_cal_8.csv"
    mlp_csv = s2r_dir / "predictions_video_mlp.csv"
    vsl_csv = s2r_dir / "advisory_vsl_video.csv"

    if all(p.is_file() and p.stat().st_size > 0 for p in (video_csv, cal8_csv, mlp_csv, vsl_csv)):
        return (
            pd.read_csv(video_csv),
            pd.read_csv(cal8_csv),
            pd.read_csv(mlp_csv),
            pd.read_csv(vsl_csv),
            True,
        )

    video_df, pred_cal8, pred_mlp, advisory_df = _build_demo_sim_to_real_bundle()
    return video_df, pred_cal8, pred_mlp, advisory_df, False


def _filter_sim_to_real_clip(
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


def _build_sim_to_real_detail_table(
    video_clip_df: pd.DataFrame,
    pred_clip_cal8: pd.DataFrame,
    pred_clip_mlp: pd.DataFrame,
) -> pd.DataFrame:
    """Build 30s comparison table for a single CCTV clip without Cartesian duplication."""
    s00_tbl = (
        video_clip_df[video_clip_df["station_id"] == "S00"][
            ["timestamp", "occupancy_pct", "speed_kmh", "emergency_lane_flow_vph"]
        ]
        .rename(
            columns={
                "timestamp": "t (s)",
                "occupancy_pct": "S00 Occ (%)",
                "speed_kmh": "S00 Speed (km/h)",
                "emergency_lane_flow_vph": "Làn KC (vph)",
            }
        )
    )
    c8_tbl = pred_clip_cal8[["timestamp", "pred_incident", "score"]].rename(
        columns={"timestamp": "t (s)", "pred_incident": "Cal#8 Alarm", "score": "Cal#8 Score"}
    )
    mlp_tbl = pred_clip_mlp[["timestamp", "pred_incident", "score"]].rename(
        columns={"timestamp": "t (s)", "pred_incident": "MLP Alarm", "score": "MLP Score"}
    )
    return s00_tbl.merge(c8_tbl, on="t (s)").merge(mlp_tbl, on="t (s)")


def _build_sim_to_real_timeline_figure(
    video_sensor_df: pd.DataFrame,
    pred_cal8: pd.DataFrame,
    pred_mlp: pd.DataFrame,
) -> go.Figure:
    """Build 2-panel Sim-to-Real telemetry chart: Virtual Loop Occ% & Cal#8 vs MLP scores."""
    s00 = video_sensor_df[video_sensor_df["station_id"] == "S00"].sort_values("timestamp")
    s01 = video_sensor_df[video_sensor_df["station_id"] == "S01"].sort_values("timestamp")
    c8 = pred_cal8.sort_values("timestamp")
    mlp = pred_mlp.sort_values("timestamp")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Vòng Dò Ảo CCTV: S00 Thượng Lưu vs S01 Hạ Lưu",
            "Điểm Cảnh Báo Sự Cố: California #8 vs MLP",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=s00["timestamp"],
            y=s00["occupancy_pct"],
            name="S00 Thượng lưu (Occ %)",
            mode="lines+markers",
            line=dict(color="#F97316", width=2.6),
            marker=dict(size=7),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=s01["timestamp"],
            y=s01["occupancy_pct"],
            name="S01 Hạ lưu (Occ %)",
            mode="lines+markers",
            line=dict(color="#38BDF8", width=2.4, dash="dot"),
            marker=dict(size=6),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=c8["timestamp"],
            y=c8["score"],
            name="California #8 (Score)",
            mode="lines+markers",
            line=dict(color=MODEL_COLORS["cal_8"], width=2.8),
            marker=dict(size=8),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=mlp["timestamp"],
            y=mlp["score"],
            name="MLP Neural Net (Score)",
            mode="lines+markers",
            line=dict(color=MODEL_COLORS["mlp"], width=2.8),
            marker=dict(size=8, symbol="diamond"),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=0.5,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text="Ngưỡng cảnh báo (0.50)",
        annotation_font_color="#FCA5A5",
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Occupancy (%)", range=[0, 108], gridcolor="#1E293B", row=1, col=1)
    fig.update_yaxes(title_text="Incident Score", range=[0, 1.08], gridcolor="#1E293B", row=2, col=1)
    fig.update_xaxes(title_text="Thời gian video (giây)", gridcolor="#1E293B", row=2, col=1)
    fig.update_layout(
        height=560,
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        font=dict(family="Inter, sans-serif", color="#E2E8F0"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="center",
            x=0.5,
        ),
        margin=dict(l=55, r=25, t=48, b=120),
    )
    return fig


def _render_advisory_vsl_cards_html(
    cal8_min_vsl: float,
    mlp_min_vsl: float,
    cal8_alarms: int,
    mlp_alarms: int,
) -> str:
    """Render side-by-side LED Advisory VSL cards for California #8 vs MLP on CCTV."""
    cards: list[str] = []
    for title, color, vsl_spd, alarms in (
        ("CALIFORNIA #8 (NGƯỠNG VẬT LÝ)", "#10B981", cal8_min_vsl, cal8_alarms),
        ("MLP NEURAL NET (HỌC MÁY)", "#A78BFA", mlp_min_vsl, mlp_alarms),
    ):
        badge_bg = "#DC2626" if alarms > 0 else "#15803D"
        badge_txt = f"PHÁT HIỆN SỰ CỐ ({alarms} chu kỳ)" if alarms > 0 else "KHÔNG PHÁT HIỆN SỰ CỐ"
        sign_border = "#EF4444" if vsl_spd <= 60 else ("#F59E0B" if vsl_spd <= 80 else "#22C55E")
        cards.append(
            f'<div style="flex:1;min-width:260px;background:#111827;border:1px solid #1E293B;'
            f'border-top:3px solid {color};border-radius:10px;padding:14px 18px;'
            f'display:flex;align-items:center;justify-content:space-between;gap:14px;">'
            f'<div>'
            f'<div style="font-size:0.75rem;letter-spacing:0.06em;color:#94A3B8;font-weight:700;">{title}</div>'
            f'<div style="margin-top:6px;display:inline-block;background:{badge_bg};color:#FFFFFF;'
            f'font-size:0.74rem;font-weight:700;padding:3px 9px;border-radius:999px;">{badge_txt}</div>'
            f'<div style="margin-top:8px;font-size:0.8rem;color:#CBD5E1;">Khuyến nghị VSL thượng lưu (S00)</div>'
            f'</div>'
            f'<div style="width:66px;height:66px;border-radius:50%;border:5px solid {sign_border};'
            f'background:#0F172A;display:flex;flex-direction:column;align-items:center;justify-content:center;'
            f'font-family:\'JetBrains Mono\',monospace;">'
            f'<span style="font-size:1.35rem;font-weight:800;color:#F8FAFC;line-height:1;">{int(round(vsl_spd))}</span>'
            f'<span style="font-size:0.58rem;color:#94A3B8;">km/h</span>'
            f'</div>'
            f'</div>'
        )
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:14px;margin:10px 0 18px 0;">'
        + "".join(cards)
        + "</div>"
    )


def main() -> None:
    """Render the 4-tab ITS TMC Control Room Streamlit dashboard."""
    st.set_page_config(
        page_title="TMC Control Room — AID (Cal #8 vs MLP) & VSL: SUMO → Video",
        page_icon="🛣️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(TMC_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="tmc-header">
            <div class="tmc-title">Trung Tâm Điều Hành Giao Thông Cao Tốc (TMC) — AID & VSL</div>
            <div class="tmc-subtitle">
                CORRIDOR: 5.0 KM (3 MAIN + 1 EMERGENCY) &bull;
                CALIFORNIA #8 VS. MLP &bull; VSL: 100 → 80 → 60 KM/H &bull; SIM-TO-REAL CCTV
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    processed_dir, output_dir = _resolve_data_dirs()
    loaded = _load_datasets(processed_dir, output_dir)
    if loaded is None:
        st.warning(
            "Chưa tìm thấy dữ liệu mô phỏng và kết quả phân tích trong "
            f"`{processed_dir}` / `{output_dir}`. "
            "Vui lòng chạy lệnh `python scripts/run_pipeline_demo.py` trước khi mở bảng điều khiển."
        )
        st.stop()
        return

    sensor_df, gt_df, vsl_df, summary_df, predictions = loaded

    # Sidebar controls
    st.sidebar.header("🎛️ Bộ Điều Khiển TMC")
    scenarios = sorted(sensor_df["scenario_id"].astype(str).unique().tolist())
    default_scn_idx = (
        scenarios.index("vn_bad_high_acc2") if "vn_bad_high_acc2" in scenarios else 0
    )
    selected_scenario = st.sidebar.selectbox(
        "Kịch bản cao tốc",
        options=scenarios,
        index=default_scn_idx,
    )

    available_models = [m for m in MODEL_ORDER if m in predictions]
    default_model_idx = (
        available_models.index("cal_8") if "cal_8" in available_models else 0
    )
    selected_model = st.sidebar.selectbox(
        "Thuật toán AID hiển thị",
        options=available_models,
        index=default_model_idx,
        format_func=lambda m: MODEL_LABELS.get(m, m),
    )

    scn_sensor = sensor_df[sensor_df["scenario_id"].astype(str) == selected_scenario]
    scn_gt = gt_df[gt_df["scenario_id"].astype(str) == selected_scenario]
    scn_pred = predictions[selected_model]
    scn_pred = scn_pred[scn_pred["scenario_id"].astype(str) == selected_scenario]

    timestamps = sorted(int(t) for t in scn_sensor["timestamp"].unique().tolist())
    inc_rows = scn_gt[scn_gt["is_incident"] == 1]
    if not inc_rows.empty:
        target_ts = int(inc_rows["incident_start_t"].iloc[0]) + 180
        default_ts = min(timestamps, key=lambda t: abs(t - target_ts))
    else:
        default_ts = timestamps[len(timestamps) // 2]

    selected_ts = int(
        st.sidebar.select_slider(
            "Mốc thời gian giám sát (giây)",
            options=timestamps,
            value=default_ts,
            format_func=lambda t: f"t = {t}s ({t // 60:02d}:{t % 60:02d})",
        )
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🗺️ Bản Đồ Cao Tốc 5 km & VSL",
            "📊 Benchmark AID (California vs MLP)",
            "🚦 Hiệu Quả Điều Tiết VSL",
            "📹 Kiểm Chứng Video Thực Tế (Sim-to-Real)",
        ]
    )

    # ---- TAB 1: Live 5 km Highway Corridor & VSL Gantries ----
    with tab1:
        snap_df = scn_sensor[scn_sensor["timestamp"] == selected_ts].copy()
        pred_snap = scn_pred[scn_pred["timestamp"] == selected_ts].copy()
        active_alarms_df = pred_snap[pred_snap["pred_incident"] == 1]
        active_alarm_pairs = active_alarms_df["pair_id"].astype(str).tolist()

        mean_speed = float(snap_df["speed_kmh"].mean())
        min_spd_row = snap_df.loc[snap_df["speed_kmh"].idxmin()]
        min_speed = float(min_spd_row["speed_kmh"])
        min_speed_station = str(min_spd_row["station_id"])

        max_occ_row = snap_df.loc[snap_df["occupancy_pct"].idxmax()]
        max_occ = float(max_occ_row["occupancy_pct"])
        max_occ_station = str(max_occ_row["station_id"])

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric(
                label="Tốc độ TB tuyến",
                value=f"{mean_speed:.1f} km/h",
                delta=f"t = {selected_ts}s",
                delta_color="off",
            )
        with c2:
            st.metric(
                label="Tốc độ thấp nhất (Min Speed)",
                value=f"{min_speed:.1f} km/h",
                delta=f"Trạm {min_speed_station}",
                delta_color="off",
            )
        with c3:
            st.metric(
                label="Chiếm dụng cao nhất",
                value=f"{max_occ:.1f}%",
                delta=f"Trạm {max_occ_station}",
                delta_color="off",
            )
        with c4:
            alarm_text = (
                ", ".join(active_alarm_pairs) if active_alarm_pairs else "Thông thoáng"
            )
            st.metric(
                label="Báo động sự cố xác nhận",
                value=f"{len(active_alarm_pairs)} / {len(STATION_PAIRS)} cặp",
                delta=alarm_text,
                delta_color="off",
            )

        st.subheader("Biển báo tốc độ biến thiên VSL trên 11 giá long môn (S00 → S10)")
        gantry_speeds = _compute_gantry_speeds_at_timestamp(
            scn_sensor, scn_pred, selected_ts
        )
        st.markdown(_render_gantry_html(gantry_speeds), unsafe_allow_html=True)

        corridor_fig = _build_corridor_profile_figure(snap_df, active_alarm_pairs)
        st.plotly_chart(corridor_fig, width="stretch")

    # ---- TAB 2: AID Benchmark (California vs ML) ----
    with tab2:
        st.subheader("Bảng so sánh chỉ số hiệu năng AID (xếp hạng theo PI tăng dần)")
        display_df = summary_df.copy()
        display_df["Thuật toán"] = display_df["model_name"].map(
            lambda m: MODEL_LABELS.get(str(m), str(m))
        )
        bench_cols = [
            "Thuật toán",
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
            "wave_false_alarms",
        ]
        display_df = display_df[[c for c in bench_cols if c in display_df.columns]].rename(
            columns={
                "model_name": "Mã mô hình",
                "DR_pct": "DR (%)",
                "FAR_pct": "FAR (%)",
                "MTTD_s": "MTTD (s)",
                "ROC_AUC": "ROC-AUC",
                "wave_false_alarms": "Báo giả sóng nén",
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True)

        roc_col, cm_col = st.columns([1.35, 1.0])
        with roc_col:
            roc_fig = _build_roc_figure(gt_df, predictions)
            st.plotly_chart(roc_fig, width="stretch")
        with cm_col:
            selected_cm = compute_confusion_matrix(gt_df, predictions[selected_model])
            cm_fig = _build_confusion_matrix_figure(
                selected_cm, MODEL_LABELS.get(selected_model, selected_model)
            )
            st.plotly_chart(cm_fig, width="stretch")

        st.subheader("Phân tích phân tầng (Hành vi VN / Loại sự cố / Mức lưu lượng)")
        seg_df = _build_segmented_dataframe(gt_df, predictions, sensor_df=sensor_df)
        if not seg_df.empty:
            dim_labels = {
                "by_scenario_group": "Nhóm hành vi (vn_standard vs vn_bad)",
                "by_incident_type": "Loại sự cố (breakdown_1lane vs accident_2lanes)",
                "by_flow_level": "Mức lưu lượng (low / medium / high)",
            }
            metric_labels = {
                "FAR_pct": "FAR (%)",
                "PI": "Performance Index (PI)",
                "DR_pct": "DR (%)",
                "MTTD_s": "MTTD (s)",
                "wave_false_alarms": "Báo giả sóng nén",
            }
            sel_dim_col, sel_met_col = st.columns(2)
            with sel_dim_col:
                selected_dim = st.selectbox(
                    "Chiều phân tích",
                    options=list(dim_labels.keys()),
                    format_func=lambda k: dim_labels[k],
                    key="tab2_seg_dim",
                )
            with sel_met_col:
                selected_metric = st.selectbox(
                    "Chỉ số so sánh",
                    options=list(metric_labels.keys()),
                    format_func=lambda k: metric_labels[k],
                    key="tab2_seg_metric",
                )

            seg_fig = _build_segmented_bar_figure(
                seg_df, selected_dim, selected_metric, metric_labels[selected_metric]
            )
            st.plotly_chart(seg_fig, width="stretch")

            seg_view = seg_df[seg_df["dimension"] == selected_dim].drop(columns=["dimension"]).copy()
            seg_view["Thuật toán"] = seg_view["model_name"].map(
                lambda m: MODEL_LABELS.get(str(m), str(m))
            )
            st.dataframe(seg_view, width="stretch", hide_index=True)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="⬇️ Tải metrics_summary.csv",
                data=summary_df.to_csv(index=False).encode("utf-8"),
                file_name="metrics_summary.csv",
                mime="text/csv",
                key="dl_metrics_summary",
            )
        with dl2:
            st.download_button(
                label="⬇️ Tải metrics_segmented.csv",
                data=seg_df.to_csv(index=False).encode("utf-8"),
                file_name="metrics_segmented.csv",
                mime="text/csv",
                key="dl_metrics_segmented",
            )

    # ---- TAB 3: VSL Control Effectiveness ----
    with tab3:
        st.subheader("Đánh giá hiệu quả điều tiết tốc độ biến thiên VSL (Có VSL vs Không VSL)")
        vsl_kpi = compute_vsl_kpi_summary(vsl_df)

        k1, k2, k3 = st.columns(3)
        with k1:
            st.metric(
                label="Tổng độ trễ toàn tuyến",
                value=f"{vsl_kpi['delay_vsl_veh_hr']:.2f} xe·giờ",
                delta=_format_reduction_delta(vsl_kpi["delay_reduction_pct"]),
                delta_color="inverse",
            )
        with k2:
            st.metric(
                label="Số lượt phanh gấp",
                value=f"{vsl_kpi['hard_braking_vsl']:,} lượt",
                delta=_format_reduction_delta(vsl_kpi["hard_braking_reduction_pct"]),
                delta_color="inverse",
            )
        with k3:
            st.metric(
                label="Chiều dài hàng chờ tối đa",
                value=f"{vsl_kpi['max_queue_vsl_m']:.0f} m",
                delta=_format_reduction_delta(vsl_kpi["max_queue_reduction_pct"]),
                delta_color="inverse",
            )

        vsl_fig = _build_vsl_delay_figure(vsl_df)
        st.plotly_chart(vsl_fig, width="stretch")

        vsl_station_fig = _build_vsl_station_impact_figure(vsl_df)
        st.plotly_chart(vsl_station_fig, width="stretch")

        vsl_kpi_df = pd.DataFrame([vsl_kpi])
        st.download_button(
            label="⬇️ Tải vsl_kpi_summary.csv",
            data=vsl_kpi_df.to_csv(index=False).encode("utf-8"),
            file_name="vsl_kpi_summary.csv",
            mime="text/csv",
            key="dl_vsl_kpi",
        )

    # ---- TAB 4: Sim-to-Real CCTV Video Verification ----
    with tab4:
        st.subheader("Kiểm Chứng Chuyển Giao Từ SUMO Sang Video CCTV Cao Tốc (Sim-to-Real)")
        video_df, pred_v_cal8, pred_v_mlp, adv_vsl_df, is_real_s2r = _load_sim_to_real_bundle(
            processed_dir, output_dir
        )

        if is_real_s2r:
            st.success(
                "Đang hiển thị kết quả **Sim-to-Real thực tế** trích xuất từ video CCTV "
                f"(`{processed_dir / 'video_sensor_data.csv'}`)."
            )
        else:
            st.info(
                "Đang hiển thị **dữ liệu mẫu Virtual Loop CCTV (300s)** để minh họa trực quan. "
                "Để nạp clip thật, chạy `video_virtual_loop.py` → `scripts/run_sim_to_real_eval.py` "
                "hoặc tải trực tiếp clip `.mp4` bên dưới."
            )

        clip_ids = sorted(video_df["scenario_id"].astype(str).unique().tolist())
        if len(clip_ids) > 1:
            selected_clip = st.selectbox(
                "Chọn clip CCTV kiểm chứng",
                options=clip_ids,
                key="s2r_clip_selector",
            )
        else:
            selected_clip = clip_ids[0]

        video_clip_df, pred_clip_cal8, pred_clip_mlp, adv_clip_df = _filter_sim_to_real_clip(
            video_df, pred_v_cal8, pred_v_mlp, adv_vsl_df, selected_clip
        )

        cal8_vsl_rows = adv_clip_df[adv_clip_df["model_name"] == "cal_8"]
        mlp_vsl_rows = adv_clip_df[adv_clip_df["model_name"] == "mlp"]
        cal8_alarms = int(pred_clip_cal8["pred_incident"].sum())
        mlp_alarms = int(pred_clip_mlp["pred_incident"].sum())
        cal8_min_vsl = float(cal8_vsl_rows["advisory_vsl_s00_kmh"].min()) if not cal8_vsl_rows.empty else 100.0
        mlp_min_vsl = float(mlp_vsl_rows["advisory_vsl_s00_kmh"].min()) if not mlp_vsl_rows.empty else 100.0

        st.markdown(
            _render_advisory_vsl_cards_html(cal8_min_vsl, mlp_min_vsl, cal8_alarms, mlp_alarms),
            unsafe_allow_html=True,
        )

        left_col, right_col = st.columns([1.35, 1.0])
        with left_col:
            s2r_fig = _build_sim_to_real_timeline_figure(video_clip_df, pred_clip_cal8, pred_clip_mlp)
            st.plotly_chart(s2r_fig, width="stretch")

        with right_col:
            st.markdown("#### 🎥 Khung Hình Camera CCTV Xác Nhận (TIMS Bước 2)")
            uploaded_clip = st.file_uploader(
                "Tải lên clip CCTV cao tốc cố định (.mp4 / .mov / .avi) để đối chiếu trực quan",
                type=["mp4", "mov", "avi"],
                key="sim_to_real_video_uploader",
            )
            if uploaded_clip is not None:
                st.video(uploaded_clip)
            else:
                st.caption(
                    "Chưa tải clip `.mp4`. Khi trình diễn trước hội đồng, chọn clip CCTV cố định "
                    "tại đây để chiếu song song cùng chuỗi cảm biến vòng dò ảo (S00–S01) và cảnh báo Cal #8 vs. MLP."
                )

        st.markdown("#### 📋 Bảng Đối Chứng Chi Tiết Theo Chu Kỳ 30s (California #8 vs. MLP)")
        merged_tbl = _build_sim_to_real_detail_table(video_clip_df, pred_clip_cal8, pred_clip_mlp)
        st.dataframe(merged_tbl, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
