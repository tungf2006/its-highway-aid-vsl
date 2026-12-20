"""Dual-theme (dark TMC / light 300 DPI print) Plotly figure builders (TV 5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.common.config import PAIR_IDS, STATION_IDS, STATION_PAIRS, STATION_POSITIONS_M
from src.tv5_eval_dashboard.alarm_console import build_parallel_model_comparison_timeline
from src.tv5_eval_dashboard.metrics import (
    compute_incident_detection_delays,
    compute_pr_data,
    compute_roc_data,
)
from src.tv5_eval_dashboard.theme import (
    MODEL_LABELS,
    MODEL_ORDER,
    apply_figure_theme,
    get_model_colors,
)

STATION_DISPLAY_LABELS: dict[str, str] = {
    sid: f"{sid} ({STATION_POSITIONS_M[sid] / 1000.0:.1f} km)" for sid in STATION_IDS
}
PAIR_STATION_LOOKUP: dict[str, tuple[str, str]] = {
    pair_id: (up_s, down_s) for pair_id, up_s, down_s in STATION_PAIRS
}


def build_corridor_profile_figure(
    snap_df: pd.DataFrame,
    active_alarm_pairs: list[str],
    *,
    theme: str = "dark",
) -> go.Figure:
    """Create dual-axis Plotly Occupancy (bar) + Speed (line) corridor profile."""
    ordered = snap_df.set_index("station_id").reindex(STATION_IDS).reset_index()
    occ_vals = ordered["occupancy_pct"].to_numpy(dtype=float)
    spd_vals = ordered["speed_kmh"].to_numpy(dtype=float)

    if theme == "light":
        high_c, med_c, low_c = "#DC2626", "#D97706", "#0284C7"
    else:
        high_c, med_c, low_c = "#EF4444", "#F59E0B", "#0EA5E9"
    bar_colors = [high_c if occ >= 30.0 else med_c if occ >= 20.0 else low_c for occ in occ_vals]
    speed_line_color = "#0369A1" if theme == "light" else "#38BDF8"
    speed_marker_fill = "#FFFFFF" if theme == "light" else "#E0F2FE"
    ann_color = "#991B1B" if theme == "light" else "#FCA5A5"

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=STATION_IDS,
            y=occ_vals,
            name="Chiếm dụng (%)",
            marker_color=bar_colors,
            opacity=0.84,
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
            line={"color": speed_line_color, "width": 3},
            marker={
                "size": 8,
                "color": speed_marker_fill,
                "line": {"color": "#0284C7", "width": 2},
            },
            hovertemplate="Trạm %{x}<br>Tốc độ: %{y:.1f} km/h<extra></extra>",
        ),
        secondary_y=True,
    )

    for pair_id in active_alarm_pairs:
        if pair_id in PAIR_STATION_LOOKUP:
            up_s, down_s = PAIR_STATION_LOOKUP[pair_id]
            fig.add_vrect(
                x0=up_s,
                x1=down_s,
                fillcolor="rgba(239, 68, 68, 0.16)",
                line_width=1,
                line_color="rgba(239, 68, 68, 0.72)",
                annotation_text=f"Sự cố {pair_id}",
                annotation_position="top left",
                annotation_font_color=ann_color,
            )

    fig.update_layout(
        title="Hồ sơ Chiếm dụng & Tốc độ dọc tuyến 5 km (S00 → S10)",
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
    fig.update_xaxes(title_text="Trạm cảm biến vòng từ E1")
    fig.update_yaxes(title_text="Tỷ lệ chiếm dụng (%)", range=[0, 100], secondary_y=False)
    fig.update_yaxes(
        title_text="Tốc độ trung bình (km/h)",
        range=[0, 115],
        showgrid=False,
        secondary_y=True,
    )
    return apply_figure_theme(fig, theme=theme)


def _summarize_model_on_scenario(
    scn_gt: pd.DataFrame,
    pred_df: pd.DataFrame,
    incident_pairs: list[str],
    incident_start_t: int | None,
) -> dict[str, Any]:
    alarms = pred_df[pred_df["pred_incident"] == 1].copy()
    if alarms.empty:
        return {
            "alarm_points": 0,
            "first_detection_t": None,
            "first_detection_pair": None,
            "mttd_s": None,
            "false_alarm_points": 0,
        }

    gt_flags = scn_gt[["timestamp", "pair_id", "is_incident"]].copy()
    gt_flags["timestamp"] = gt_flags["timestamp"].astype(int)
    gt_flags["pair_id"] = gt_flags["pair_id"].astype(str)

    alarms["timestamp"] = alarms["timestamp"].astype(int)
    alarms["pair_id"] = alarms["pair_id"].astype(str)
    merged = alarms.merge(gt_flags, on=["timestamp", "pair_id"], how="left")
    merged["is_incident"] = merged["is_incident"].fillna(0).astype(int)

    false_alarms = int((merged["is_incident"] == 0).sum())
    first_det_t: int | None = None
    first_det_pair: str | None = None
    mttd_s: float | None = None

    if incident_start_t is not None and incident_pairs:
        true_hits = merged[
            (merged["is_incident"] == 1)
            & (merged["pair_id"].isin(incident_pairs))
            & (merged["timestamp"] >= incident_start_t)
        ].sort_values("timestamp")
        if not true_hits.empty:
            first_det_t = int(true_hits["timestamp"].iloc[0])
            first_det_pair = str(true_hits["pair_id"].iloc[0])
            mttd_s = float(first_det_t - incident_start_t)

    return {
        "alarm_points": int(len(alarms)),
        "first_detection_t": first_det_t,
        "first_detection_pair": first_det_pair,
        "mttd_s": mttd_s,
        "false_alarm_points": false_alarms,
    }


def summarize_scenario_detections(
    scn_gt: pd.DataFrame,
    primary_pred: pd.DataFrame,
    *,
    compare_pred: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Summarize GT incident window, compression waves, and MTTD for primary/compare models."""
    inc_rows = scn_gt[scn_gt["is_incident"] == 1]
    has_incident = not inc_rows.empty
    incident_pairs: list[str] = []
    incident_start_t: int | None = None
    incident_end_t: int | None = None

    if has_incident:
        incident_pairs = sorted(inc_rows["pair_id"].astype(str).unique().tolist())
        incident_start_t = int(inc_rows["incident_start_t"].iloc[0])
        incident_end_t = int(inc_rows["incident_end_t"].iloc[0])

    wave_points = 0
    if "is_compression_wave" in scn_gt.columns:
        wave_points = int((scn_gt["is_compression_wave"].astype(int) == 1).sum())

    primary_summary = _summarize_model_on_scenario(scn_gt, primary_pred, incident_pairs, incident_start_t)
    compare_summary = (
        _summarize_model_on_scenario(scn_gt, compare_pred, incident_pairs, incident_start_t)
        if compare_pred is not None
        else None
    )

    return {
        "has_incident": has_incident,
        "incident_pairs": incident_pairs,
        "incident_start_t": incident_start_t,
        "incident_end_t": incident_end_t,
        "compression_wave_points": wave_points,
        "primary": primary_summary,
        "compare": compare_summary,
    }


def build_space_time_heatmap_figure(
    scn_sensor: pd.DataFrame,
    scn_gt: pd.DataFrame,
    scn_pred: pd.DataFrame,
    *,
    metric: str = "speed_kmh",
    current_ts: int | None = None,
    compare_pred: pd.DataFrame | None = None,
    model_label: str = "AID",
    compare_label: str | None = None,
    theme: str = "dark",
) -> go.Figure:
    """Build ITS Space-Time heatmap (time vs S00..S10) with GT, wave, alarm & cursor overlays."""
    if metric not in {"speed_kmh", "occupancy_pct"}:
        raise ValueError(
            f"Unsupported space-time metric: {metric!r}; expected 'speed_kmh' or 'occupancy_pct'"
        )

    pivot = (
        scn_sensor.pivot_table(
            index="station_id",
            columns="timestamp",
            values=metric,
            aggfunc="mean",
        )
        .reindex(STATION_IDS)
        .sort_index(axis=1)
    )
    ts_seconds = [int(t) for t in pivot.columns.tolist()]
    ts_minutes = [t / 60.0 for t in ts_seconds]
    y_labels = [STATION_DISPLAY_LABELS[sid] for sid in STATION_IDS]
    z_matrix = pivot.to_numpy(dtype=float)

    if metric == "speed_kmh":
        colorscale = "RdYlGn"
        zmin, zmax = 0.0, 110.0
        cb_title = "Tốc độ (km/h)"
        metric_title = "Tốc độ (km/h)"
        hover_unit = "km/h"
    else:
        colorscale = "YlOrRd"
        zmin, zmax = 0.0, 75.0
        cb_title = "Chiếm dụng (%)"
        metric_title = "Tỷ lệ chiếm dụng (%)"
        hover_unit = "%"

    text_color = "#0F172A" if theme == "light" else "#F8FAFC"
    gt_border_color = "#0F172A" if theme == "light" else "#F8FAFC"
    primary_marker_color = "#2563EB" if theme == "light" else "#38BDF8"
    compare_marker_color = "#7C3AED" if theme == "light" else "#C084FC"
    cursor_color = "#0F172A" if theme == "light" else "#F8FAFC"

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=ts_minutes,
            y=y_labels,
            z=z_matrix,
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            colorbar={
                "title": {"text": cb_title, "font": {"color": text_color}},
                "tickfont": {"color": text_color},
            },
            hovertemplate=(
                "Thời gian: %{x:.1f} phút<br>"
                "Vị trí: %{y}<br>"
                f"{metric_title}: "
                "%{z:.1f} "
                f"{hover_unit}<extra></extra>"
            ),
            name=metric_title,
        )
    )

    summary = summarize_scenario_detections(scn_gt, scn_pred, compare_pred=compare_pred)

    # GT incident window dashed rectangle(s)
    if summary["has_incident"]:
        x0 = float(summary["incident_start_t"]) / 60.0
        x1 = float(summary["incident_end_t"]) / 60.0
        for pair_id in summary["incident_pairs"]:
            if pair_id in PAIR_STATION_LOOKUP:
                up_s, down_s = PAIR_STATION_LOOKUP[pair_id]
                fig.add_shape(
                    type="rect",
                    x0=x0,
                    x1=x1,
                    y0=STATION_DISPLAY_LABELS[up_s],
                    y1=STATION_DISPLAY_LABELS[down_s],
                    line={"color": gt_border_color, "width": 2.4, "dash": "dash"},
                    fillcolor="rgba(255, 255, 255, 0.08)",
                )
        first_pair = summary["incident_pairs"][0]
        up_first = PAIR_STATION_LOOKUP.get(first_pair, ("S00", "S01"))[0]
        fig.add_annotation(
            x=x0,
            y=STATION_DISPLAY_LABELS[up_first],
            text=f"Sự cố thật (GT: {first_pair})",
            showarrow=True,
            arrowhead=2,
            ax=22,
            ay=-34,
            bgcolor="rgba(15, 23, 42, 0.85)" if theme == "dark" else "rgba(255, 255, 255, 0.92)",
            bordercolor=gt_border_color,
            font={"size": 11, "color": text_color},
        )

    # GT compression wave markers
    if "is_compression_wave" in scn_gt.columns:
        waves = scn_gt[scn_gt["is_compression_wave"].astype(int) == 1]
        if not waves.empty:
            wave_x = waves["timestamp"].astype(float) / 60.0
            wave_y = [
                STATION_DISPLAY_LABELS.get(str(s), str(s)) for s in waves["upstream_station"].astype(str)
            ]
            fig.add_trace(
                go.Scatter(
                    x=wave_x,
                    y=wave_y,
                    mode="markers",
                    name="Sóng nén xe tải (GT)",
                    marker={
                        "symbol": "diamond-open",
                        "size": 9,
                        "color": "#F59E0B",
                        "line": {"width": 2, "color": "#F59E0B"},
                    },
                    hovertemplate="Sóng nén GT<br>t = %{x:.1f} phút<br>%{y}<extra></extra>",
                )
            )

    # Primary model alarm markers + MTTD callout
    prim_alarms = scn_pred[
        (scn_pred["pred_incident"] == 1) & (scn_pred["pair_id"].astype(str).isin(PAIR_STATION_LOOKUP))
    ]
    if not prim_alarms.empty:
        prim_x = prim_alarms["timestamp"].astype(float) / 60.0
        prim_y = [
            STATION_DISPLAY_LABELS[PAIR_STATION_LOOKUP[p][0]] for p in prim_alarms["pair_id"].astype(str)
        ]
        fig.add_trace(
            go.Scatter(
                x=prim_x,
                y=prim_y,
                mode="markers",
                name=f"Cảnh báo {model_label}",
                marker={
                    "symbol": "star",
                    "size": 10,
                    "color": primary_marker_color,
                    "line": {"width": 1, "color": "#0F172A"},
                },
                hovertemplate=(f"{model_label}<br>t = %{{x:.1f}} phút<br>%{{y}}<extra></extra>"),
            )
        )

    prim_sum = summary["primary"]
    if prim_sum["first_detection_t"] is not None and prim_sum["first_detection_pair"] in PAIR_STATION_LOOKUP:
        det_x = float(prim_sum["first_detection_t"]) / 60.0
        det_up = PAIR_STATION_LOOKUP[prim_sum["first_detection_pair"]][0]
        fig.add_annotation(
            x=det_x,
            y=STATION_DISPLAY_LABELS[det_up],
            text=f"{model_label}: MTTD={prim_sum['mttd_s']:.0f}s",
            showarrow=True,
            arrowhead=2,
            ax=30,
            ay=34,
            bgcolor="rgba(15, 23, 42, 0.88)" if theme == "dark" else "rgba(255, 255, 255, 0.92)",
            bordercolor=primary_marker_color,
            font={"size": 11, "color": primary_marker_color},
        )

    # Optional comparison model alarm markers
    if compare_pred is not None and not compare_pred.empty:
        comp_alarms = compare_pred[
            (compare_pred["pred_incident"] == 1)
            & (compare_pred["pair_id"].astype(str).isin(PAIR_STATION_LOOKUP))
        ]
        comp_name = compare_label or "Mô hình đối chứng"
        if not comp_alarms.empty:
            comp_x = comp_alarms["timestamp"].astype(float) / 60.0
            comp_y = [
                STATION_DISPLAY_LABELS[PAIR_STATION_LOOKUP[p][0]] for p in comp_alarms["pair_id"].astype(str)
            ]
            fig.add_trace(
                go.Scatter(
                    x=comp_x,
                    y=comp_y,
                    mode="markers",
                    name=f"Cảnh báo {comp_name}",
                    marker={
                        "symbol": "triangle-up",
                        "size": 9,
                        "color": compare_marker_color,
                        "line": {"width": 1, "color": "#FFFFFF"},
                    },
                    hovertemplate=(f"{comp_name}<br>t = %{{x:.1f}} phút<br>%{{y}}<extra></extra>"),
                )
            )

    # Synchronized replay cursor
    if current_ts is not None:
        fig.add_vline(
            x=float(current_ts) / 60.0,
            line_width=2.2,
            line_dash="dot",
            line_color=cursor_color,
            annotation_text=f"t = {int(current_ts)}s",
            annotation_position="top right",
            annotation_font_color=cursor_color,
        )

    fig.update_layout(
        title=f"Bản đồ Không–Thời gian (Space-Time Diagram) — {metric_title}",
        xaxis={"title": "Thời gian mô phỏng (phút)"},
        yaxis={"title": "Vị trí trạm cảm biến dọc tuyến 5 km"},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.28,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 120, "r": 36, "t": 58, "b": 126},
        height=520,
    )
    return apply_figure_theme(fig, theme=theme)


def build_roc_figure(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    *,
    operating_point: dict[str, Any] | None = None,
    theme: str = "dark",
) -> go.Figure:
    """Create multi-model Plotly ROC curve figure with optional What-If operating point."""
    colors = get_model_colors(theme)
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
                line={"color": colors.get(model_name, "#38BDF8"), "width": 2.6},
                hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>" + label + "</extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Ngẫu nhiên (AUC = 0.50)",
            line={"color": "#64748B" if theme == "light" else "#475569", "width": 1.5, "dash": "dash"},
        )
    )

    if operating_point is not None:
        op_label = str(operating_point.get("label", "Điểm What-If"))
        fig.add_trace(
            go.Scatter(
                x=[float(operating_point["fpr"])],
                y=[float(operating_point["tpr"])],
                mode="markers",
                name=f"What-If: {op_label}",
                marker={
                    "symbol": "star",
                    "size": 16,
                    "color": "#FACC15",
                    "line": {"width": 1.5, "color": "#0F172A"},
                },
                hovertemplate=(f"<b>{op_label}</b><br>FPR: %{{x:.4f}}<br>TPR: %{{y:.4f}}<extra></extra>"),
            )
        )

    fig.update_layout(
        title="Đường cong ROC — So sánh 5 mô hình AID (California vs ML)",
        xaxis={"title": "False Positive Rate (FPR)", "range": [0, 1]},
        yaxis={"title": "True Positive Rate (TPR)", "range": [0, 1.04]},
        legend={"yanchor": "bottom", "y": 0.04, "xanchor": "right", "x": 0.98},
        margin={"l": 50, "r": 30, "t": 54, "b": 46},
        height=430,
    )
    return apply_figure_theme(fig, theme=theme)


def build_pr_figure(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    *,
    operating_point: dict[str, Any] | None = None,
    theme: str = "dark",
) -> go.Figure:
    """Create multi-model Precision-Recall curve figure with prevalence baseline."""
    colors = get_model_colors(theme)
    fig = go.Figure()
    prevalence: float | None = None

    for model_name in MODEL_ORDER:
        if model_name not in predictions:
            continue
        try:
            recall, precision, ap_val, prev = compute_pr_data(gt_df, predictions[model_name])
        except ValueError:
            continue
        prevalence = prev
        label = f"{MODEL_LABELS.get(model_name, model_name)} (AP = {ap_val:.4f})"
        fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=label,
                line={"color": colors.get(model_name, "#38BDF8"), "width": 2.6},
                hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra>" + label + "</extra>",
            )
        )

    if prevalence is not None:
        fig.add_trace(
            go.Scatter(
                x=[0.0, 1.0],
                y=[prevalence, prevalence],
                mode="lines",
                name=f"Cơ sở ngẫu nhiên ({prevalence * 100:.1f}%)",
                line={"color": "#64748B" if theme == "light" else "#475569", "width": 1.5, "dash": "dash"},
            )
        )

    if operating_point is not None:
        op_label = str(operating_point.get("label", "Điểm What-If"))
        fig.add_trace(
            go.Scatter(
                x=[float(operating_point["recall"])],
                y=[float(operating_point["precision"])],
                mode="markers",
                name=f"What-If: {op_label}",
                marker={
                    "symbol": "star",
                    "size": 16,
                    "color": "#FACC15",
                    "line": {"width": 1.5, "color": "#0F172A"},
                },
                hovertemplate=(
                    f"<b>{op_label}</b><br>Recall: %{{x:.4f}}<br>Precision: %{{y:.4f}}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Đường cong Precision–Recall (PR-AUC) — Dữ liệu mất cân bằng",
        xaxis={"title": "Recall (Độ bao phủ sự cố)", "range": [0, 1.02]},
        yaxis={"title": "Precision (Độ chính xác báo động)", "range": [0, 1.04]},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 55, "r": 25, "t": 54, "b": 100},
        height=440,
    )
    return apply_figure_theme(fig, theme=theme)


def build_mttd_distribution_figure(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    *,
    group_by: str = "incident_type",
    theme: str = "dark",
) -> go.Figure:
    """Create boxplot of per-incident detection delays (MTTD_s) by model and incident type."""
    colors = get_model_colors(theme)
    frames: list[pd.DataFrame] = []
    for model_name in MODEL_ORDER:
        if model_name not in predictions:
            continue
        delay_df = compute_incident_detection_delays(gt_df, predictions[model_name])
        if not delay_df.empty:
            frames.append(delay_df)

    fig = go.Figure()
    if frames:
        all_delays = pd.concat(frames, ignore_index=True)
        detected_only = all_delays[all_delays["detected"] & all_delays["mttd_s"].notna()].copy()
        type_label_map = {
            "breakdown_1lane": "Xe hỏng (1 làn)",
            "accident_2lanes": "Tai nạn (2 làn)",
            "vn_standard": "VN chuẩn",
            "vn_bad": "VN ý thức kém",
        }
        for model_name in MODEL_ORDER:
            if model_name not in predictions:
                continue
            m_df = detected_only[detected_only["model_name"] == model_name]
            if m_df.empty:
                continue
            if group_by in {"incident_type", "scenario_group"}:
                x_vals = m_df[group_by].astype(str).map(lambda k: type_label_map.get(k, k))
            else:
                x_vals = ["Toàn bộ sự cố"] * len(m_df)
            fig.add_trace(
                go.Box(
                    x=x_vals,
                    y=m_df["mttd_s"].to_numpy(dtype=float),
                    name=MODEL_LABELS.get(model_name, model_name),
                    marker_color=colors.get(model_name, "#38BDF8"),
                    boxpoints="all",
                    jitter=0.25,
                    pointpos=0,
                    hovertemplate=(
                        f"{MODEL_LABELS.get(model_name, model_name)}<br>"
                        "Nhóm: %{x}<br>MTTD: %{y:.0f}s<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title="Phân bố thời gian phát hiện sự cố (MTTD) theo mô hình",
        xaxis={"title": "Phân nhóm kịch bản" if group_by == "scenario_group" else "Loại sự cố"},
        yaxis={"title": "Độ trễ phát hiện MTTD (giây)", "rangemode": "tozero"},
        boxmode="group",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 55, "r": 25, "t": 54, "b": 100},
        height=440,
    )
    return apply_figure_theme(fig, theme=theme)


def build_feature_importance_figure(
    fi_df: pd.DataFrame,
    *,
    model_label: str,
    theme: str = "dark",
) -> go.Figure:
    """Create horizontal bar chart of ML feature importance highlighting VN shoulder feature."""
    ordered = fi_df.sort_values("importance_pct", ascending=True).reset_index(drop=True)
    vn_color = "#D97706" if theme == "light" else "#F59E0B"
    std_color = "#0284C7" if theme == "light" else "#38BDF8"
    bar_colors = [vn_color if bool(v) else std_color for v in ordered["is_vn_specific"].tolist()]
    x_vals = ordered["importance_pct"].to_numpy(dtype=float)
    total_pos = float(ordered["importance_mean"].clip(lower=0.0).sum())
    if total_pos > 1e-12:
        raw_err = (ordered["importance_std"].to_numpy(dtype=float) / total_pos) * 100.0
        # Cap error bar display length so outlier permutation variance never distorts axis scale
        err_pct = np.clip(raw_err, 0.0, 25.0)
        has_err = bool(np.any(err_pct > 0.05))
    else:
        err_pct = None
        has_err = False

    err_arr = err_pct if (has_err and err_pct is not None) else np.zeros_like(x_vals)
    max_x = float(np.max(x_vals)) if len(x_vals) > 0 else 10.0
    max_reach = float(np.max(x_vals + err_arr)) if len(x_vals) > 0 else 10.0
    is_vn_flags = ordered["is_vn_specific"].astype(bool).tolist()

    # Keep the VN-specific bar text blank since the callout badge prints its exact percentage.
    bar_texts = ["" if is_vn else f"{v:.1f}%" for v, is_vn in zip(x_vals.tolist(), is_vn_flags, strict=True)]
    inside_cutoff = max(5.0, 0.32 * max_x)
    bar_text_positions = [
        "inside" if (not is_vn and v >= inside_cutoff) else "outside"
        for v, is_vn in zip(x_vals.tolist(), is_vn_flags, strict=True)
    ]

    is_rf = "rf" in ordered["model_type"].astype(str).unique().tolist()
    method_tag = "Gini MDI ± SE" if is_rf else "Permutation AP"
    err_color = "rgba(51,65,85,0.55)" if theme == "light" else "rgba(148,163,184,0.65)"

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=ordered["label_vi"].astype(str).tolist(),
            orientation="h",
            marker_color=bar_colors,
            error_x=(
                {
                    "type": "data",
                    "array": err_pct,
                    "visible": True,
                    "thickness": 1.2,
                    "color": err_color,
                }
                if has_err and err_pct is not None
                else None
            ),
            text=bar_texts,
            textposition=bar_text_positions,
            insidetextanchor="start",
            insidetextfont={"color": "#FFFFFF", "size": 11},
            outsidetextfont={"color": "#1E293B" if theme == "light" else "#E2E8F0", "size": 11},
            cliponaxis=False,
            hovertemplate=("<b>%{y}</b><br>Tỷ trọng: %{x:.2f}%<extra></extra>"),
        )
    )

    vn_rows = ordered[ordered["is_vn_specific"]]
    if not vn_rows.empty:
        vr_pos = int(vn_rows.index[0])
        vr = vn_rows.iloc[0]
        vx = float(vr["importance_pct"])
        v_err = float(err_arr[vr_pos]) if vr_pos < len(err_arr) else 0.0
        fig.add_annotation(
            x=vx + v_err,
            y=str(vr["label_vi"]),
            text=f"★ Đặc trưng VN (Hạng #{int(vr['rank'])} • {vx:.1f}%)",
            showarrow=True,
            arrowhead=2,
            ax=42,
            ay=0,
            xanchor="left",
            standoff=4,
            font={"color": "#92400E" if theme == "light" else "#FCD34D", "size": 11},
            bgcolor="#FEF3C7" if theme == "light" else "rgba(245,158,11,0.18)",
            bordercolor=vn_color,
        )

    fig.update_layout(
        title=f"XAI — Độ quan trọng đặc trưng ({model_label}, {method_tag})",
        xaxis={"title": "Tỷ trọng đóng góp (%)", "range": [0, max(20.0, max_reach * 1.48)]},
        yaxis={"title": "", "automargin": True},
        margin={"l": 20, "r": 48, "t": 56, "b": 48},
        height=510,
    )
    return apply_figure_theme(fig, theme=theme)


def build_vsl_safety_smoothness_figure(
    vsl_df: pd.DataFrame,
    *,
    theme: str = "dark",
    panel: str = "all",
) -> go.Figure:
    """Create VSL smoothness chart: combined 2-panel ('all') or single ('dispersion'/'gradient')."""
    if panel not in {"all", "dispersion", "gradient"}:
        raise ValueError(f"Unsupported panel={panel!r}; expected 'all', 'dispersion', or 'gradient'")

    station_idx_map = {sid: idx for idx, sid in enumerate(STATION_IDS)}
    no_color = "#DC2626" if theme == "light" else "#F87171"
    vsl_color = "#059669" if theme == "light" else "#10B981"
    limit_color = "#991B1B" if theme == "light" else "#EF4444"

    def _add_dispersion_traces(target_fig: go.Figure, *, use_subplots: bool) -> None:
        for enabled, label, color, dash in (
            (0, "Không VSL (No-VSL)", no_color, "dash"),
            (1, "Có VSL (Harmonized)", vsl_color, "solid"),
        ):
            sub = vsl_df[vsl_df["vsl_enabled"] == enabled]
            if sub.empty:
                continue
            std_series = (
                sub.groupby(["scenario_id", "timestamp"], sort=True)["mean_speed_kmh"]
                .std(ddof=0)
                .dropna()
                .groupby(level="timestamp")
                .mean()
                .reset_index()
            )
            trace = go.Scatter(
                x=std_series["timestamp"].to_numpy(dtype=float) / 60.0,
                y=std_series["mean_speed_kmh"].to_numpy(dtype=float),
                mode="lines",
                name=label,
                line={"color": color, "width": 2.6, "dash": dash},
                legendgroup=label,
            )
            if use_subplots:
                target_fig.add_trace(trace, row=1, col=1)
            else:
                target_fig.add_trace(trace)

    def _add_gradient_traces(target_fig: go.Figure, *, use_subplots: bool) -> None:
        for enabled, label, color in (
            (0, "Không VSL (No-VSL)", no_color),
            (1, "Có VSL (Harmonized)", vsl_color),
        ):
            sub = vsl_df[vsl_df["vsl_enabled"] == enabled].copy()
            if sub.empty:
                continue
            sub["_sidx"] = sub["station_id"].astype(str).map(station_idx_map)
            pair_diffs: dict[str, list[float]] = {pid: [] for pid in PAIR_IDS}
            for _key, grp in sub.sort_values(["scenario_id", "timestamp", "_sidx"]).groupby(
                ["scenario_id", "timestamp"], sort=False
            ):
                by_s = dict(
                    zip(
                        grp["station_id"].astype(str),
                        grp["mean_speed_kmh"].to_numpy(dtype=float),
                        strict=True,
                    )
                )
                for pair_id, up_s, down_s in STATION_PAIRS:
                    if up_s in by_s and down_s in by_s:
                        pair_diffs[pair_id].append(abs(by_s[up_s] - by_s[down_s]))
            y_vals = [
                float(sum(pair_diffs[pid]) / len(pair_diffs[pid])) if pair_diffs[pid] else 0.0
                for pid in PAIR_IDS
            ]
            trace = go.Bar(
                x=list(PAIR_IDS),
                y=y_vals,
                name=label,
                marker_color=color,
                opacity=0.86,
                legendgroup=label,
                showlegend=not use_subplots,
            )
            if use_subplots:
                target_fig.add_trace(trace, row=1, col=2)
            else:
                target_fig.add_trace(trace)

        hline_kwargs: dict[str, Any] = {
            "y": 20.0,
            "line_dash": "dot",
            "line_color": limit_color,
            "annotation_text": "Ngưỡng an toàn 20 km/h",
            "annotation_font_color": limit_color,
        }
        if use_subplots:
            target_fig.add_hline(row=1, col=2, **hline_kwargs)
        else:
            target_fig.add_hline(**hline_kwargs)

    if panel == "dispersion":
        fig = go.Figure()
        _add_dispersion_traces(fig, use_subplots=False)
        fig.update_layout(
            title={"text": "Độ phân tán tốc độ toàn tuyến σ_v(t)", "y": 0.96, "x": 0.0, "xanchor": "left"},
            xaxis={"title": "Thời gian mô phỏng (phút)", "automargin": True},
            yaxis={"title": "σ_v (km/h)", "rangemode": "tozero", "automargin": True},
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0.0,
            },
            margin={"l": 44, "r": 16, "t": 80, "b": 58},
            height=390,
        )
        return apply_figure_theme(fig, theme=theme)

    if panel == "gradient":
        fig = go.Figure()
        _add_gradient_traces(fig, use_subplots=False)
        fig.update_layout(
            title={
                "text": "Chênh lệch tốc độ giữa 2 trạm kề |Δv| (km/h)",
                "y": 0.96,
                "x": 0.0,
                "xanchor": "left",
            },
            xaxis={"title": "Cặp trạm liên tiếp", "tickangle": -35, "automargin": True},
            yaxis={"title": "Trung bình |Δv| (km/h)", "rangemode": "tozero", "automargin": True},
            barmode="group",
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0.0,
            },
            margin={"l": 44, "r": 16, "t": 80, "b": 68},
            height=390,
        )
        return apply_figure_theme(fig, theme=theme)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Độ phân tán tốc độ toàn tuyến σ_v(t)",
            "Chênh lệch tốc độ giữa 2 trạm kề |Δv| (km/h)",
        ),
        horizontal_spacing=0.10,
    )
    _add_dispersion_traces(fig, use_subplots=True)
    _add_gradient_traces(fig, use_subplots=True)

    fig.update_xaxes(title_text="Thời gian mô phỏng (phút)", row=1, col=1)
    fig.update_yaxes(title_text="σ_v (km/h)", rangemode="tozero", row=1, col=1)
    fig.update_xaxes(title_text="Cặp trạm liên tiếp", row=1, col=2)
    fig.update_yaxes(title_text="Trung bình |Δv| (km/h)", rangemode="tozero", row=1, col=2)
    fig.update_layout(
        title="Phân tích độ mượt dòng xe & kiểm soát sốc tốc độ VSL",
        barmode="group",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.20,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 55, "r": 25, "t": 72, "b": 88},
        height=430,
    )
    return apply_figure_theme(fig, theme=theme)


def build_parallel_model_timeline_figure(
    scn_gt: pd.DataFrame,
    pred_a: pd.DataFrame,
    pred_b: pd.DataFrame,
    *,
    label_a: str,
    label_b: str,
    current_ts: int | None = None,
    theme: str = "dark",
) -> go.Figure:
    """Create synchronized dual-model score & alarm comparison timeline."""
    tl_df = build_parallel_model_comparison_timeline(scn_gt, pred_a, pred_b, label_a=label_a, label_b=label_b)
    color_a = "#059669" if theme == "light" else "#10B981"
    color_b = "#7C3AED" if theme == "light" else "#A78BFA"
    cursor_color = "#0F172A" if theme == "light" else "#F8FAFC"

    fig = go.Figure()
    t_min = tl_df["timestamp"].to_numpy(dtype=float) / 60.0

    # Shaded GT incident windows
    inc_rows = scn_gt[scn_gt["is_incident"] == 1]
    if not inc_rows.empty:
        s_t = float(inc_rows["incident_start_t"].min()) / 60.0
        e_t = float(inc_rows["incident_end_t"].max()) / 60.0
        fig.add_vrect(
            x0=s_t,
            x1=e_t,
            fillcolor="rgba(239,68,68,0.14)",
            line_width=0,
            annotation_text="Sự cố GT",
            annotation_position="top left",
            annotation_font_color="#991B1B" if theme == "light" else "#FCA5A5",
        )

    fig.add_trace(
        go.Scatter(
            x=t_min,
            y=tl_df["score_a_max"].to_numpy(dtype=float),
            mode="lines",
            name=f"{label_a} (Max score)",
            line={"color": color_a, "width": 2.6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_min,
            y=tl_df["score_b_max"].to_numpy(dtype=float),
            mode="lines",
            name=f"{label_b} (Max score)",
            line={"color": color_b, "width": 2.6, "dash": "dot"},
        )
    )

    alarm_a = tl_df[tl_df["alarms_a_count"] > 0]
    if not alarm_a.empty:
        fig.add_trace(
            go.Scatter(
                x=alarm_a["timestamp"].to_numpy(dtype=float) / 60.0,
                y=alarm_a["score_a_max"].to_numpy(dtype=float),
                mode="markers",
                name=f"Alarm {label_a}",
                marker={"symbol": "circle", "size": 8, "color": color_a},
            )
        )
    alarm_b = tl_df[tl_df["alarms_b_count"] > 0]
    if not alarm_b.empty:
        fig.add_trace(
            go.Scatter(
                x=alarm_b["timestamp"].to_numpy(dtype=float) / 60.0,
                y=alarm_b["score_b_max"].to_numpy(dtype=float),
                mode="markers",
                name=f"Alarm {label_b}",
                marker={"symbol": "diamond", "size": 8, "color": color_b},
            )
        )

    if current_ts is not None:
        fig.add_vline(
            x=float(current_ts) / 60.0,
            line_width=2.0,
            line_dash="dot",
            line_color=cursor_color,
        )

    fig.update_layout(
        title=f"So sánh song song điểm số & cảnh báo: {label_a} vs {label_b}",
        xaxis={"title": "Thời gian mô phỏng (phút)"},
        yaxis={"title": "Điểm cảnh báo cao nhất (Max Score)", "range": [0, 1.06]},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 55, "r": 25, "t": 52, "b": 92},
        height=370,
    )
    return apply_figure_theme(fig, theme=theme)


def build_confusion_matrix_figure(
    cm: dict[str, int],
    model_label: str,
    *,
    theme: str = "dark",
) -> go.Figure:
    """Create a 2x2 Confusion Matrix heatmap for interval-pair predictions."""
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

    if theme == "light":
        colorscale = [[0.0, "#F8FAFC"], [0.5, "#93C5FD"], [1.0, "#1D4ED8"]]
        text_color = "#0F172A"
        max_val = max(max(row) for row in z_vals) if z_vals else 1
        fig = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=x_labels,
                y=y_labels,
                colorscale=colorscale,
                showscale=False,
                hovertemplate="%{y}<br>%{x}<br>Số chu kỳ: %{z:,}<extra></extra>",
            )
        )
        for r_idx in range(2):
            for c_idx in range(2):
                cell_val = z_vals[r_idx][c_idx]
                cell_color = "#FFFFFF" if max_val > 0 and cell_val >= 0.6 * max_val else text_color
                fig.add_annotation(
                    x=x_labels[c_idx],
                    y=y_labels[r_idx],
                    text=text_labels[r_idx][c_idx],
                    showarrow=False,
                    font={"size": 15, "color": cell_color, "family": "JetBrains Mono, monospace"},
                )
    else:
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
        yaxis={"autorange": "reversed"},
        margin={"l": 16, "r": 16, "t": 68, "b": 40},
        height=430,
    )
    return apply_figure_theme(fig, theme=theme)


def build_segmented_bar_figure(
    seg_df: pd.DataFrame,
    dimension: str,
    metric_col: str,
    metric_label: str,
    *,
    theme: str = "dark",
) -> go.Figure:
    """Create grouped bar chart comparing models across segments in one dimension."""
    colors = get_model_colors(theme)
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
                marker_color=colors.get(model_name, "#38BDF8"),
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
        xaxis={"title": "Phân nhóm kịch bản"},
        yaxis={"title": metric_label},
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
    return apply_figure_theme(fig, theme=theme)


def build_vsl_delay_figure(
    vsl_df: pd.DataFrame,
    *,
    theme: str = "dark",
) -> go.Figure:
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
            line={"color": "#DC2626" if theme == "light" else "#EF4444", "width": 2.8, "dash": "dot"},
            hovertemplate="t = %{x:.1f} phút<br>Độ trễ: %{y:.2f} xe·giờ<extra>Không VSL</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=with_vsl["timestamp"] / 60.0,
            y=with_vsl["total_delay_veh_hr"],
            mode="lines",
            name="Có VSL (Điều tiết tự động 100→80→60)",
            line={"color": "#059669" if theme == "light" else "#10B981", "width": 3.0},
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.14)",
            hovertemplate="t = %{x:.1f} phút<br>Độ trễ: %{y:.2f} xe·giờ<extra>Có VSL</extra>",
        )
    )

    fig.update_layout(
        title={
            "text": "Độ trễ tích lũy toàn tuyến: Không VSL vs Có VSL",
            "y": 0.96,
            "x": 0.0,
            "xanchor": "left",
        },
        xaxis={"title": "Thời gian mô phỏng (phút)"},
        yaxis={"title": "Tổng độ trễ tích lũy (xe·giờ)"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        margin={"l": 52, "r": 30, "t": 88, "b": 46},
        height=430,
    )
    return apply_figure_theme(fig, theme=theme)


def build_vsl_station_impact_figure(
    vsl_df: pd.DataFrame,
    *,
    theme: str = "dark",
    panel: str = "all",
) -> go.Figure:
    """Plot per-station (S00..S10) max queue & hard braking: 'all', 'queue', or 'braking'."""
    if panel not in {"all", "queue", "braking"}:
        raise ValueError(f"Unsupported panel={panel!r}; expected 'all', 'queue', or 'braking'")

    grouped = (
        vsl_df.groupby(["vsl_enabled", "station_id"], sort=True)
        .agg({"queue_length_m": "max", "hard_braking_count": "sum"})
        .reset_index()
    )

    palette = (
        (0, "Không VSL (Baseline)", "#DC2626" if theme == "light" else "#EF4444"),
        (1, "Có VSL (100→80→60)", "#059669" if theme == "light" else "#10B981"),
    )

    if panel in {"queue", "braking"}:
        is_queue = panel == "queue"
        col_name = "queue_length_m" if is_queue else "hard_braking_count"
        fig = go.Figure()
        for vsl_flag, label, color in palette:
            sub = (
                grouped[grouped["vsl_enabled"] == vsl_flag]
                .set_index("station_id")
                .reindex(STATION_IDS)
                .fillna(0.0)
                .reset_index()
            )
            hover_fmt = (
                "Trạm %{x}<br>Hàng chờ max: %{y:.1f} m<extra>" + label + "</extra>"
                if is_queue
                else "Trạm %{x}<br>Phanh gấp: %{y:,} lượt<extra>" + label + "</extra>"
            )
            fig.add_trace(
                go.Bar(
                    x=sub["station_id"],
                    y=sub[col_name],
                    name=label,
                    marker_color=color,
                    opacity=0.88,
                    hovertemplate=hover_fmt,
                )
            )
        fig.update_layout(
            title={
                "text": (
                    "Chiều dài hàng chờ tối đa theo trạm (m)"
                    if is_queue
                    else "Tổng số lượt phanh gấp theo trạm (lượt)"
                ),
                "y": 0.96,
                "x": 0.0,
                "xanchor": "left",
            },
            xaxis={"title": "Trạm cảm biến", "tickangle": -35, "automargin": True},
            yaxis={
                "title": "Hàng chờ max (m)" if is_queue else "Số lượt phanh gấp",
                "rangemode": "tozero",
                "automargin": True,
            },
            barmode="group",
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0.0,
            },
            margin={"l": 44, "r": 16, "t": 80, "b": 68},
            height=390,
        )
        return apply_figure_theme(fig, theme=theme)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Chiều dài hàng chờ tối đa theo trạm (m)",
            "Tổng số lượt phanh gấp theo trạm (lượt)",
        ),
    )

    for vsl_flag, label, color in palette:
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
    fig.update_xaxes(title_text="Trạm cảm biến", row=1, col=1)
    fig.update_xaxes(title_text="Trạm cảm biến", row=1, col=2)
    fig.update_yaxes(title_text="Hàng chờ (m)", row=1, col=1)
    fig.update_yaxes(title_text="Số lượt phanh gấp", row=1, col=2)
    return apply_figure_theme(fig, theme=theme)


def build_sim_to_real_timeline_figure(
    video_sensor_df: pd.DataFrame,
    pred_cal8: pd.DataFrame,
    pred_mlp: pd.DataFrame,
    *,
    theme: str = "dark",
) -> go.Figure:
    """Build 2-panel Sim-to-Real telemetry chart: Virtual Loop Occ% & Cal#8 vs MLP scores."""
    colors = get_model_colors(theme)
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
            line={"color": "#EA580C" if theme == "light" else "#F97316", "width": 2.6},
            marker={"size": 7},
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
            line={"color": "#0284C7" if theme == "light" else "#38BDF8", "width": 2.4, "dash": "dot"},
            marker={"size": 6},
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
            line={"color": colors["cal_8"], "width": 2.8},
            marker={"size": 8},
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
            line={"color": colors["mlp"], "width": 2.8},
            marker={"size": 8, "symbol": "diamond"},
        ),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=0.5,
        line_dash="dash",
        line_color="#DC2626" if theme == "light" else "#EF4444",
        annotation_text="Ngưỡng cảnh báo (0.50)",
        annotation_font_color="#991B1B" if theme == "light" else "#FCA5A5",
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Occupancy (%)", range=[0, 108], row=1, col=1)
    fig.update_yaxes(title_text="Incident Score", range=[0, 1.08], row=2, col=1)
    fig.update_xaxes(title_text="Thời gian video (giây)", row=2, col=1)
    fig.update_layout(
        height=560,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.24,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 55, "r": 25, "t": 48, "b": 120},
    )
    return apply_figure_theme(fig, theme=theme)
