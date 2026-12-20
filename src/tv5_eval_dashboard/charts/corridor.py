"""Corridor profile, Space-Time heatmap, parallel timeline, and Fundamental Diagram charts (TV 5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.common.config import STATION_IDS
from src.tv5_eval_dashboard.alarm_console import build_parallel_model_comparison_timeline
from src.tv5_eval_dashboard.charts.styles import PAIR_STATION_LOOKUP, STATION_DISPLAY_LABELS
from src.tv5_eval_dashboard.theme import apply_figure_theme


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


def build_fundamental_diagram_figure(
    sensor_df: pd.DataFrame,
    fd_stats: dict[str, Any],
    *,
    theme: str = "dark",
) -> go.Figure:
    """Create 2-panel highway Fundamental Diagram (q-o and v-q) colored by traffic regime."""
    occ = sensor_df["occupancy_pct"].to_numpy(dtype=float)
    flow = sensor_df["flow_vph"].to_numpy(dtype=float)
    speed = sensor_df["speed_kmh"].to_numpy(dtype=float)

    crit_occ = float(fd_stats.get("critical_occupancy_pct", 20.0))
    free_spd = float(fd_stats.get("free_flow_speed_kmh", 85.0))
    cap_flow = float(fd_stats.get("capacity_flow_vph", 0.0))
    cap_occ = float(fd_stats.get("critical_occupancy_at_capacity_pct", crit_occ))
    cap_spd = float(fd_stats.get("speed_at_capacity_kmh", free_spd))

    free_mask = (occ < crit_occ * 0.6) & (speed >= free_spd)
    cong_mask = occ >= crit_occ
    regimes = np.where(cong_mask, "congested", np.where(free_mask, "free_flow", "transition"))

    regime_specs = (
        ("free_flow", "Thông thoáng (Free-flow)", "#059669" if theme == "light" else "#10B981"),
        ("transition", "Chuyển tiếp (Transition)", "#D97706" if theme == "light" else "#F59E0B"),
        ("congested", "Ùn tắc (Congested)", "#DC2626" if theme == "light" else "#EF4444"),
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Quan hệ Lưu lượng – Chiếm dụng (q–o)",
            "Quan hệ Tốc độ – Lưu lượng (v–q)",
        ),
        horizontal_spacing=0.10,
    )

    for reg_key, reg_label, color in regime_specs:
        mask = regimes == reg_key
        if not np.any(mask):
            continue
        fig.add_trace(
            go.Scatter(
                x=occ[mask],
                y=flow[mask],
                mode="markers",
                name=reg_label,
                legendgroup=reg_key,
                marker={"size": 6, "color": color, "opacity": 0.72},
                hovertemplate="Occ: %{x:.1f}%<br>Flow: %{y:.0f} xe/h<extra>" + reg_label + "</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=flow[mask],
                y=speed[mask],
                mode="markers",
                name=reg_label,
                legendgroup=reg_key,
                showlegend=False,
                marker={"size": 6, "color": color, "opacity": 0.72},
                hovertemplate="Flow: %{x:.0f} xe/h<br>Speed: %{y:.1f} km/h<extra>" + reg_label + "</extra>",
            ),
            row=1,
            col=2,
        )

    if cap_flow > 0:
        marker_col = "#0F172A" if theme == "light" else "#F8FAFC"
        fig.add_trace(
            go.Scatter(
                x=[cap_occ],
                y=[cap_flow],
                mode="markers",
                name=f"Sức chứa q_max ≈ {cap_flow:,.0f} xe/h",
                marker={
                    "symbol": "star",
                    "size": 14,
                    "color": "#FACC15",
                    "line": {"color": marker_col, "width": 1.4},
                },
                hovertemplate=(
                    f"q_max: {cap_flow:,.0f} xe/h<br>Occ: {cap_occ:.1f}%<br>v: {cap_spd:.1f} km/h<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[cap_flow],
                y=[cap_spd],
                mode="markers",
                showlegend=False,
                marker={
                    "symbol": "star",
                    "size": 14,
                    "color": "#FACC15",
                    "line": {"color": marker_col, "width": 1.4},
                },
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Chiếm dụng Occupancy (%)", row=1, col=1)
    fig.update_yaxes(title_text="Lưu lượng (xe/giờ)", rangemode="tozero", row=1, col=1)
    fig.update_xaxes(title_text="Lưu lượng (xe/giờ)", rangemode="tozero", row=1, col=2)
    fig.update_yaxes(title_text="Tốc độ trung bình (km/h)", range=[0, 115], row=1, col=2)

    fig.update_layout(
        title="Biểu đồ cơ bản dòng xe (Fundamental Diagram) — Phân vùng chế độ giao thông",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 56, "r": 24, "t": 70, "b": 96},
        height=440,
    )
    return apply_figure_theme(fig, theme=theme)
