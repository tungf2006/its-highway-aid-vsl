"""Sim-to-Real CCTV virtual loop timeline chart builder (TV 5)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.tv5_eval_dashboard.theme import apply_figure_theme, get_model_colors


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
