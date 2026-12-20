"""VSL delay, station impact, and safety smoothness Plotly chart builders (TV 5)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.common.config import PAIR_IDS, STATION_IDS, STATION_PAIRS
from src.tv5_eval_dashboard.theme import apply_figure_theme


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
                "yanchor": "top",
                "y": -0.34,
                "xanchor": "center",
                "x": 0.5,
            },
            margin={"l": 44, "r": 16, "t": 54, "b": 118},
            height=420,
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
                "yanchor": "top",
                "y": -0.42,
                "xanchor": "center",
                "x": 0.5,
            },
            margin={"l": 44, "r": 16, "t": 54, "b": 132},
            height=430,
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
