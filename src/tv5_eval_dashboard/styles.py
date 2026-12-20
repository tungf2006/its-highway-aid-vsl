"""Theme constants, CSS stylesheets, and Plotly styling helpers for TMC Dashboard (TV 5)."""

from __future__ import annotations

import plotly.graph_objects as go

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

PRINT_MODEL_COLORS: dict[str, str] = {
    "cal_orig": "#475569",
    "cal_7": "#D97706",
    "cal_8": "#059669",
    "rf": "#0284C7",
    "mlp": "#7C3AED",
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
    padding: 12px 14px;
    box-shadow: 0 4px 14px rgba(2, 6, 23, 0.45);
}

div[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: clamp(1.15rem, 1.45vw, 1.55rem);
    font-weight: 700;
    color: #F8FAFC;
}

div[data-testid="stMetricValue"] > div {
    overflow: visible;
    text-overflow: clip;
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

.replay-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 12px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 600;
    border: 1px solid #334155;
    background-color: #111C33;
    color: #E2E8F0;
}

.replay-status-playing {
    border-color: #10B981;
    background-color: rgba(16, 185, 129, 0.14);
    color: #6EE7B7;
}

.replay-status-paused {
    border-color: #475569;
    background-color: rgba(71, 85, 105, 0.22);
    color: #CBD5E1;
}

.mttd-summary-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    background-color: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 10px 14px;
    margin: 6px 0 12px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #CBD5E1;
}

.mttd-chip {
    background-color: #111C33;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 4px 10px;
    color: #E2E8F0;
}

.tier2-card-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 10px;
    margin: 10px 0 16px 0;
}

.tier2-card {
    background: linear-gradient(180deg, #111C33 0%, #0F172A 100%);
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 12px 16px;
    box-shadow: 0 4px 14px rgba(2, 6, 23, 0.42);
}

.tier2-card-good {
    border-top: 3px solid #10B981;
}

.tier2-card-warn {
    border-top: 3px solid #F59E0B;
}

.tier2-card-bad {
    border-top: 3px solid #EF4444;
}

.tier2-card-neutral {
    border-top: 3px solid #38BDF8;
}

.tier2-card-label {
    color: #94A3B8;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    margin-bottom: 4px;
}

.tier2-card-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.35rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.2;
}

.tier2-card-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #CBD5E1;
    margin-top: 6px;
}

.stat-verdict-box {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 12px 16px;
    margin: 8px 0 12px 0;
}

.stat-badge {
    display: inline-block;
    border-radius: 999px;
    padding: 4px 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
}

.stat-badge-sig {
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid #10B981;
    color: #6EE7B7;
}

.stat-badge-ns {
    background: rgba(100, 116, 139, 0.22);
    border: 1px solid #64748B;
    color: #CBD5E1;
}

.alarm-console {
    background: #020617;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 10px 14px;
    max-height: 300px;
    overflow-y: auto;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    line-height: 1.5;
}

.health-card {
    background: linear-gradient(180deg, #111C33 0%, #0B1120 100%);
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 10px 12px;
    margin: 6px 0 10px 0;
}

.health-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 6px;
}

.health-pill {
    display: inline-flex;
    align-items: center;
    border-radius: 999px;
    padding: 3px 9px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    line-height: 1.2;
}

.health-pill-mock {
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid #F59E0B;
    color: #FCD34D;
}

.health-pill-real {
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid #10B981;
    color: #6EE7B7;
}

.health-pill-pass {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid #059669;
    color: #6EE7B7;
}

.health-pill-fail {
    background: rgba(239, 68, 68, 0.18);
    border: 1px solid #EF4444;
    color: #FCA5A5;
}

.health-pill-sync {
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid #0284C7;
    color: #7DD3FC;
}

.health-pill-stale {
    background: rgba(249, 115, 22, 0.16);
    border: 1px solid #EA580C;
    color: #FDBA74;
}

.health-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #94A3B8;
    line-height: 1.35;
}

.alarm-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: baseline;
    padding: 5px 0;
    border-bottom: 1px solid #0F172A;
    color: #E2E8F0;
}

.alarm-row:last-child {
    border-bottom: none;
}

.alarm-ts {
    color: #64748B;
    min-width: 96px;
}

.alarm-loc {
    color: #93C5FD;
    font-weight: 600;
    min-width: 68px;
}

.sev-badge {
    display: inline-block;
    border-radius: 6px;
    padding: 1px 7px;
    font-size: 0.68rem;
    font-weight: 700;
    min-width: 72px;
    text-align: center;
}

.sev-critical {
    background: rgba(239, 68, 68, 0.22);
    color: #FCA5A5;
    border: 1px solid #EF4444;
}

.sev-warning {
    background: rgba(245, 158, 11, 0.20);
    color: #FCD34D;
    border: 1px solid #F59E0B;
}

.sev-info {
    background: rgba(56, 189, 248, 0.18);
    color: #7DD3FC;
    border: 1px solid #38BDF8;
}

.sev-resolved {
    background: rgba(16, 185, 129, 0.18);
    color: #6EE7B7;
    border: 1px solid #10B981;
}

.stPlotlyChart, .js-plotly-plot {
    max-width: 100% !important;
}

div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] button {
    white-space: nowrap;
}

@media (max-width: 768px) {
    .tmc-header {
        padding: 14px 16px;
        border-radius: 12px;
        margin-bottom: 14px;
    }

    .tmc-title {
        font-size: 1.12rem;
        line-height: 1.3;
    }

    .tmc-subtitle {
        font-size: 0.7rem;
        line-height: 1.4;
        word-break: break-word;
    }

    .tier2-card-grid {
        grid-template-columns: 1fr;
        gap: 10px;
    }

    .stat-verdict-box {
        flex-direction: column;
        align-items: flex-start;
        gap: 8px;
        padding: 10px 12px;
    }

    .alarm-console {
        padding: 8px 10px;
        font-size: 0.72rem;
    }

    .alarm-row {
        gap: 6px;
        padding: 6px 0;
    }

    .alarm-ts,
    .alarm-loc {
        min-width: 0;
    }

    .sev-badge {
        min-width: 64px;
    }

    div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] button {
        padding-left: 0.45rem;
        padding-right: 0.45rem;
        font-size: 0.8rem;
        white-space: nowrap;
    }
}
</style>
"""

PRESENTATION_CSS = """
<style>
.block-container {
    max-width: 100% !important;
    padding-top: 4.5rem !important;
    padding-left: 1.8rem !important;
    padding-right: 1.8rem !important;
}

.tmc-header {
    padding: 22px 28px;
    border-width: 2px;
    border-color: #38BDF8;
}

.tmc-title {
    font-size: 1.9rem;
    letter-spacing: -0.015em;
}

.tmc-subtitle {
    font-size: 0.96rem;
    color: #BAE6FD;
}

div[data-testid="stMetric"] {
    padding: 18px 22px;
    border-color: #334155;
}

div[data-testid="stMetricValue"] {
    font-size: 2.1rem;
}

div[data-testid="stMetricLabel"] p {
    font-size: 1.02rem;
    color: #CBD5E1;
}

.tier2-card-label {
    font-size: 0.9rem;
    color: #CBD5E1;
}

.tier2-card-val {
    font-size: 1.65rem;
}

.tier2-card-sub {
    font-size: 0.84rem;
}

.vsl-sign {
    width: 64px;
    height: 64px;
    font-size: 1.22rem;
}

button[data-baseweb="tab"] p {
    font-size: 1.02rem;
    font-weight: 700;
}
</style>
"""


def get_model_colors(theme: str = "dark") -> dict[str, str]:
    """Return palette matched to dark dashboard or light publication exports."""
    if theme == "light":
        return PRINT_MODEL_COLORS
    return MODEL_COLORS


def apply_figure_theme(fig: go.Figure, *, theme: str = "dark") -> go.Figure:
    """Apply consistent dark (TMC screen) or light (300 DPI report) Plotly styling."""
    if theme not in {"dark", "light"}:
        raise ValueError(f"Unsupported figure theme: {theme!r}; expected 'dark' or 'light'")

    if theme == "light":
        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font={"family": "Inter, Arial, sans-serif", "color": "#0F172A", "size": 12},
            title_font={"color": "#0F172A", "size": 15},
            legend_font={"color": "#1E293B"},
        )
        fig.update_xaxes(
            gridcolor="#E2E8F0",
            linecolor="#94A3B8",
            zerolinecolor="#CBD5E1",
            tickfont={"color": "#1E293B"},
            title_font={"color": "#0F172A"},
        )
        fig.update_yaxes(
            gridcolor="#E2E8F0",
            linecolor="#94A3B8",
            zerolinecolor="#CBD5E1",
            tickfont={"color": "#1E293B"},
            title_font={"color": "#0F172A"},
        )
        if fig.layout.annotations:
            updated_annotations = []
            for ann in fig.layout.annotations:
                ann_dict = ann.to_plotly_json()
                font_cfg = dict(ann_dict.get("font") or {})
                cur_color = str(font_cfg.get("color", "")).upper()
                if cur_color in {"#FCA5A5", "#F8FAFC", "#E2E8F0", "#CBD5E1"}:
                    font_cfg["color"] = "#991B1B" if cur_color == "#FCA5A5" else "#0F172A"
                    ann_dict["font"] = font_cfg
                updated_annotations.append(ann_dict)
            fig.update_layout(annotations=updated_annotations)
        for trace in fig.data:
            if getattr(trace, "type", None) == "heatmap" and getattr(trace, "colorbar", None):
                trace.colorbar.tickfont = {"color": "#1E293B"}
                if trace.colorbar.title and trace.colorbar.title.font:
                    trace.colorbar.title.font.color = "#0F172A"
        return fig

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1120",
        font={"family": "Inter, sans-serif", "color": "#E2E8F0"},
        title_font={"color": "#F8FAFC"},
        legend_font={"color": "#E2E8F0"},
    )
    fig.update_xaxes(
        gridcolor="#1E293B",
        linecolor="#334155",
        tickfont={"color": "#CBD5E1"},
        title_font={"color": "#E2E8F0"},
    )
    fig.update_yaxes(
        gridcolor="#1E293B",
        linecolor="#334155",
        tickfont={"color": "#CBD5E1"},
        title_font={"color": "#E2E8F0"},
    )
    return fig
