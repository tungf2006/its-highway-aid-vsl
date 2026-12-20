"""Theme constants, CSS, figure styling, and HTML renderers for TMC Dashboard (TV 5)."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go

from src.common.config import STATION_IDS, STATION_POSITIONS_M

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
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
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


def _esc(value: Any) -> str:
    """Escape dynamic text for safe HTML interpolation."""
    return html.escape(str(value), quote=True)


def format_reduction_delta(pct: float) -> str:
    """Format a VSL reduction percentage so reductions display as '-X.X%'."""
    if pct >= 0.0:
        return f"-{pct:.1f}%"
    return f"+{abs(pct):.1f}%"


def render_gantry_html(gantry_speeds: dict[str, float]) -> str:
    """Render 11 circular VSL gantry signs (100 green ring; 80/60 red ring)."""
    items: list[str] = []
    for sid in STATION_IDS:
        limit = int(round(gantry_speeds.get(sid, 100.0)))
        sign_cls = "vsl-sign-normal" if limit >= 100 else "vsl-sign-restricted"
        km_label = f"{STATION_POSITIONS_M[sid] / 1000.0:.1f} km"
        items.append(
            f'<div class="gantry-item">'
            f'<div class="vsl-sign {sign_cls}">{limit}</div>'
            f'<div class="gantry-station">{_esc(sid)}</div>'
            f'<div class="gantry-km">{_esc(km_label)}</div>'
            f"</div>"
        )
    return f'<div class="gantry-strip">{"".join(items)}</div>'


def render_advisory_vsl_cards_html(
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
        badge_txt = f"PHÁT HIỆN SỰ CỐ ({int(alarms)} chu kỳ)" if alarms > 0 else "KHÔNG PHÁT HIỆN SỰ CỐ"
        sign_border = "#EF4444" if vsl_spd <= 60 else ("#F59E0B" if vsl_spd <= 80 else "#22C55E")
        cards.append(
            f'<div style="flex:1;min-width:min(260px, 100%);background:#111827;border:1px solid #1E293B;'
            f"border-top:3px solid {_esc(color)};border-radius:10px;padding:14px 18px;"
            f'display:flex;align-items:center;justify-content:space-between;gap:14px;">'
            f"<div>"
            f'<div style="font-size:0.75rem;letter-spacing:0.06em;color:#94A3B8;font-weight:700;">{_esc(title)}</div>'
            f'<div style="margin-top:6px;display:inline-block;background:{badge_bg};color:#FFFFFF;'
            f'font-size:0.74rem;font-weight:700;padding:3px 9px;border-radius:999px;">{_esc(badge_txt)}</div>'
            f'<div style="margin-top:8px;font-size:0.8rem;color:#CBD5E1;">Khuyến nghị VSL thượng lưu (S00)</div>'
            f"</div>"
            f'<div style="width:66px;height:66px;border-radius:50%;border:5px solid {sign_border};'
            f"background:#0F172A;display:flex;flex-direction:column;align-items:center;justify-content:center;"
            f"font-family:'JetBrains Mono',monospace;\">"
            f'<span style="font-size:1.35rem;font-weight:800;color:#F8FAFC;line-height:1;">{int(round(vsl_spd))}</span>'
            f'<span style="font-size:0.58rem;color:#94A3B8;">km/h</span>'
            f"</div>"
            f"</div>"
        )
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:14px;margin:10px 0 18px 0;">' + "".join(cards) + "</div>"
    )


def render_mttd_summary_html(summary: dict[str, Any], primary_label: str, compare_label: str | None) -> str:
    """Render a compact HTML telemetry summary bar for Space-Time Heatmap MTTD & GT info."""
    chips: list[str] = []
    if summary.get("has_incident"):
        start_t = int(summary["incident_start_t"])
        end_t = int(summary["incident_end_t"])
        pairs_txt = _esc(", ".join(str(p) for p in summary.get("incident_pairs", [])))
        chips.append(f'<span class="mttd-chip">Sự cố GT ({pairs_txt}): <b>t = {start_t}s–{end_t}s</b></span>')
    else:
        chips.append('<span class="mttd-chip">Sự cố GT: <b>Không có</b></span>')

    wave_cnt = int(summary.get("compression_wave_points", 0))
    chips.append(f'<span class="mttd-chip">Sóng nén GT: <b>{wave_cnt}</b> điểm</span>')

    prim = summary["primary"]
    prim_mttd = _esc(f"{prim['mttd_s']:.0f}s" if prim["mttd_s"] is not None else "Bỏ sót")
    chips.append(
        f'<span class="mttd-chip">{_esc(primary_label)}: '
        f"MTTD <b>{prim_mttd}</b> &bull; FP <b>{int(prim['false_alarm_points'])}</b></span>"
    )

    comp = summary.get("compare")
    if comp is not None and compare_label:
        comp_mttd = _esc(f"{comp['mttd_s']:.0f}s" if comp["mttd_s"] is not None else "Bỏ sót")
        chips.append(
            f'<span class="mttd-chip">{_esc(compare_label)}: '
            f"MTTD <b>{comp_mttd}</b> &bull; FP <b>{int(comp['false_alarm_points'])}</b></span>"
        )

    return f'<div class="mttd-summary-bar">{"".join(chips)}</div>'


def _delta_pill(
    delta: float | None, *, lower_is_better: bool, unit: str = "", fmt: str = ".2f"
) -> tuple[str, str]:
    if delta is None:
        return "—", "tier2-card-neutral"
    if abs(delta) < 1e-6:
        return f"±0{unit} (bằng gốc)", "tier2-card-neutral"
    improved = (delta < 0) if lower_is_better else (delta > 0)
    sign = "+" if delta > 0 else ""
    cls = "tier2-card-good" if improved else "tier2-card-bad"
    tag = "tốt hơn" if improved else "kém hơn"
    return f"{sign}{delta:{fmt}}{unit} ({tag})", cls


def render_what_if_delta_cards_html(
    baseline_metrics: dict[str, Any],
    live_metrics: dict[str, Any],
) -> str:
    """Render 5 custom HTML delta cards comparing What-If thresholds against baseline."""
    cards_spec = [
        ("DR (%)", "DR_pct", "%", ".2f", False),
        ("FAR (%)", "FAR_pct", "%", ".2f", True),
        ("MTTD (s)", "MTTD_s", "s", ".1f", True),
        ("PI (↓ tốt)", "PI", "", ".4f", True),
        ("Báo giả sóng nén", "wave_false_alarms", "", "d", True),
    ]
    items: list[str] = []
    for label, key, unit, fmt, lower_better in cards_spec:
        b_val = baseline_metrics.get(key)
        l_val = live_metrics.get(key)
        if l_val is None:
            val_txt = "Bỏ sót"
            sub_txt = "Không có sự cố được phát hiện"
            cls = "tier2-card-bad"
        else:
            val_txt = f"{int(l_val):,}" if fmt == "d" else f"{float(l_val):{fmt}}{unit}"
            if b_val is None:
                sub_txt = "Gốc: Bỏ sót"
                cls = "tier2-card-good"
            else:
                diff = float(l_val) - float(b_val)
                delta_fmt = ".0f" if fmt == "d" else fmt
                sub_txt, cls = _delta_pill(diff, lower_is_better=lower_better, unit=unit, fmt=delta_fmt)
        items.append(
            f'<div class="tier2-card {cls}">'
            f'<div class="tier2-card-label">{_esc(label)}</div>'
            f'<div class="tier2-card-val">{_esc(val_txt)}</div>'
            f'<div class="tier2-card-sub">{_esc(sub_txt)}</div>'
            f"</div>"
        )
    return f'<div class="tier2-card-grid">{"".join(items)}</div>'


def render_stat_verdict_card_html(
    mcnemar_result: dict[str, Any],
    label_a: str,
    label_b: str,
) -> str:
    """Render McNemar paired significance verdict badge and discordant counts."""
    sig = bool(mcnemar_result["significant"])
    p_val = float(mcnemar_result["p_value"])
    alpha = float(mcnemar_result["alpha"])
    stat = float(mcnemar_result["statistic"])
    method = str(mcnemar_result["method"])
    n10 = int(mcnemar_result["n10_a_only_right"])
    n01 = int(mcnemar_result["n01_b_only_right"])
    disc = int(mcnemar_result["discordant"])
    better = str(mcnemar_result["better_model"])
    better_label = (
        label_a
        if better == mcnemar_result["model_a"]
        else (label_b if better == mcnemar_result["model_b"] else "Hòa")
    )

    p_txt = "< 0.0001" if p_val < 1e-4 else f"{p_val:.4f}"
    method_txt = "Exact Binomial" if method == "exact_binomial" else "χ² (Yates CC)"
    badge_cls = "stat-badge-sig" if sig else "stat-badge-ns"
    verdict_txt = (
        f"Có ý nghĩa thống kê (p {p_txt} < {alpha:.2f}) — Ưu thế: {better_label}"
        if sig
        else f"Chưa đủ ý nghĩa thống kê (p = {p_txt} ≥ {alpha:.2f})"
    )

    return (
        f'<div class="stat-verdict-box">'
        f"<div>"
        f'<div style="font-size:0.78rem;color:#94A3B8;font-weight:600;margin-bottom:4px;">'
        f"Kiểm định cặp McNemar: {_esc(label_a)} vs {_esc(label_b)} ({_esc(method_txt)})"
        f"</div>"
        f"<div style=\"font-family:'JetBrains Mono',monospace;font-size:0.8rem;color:#E2E8F0;\">"
        f"Statistic = <b>{stat:.3f}</b> &bull; "
        f"Chỉ A đúng (n₁₀): <b>{n10:,}</b> &bull; "
        f"Chỉ B đúng (n₀₁): <b>{n01:,}</b> &bull; "
        f"Tổng bất đồng: <b>{disc:,}</b>"
        f"</div>"
        f"</div>"
        f'<span class="stat-badge {badge_cls}">{_esc(verdict_txt)}</span>'
        f"</div>"
    )


def render_vsl_safety_cards_html(safety_metrics: dict[str, Any]) -> str:
    """Render 4 custom HTML cards summarizing VSL gantry step compliance and smoothness."""
    sp_comp = float(safety_metrics["spatial_compliance_pct"])
    sp_viol = int(safety_metrics["spatial_step_violations"])
    sp_max = float(safety_metrics["max_spatial_gantry_jump_kmh"])
    tp_comp = float(safety_metrics["temporal_compliance_pct"])
    tp_viol = int(safety_metrics["temporal_step_violations"])
    tp_max = float(safety_metrics["max_temporal_gantry_jump_kmh"])
    std_red = float(safety_metrics["speed_std_reduction_pct"])
    shock_red = float(safety_metrics["shock_rate_reduction_pct"])

    cards = [
        (
            "Tuân thủ không gian (≤ 20 km/h)",
            f"{sp_comp:.1f}%",
            f"Vi phạm: {sp_viol} | Max Δ = {sp_max:.0f} km/h",
            "tier2-card-good" if sp_viol == 0 else "tier2-card-warn",
        ),
        (
            "Tuân thủ thời gian (≤ 20 km/h)",
            f"{tp_comp:.1f}%",
            f"Vi phạm: {tp_viol} | Max Δ = {tp_max:.0f} km/h",
            "tier2-card-good" if tp_viol == 0 else "tier2-card-warn",
        ),
        (
            "Độ phân tán tốc độ σ_v",
            f"{safety_metrics['speed_std_vsl_kmh']:.2f} km/h",
            f"{format_reduction_delta(std_red)} so với No-VSL ({safety_metrics['speed_std_no_vsl_kmh']:.2f})",
            "tier2-card-good" if std_red >= 0 else "tier2-card-bad",
        ),
        (
            "Tỷ lệ sốc tốc độ (> 20 km/h)",
            f"{safety_metrics['shock_rate_vsl_pct']:.1f}%",
            f"{format_reduction_delta(shock_red)} so với No-VSL ({safety_metrics['shock_rate_no_vsl_pct']:.1f}%)",
            "tier2-card-good" if shock_red >= 0 else "tier2-card-bad",
        ),
    ]
    items = [
        f'<div class="tier2-card {cls}">'
        f'<div class="tier2-card-label">{_esc(label)}</div>'
        f'<div class="tier2-card-val">{_esc(val)}</div>'
        f'<div class="tier2-card-sub">{_esc(sub)}</div>'
        f"</div>"
        for label, val, sub, cls in cards
    ]
    return f'<div class="tier2-card-grid">{"".join(items)}</div>'


def render_alarm_console_html(
    events_df: Any,
    *,
    current_ts: int | None = None,
    max_rows: int = 30,
) -> str:
    """Render monospace TMC alarm console log viewer with color-coded severity badges."""
    if events_df is None or len(events_df) == 0:
        return (
            '<div class="alarm-console">'
            '<div class="alarm-row"><span style="color:#94A3B8;">'
            "Không có sự kiện cảnh báo phù hợp bộ lọc hiện tại."
            "</span></div></div>"
        )

    subset = events_df.tail(max_rows) if len(events_df) > max_rows else events_df
    # Show newest events first so live replay highlights latest state change at top
    subset = subset.iloc[::-1]

    sev_cls_map = {
        "CRITICAL": "sev-critical",
        "WARNING": "sev-warning",
        "INFO": "sev-info",
        "RESOLVED": "sev-resolved",
    }
    rows_html: list[str] = []
    for _, row in subset.iterrows():
        sev_raw = str(row["severity"])
        sev_cls = sev_cls_map.get(sev_raw, "sev-info")
        ts_val = int(row["timestamp"])
        is_now = current_ts is not None and ts_val == int(current_ts)
        row_style = "background:rgba(56,189,248,0.08);border-radius:6px;padding:5px 6px;" if is_now else ""
        rows_html.append(
            f'<div class="alarm-row" style="{row_style}">'
            f'<span class="alarm-ts">[t={ts_val}s {_esc(row["time_str"])}]</span>'
            f'<span class="sev-badge {sev_cls}">{_esc(sev_raw)}</span>'
            f'<span class="alarm-loc">{_esc(row["location"])}</span>'
            f'<span style="flex:1;color:#E2E8F0;">{_esc(row["message"])}</span>'
            f"</div>"
        )
    return f'<div class="alarm-console">{"".join(rows_html)}</div>'


def render_parallel_compare_cards_html(
    row_at_ts: dict[str, Any],
    label_a: str,
    label_b: str,
) -> str:
    """Render side-by-side status cards for Model A vs Model B at selected timestamp."""
    agreement = str(row_at_ts.get("agreement", "BOTH_CLEAR"))
    agree_map = {
        "BOTH_ALARM": ("Đồng thuận BÁO ĐỘNG", "tier2-card-bad"),
        "A_ONLY": (f"Chỉ {label_a} cảnh báo", "tier2-card-warn"),
        "B_ONLY": (f"Chỉ {label_b} cảnh báo", "tier2-card-warn"),
        "BOTH_CLEAR": ("Đồng thuận THÔNG THOÁNG", "tier2-card-good"),
    }
    agree_txt, agree_cls = agree_map.get(agreement, ("—", "tier2-card-neutral"))

    a_cnt = int(row_at_ts.get("alarms_a_count", 0))
    b_cnt = int(row_at_ts.get("alarms_b_count", 0))
    a_cls = "tier2-card-bad" if a_cnt > 0 else "tier2-card-good"
    b_cls = "tier2-card-bad" if b_cnt > 0 else "tier2-card-good"
    pairs_a = _esc(row_at_ts.get("pairs_a", "—"))
    pairs_b = _esc(row_at_ts.get("pairs_b", "—"))

    return (
        f'<div class="tier2-card-grid">'
        f'<div class="tier2-card {a_cls}">'
        f'<div class="tier2-card-label">Mô hình A — {_esc(label_a)}</div>'
        f'<div class="tier2-card-val">{"ALARM (" + str(a_cnt) + ")" if a_cnt > 0 else "CLEAR"}</div>'
        f'<div class="tier2-card-sub">Score max: {float(row_at_ts.get("score_a_max", 0.0)):.2f} &bull; Cặp: {pairs_a}</div>'
        f"</div>"
        f'<div class="tier2-card {b_cls}">'
        f'<div class="tier2-card-label">Mô hình B — {_esc(label_b)}</div>'
        f'<div class="tier2-card-val">{"ALARM (" + str(b_cnt) + ")" if b_cnt > 0 else "CLEAR"}</div>'
        f'<div class="tier2-card-sub">Score max: {float(row_at_ts.get("score_b_max", 0.0)):.2f} &bull; Cặp: {pairs_b}</div>'
        f"</div>"
        f'<div class="tier2-card {agree_cls}">'
        f'<div class="tier2-card-label">Trạng thái đồng thuận tại t = {int(row_at_ts.get("timestamp", 0))}s</div>'
        f'<div class="tier2-card-val" style="font-size:1.05rem;">{_esc(agree_txt)}</div>'
        f'<div class="tier2-card-sub">GT sự cố: {"Có" if int(row_at_ts.get("gt_incident_active", 0)) == 1 else "Không"} &bull; Sóng nén: {"Có" if int(row_at_ts.get("gt_wave_active", 0)) == 1 else "Không"}</div>'
        f"</div>"
        f"</div>"
    )


def render_data_health_badge_html(health: dict[str, Any]) -> str:
    """Render compact sidebar Data Health badge for source type, contract, and manifest sync."""
    source_type = str(health.get("source_type", "mock"))
    if source_type == "sumo_real":
        src_cls = "health-pill-real"
        src_text = "SUMO REAL DATA"
    else:
        src_cls = "health-pill-mock"
        src_text = "MOCK DATA (DEMO)"

    checked = int(health.get("checked_count", 0))
    passed = int(health.get("passed_count", 0))
    if bool(health.get("contract_passed", False)):
        contract_cls = "health-pill-pass"
        contract_text = f"CONTRACT PASS ({passed}/{checked})"
    else:
        contract_cls = "health-pill-fail"
        contract_text = f"CONTRACT FAIL ({passed}/{checked})"

    manifest_present = bool(health.get("manifest_present", False))
    manifest_in_sync = health.get("manifest_in_sync")
    short_sha = str(health.get("manifest_git_sha") or "unknown")
    if manifest_present and manifest_in_sync is True:
        manifest_cls = "health-pill-sync"
        manifest_text = f"MANIFEST SYNCED • {short_sha}"
    elif manifest_present and manifest_in_sync is False:
        manifest_cls = "health-pill-stale"
        manifest_text = "MANIFEST OUT-OF-SYNC"
    else:
        manifest_cls = "health-pill-stale"
        manifest_text = "CHƯA CÓ MANIFEST"

    scenario_count = int(health.get("scenario_count", 0))
    model_count = int(health.get("model_count", 0))

    return (
        '<div class="health-card">'
        '<div class="health-row">'
        f'<span class="health-pill {src_cls}">{_esc(src_text)}</span>'
        f'<span class="health-pill {contract_cls}">{_esc(contract_text)}</span>'
        "</div>"
        '<div class="health-row">'
        f'<span class="health-pill {manifest_cls}">{_esc(manifest_text)}</span>'
        "</div>"
        f'<div class="health-meta">{scenario_count} kịch bản &bull; {model_count} mô hình AID</div>'
        "</div>"
    )
