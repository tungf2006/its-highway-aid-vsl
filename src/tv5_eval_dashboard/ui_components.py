"""XSS-safe HTML rendering components for TMC Control Room Dashboard (TV 5)."""

from __future__ import annotations

import html
from typing import Any

from src.common.config import STATION_IDS, STATION_POSITIONS_M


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
    """Render VSL safety compliance cards (3-way directional when available) and smoothness."""
    tp_comp = float(safety_metrics["temporal_compliance_pct"])
    tp_viol = int(safety_metrics["temporal_step_violations"])
    tp_max = float(safety_metrics["max_temporal_gantry_jump_kmh"])
    std_red = float(safety_metrics["speed_std_reduction_pct"])
    shock_red = float(safety_metrics["shock_rate_reduction_pct"])

    has_directional = (
        "upstream_decel_compliance_pct" in safety_metrics
        and "downstream_release_compliance_pct" in safety_metrics
    )
    cards: list[tuple[str, str, str, str]] = [
        (
            "Tuân thủ thời gian (Temporal)",
            f"{tp_comp:.1f}%",
            f"Vi phạm: {tp_viol} | Max Δ = {tp_max:.0f} km/h",
            "tier2-card-good" if tp_viol == 0 else "tier2-card-warn",
        ),
    ]
    if has_directional:
        dec_comp = float(safety_metrics["upstream_decel_compliance_pct"])
        dec_viol = int(safety_metrics["upstream_decel_violations"])
        dec_max = float(safety_metrics["max_upstream_decel_jump_kmh"])
        rel_comp = float(safety_metrics["downstream_release_compliance_pct"])
        rel_viol = int(safety_metrics["downstream_release_violations"])
        rel_max = float(safety_metrics["max_downstream_release_jump_kmh"])
        cards.extend(
            [
                (
                    "Giảm tốc thượng lưu (Upstream Decel)",
                    f"{dec_comp:.1f}%",
                    f"Vi phạm: {dec_viol} | Max giảm = {dec_max:.0f} km/h",
                    "tier2-card-good" if dec_viol == 0 else "tier2-card-bad",
                ),
                (
                    "Giải tỏa hạ lưu (Downstream Release)",
                    f"{rel_comp:.1f}%",
                    f"Vi phạm: {rel_viol} | Max tăng = {rel_max:.0f} km/h",
                    "tier2-card-good" if rel_viol == 0 else "tier2-card-warn",
                ),
            ]
        )
    else:
        sp_comp = float(safety_metrics["spatial_compliance_pct"])
        sp_viol = int(safety_metrics["spatial_step_violations"])
        sp_max = float(safety_metrics["max_spatial_gantry_jump_kmh"])
        cards.append(
            (
                "Tuân thủ không gian (≤ 20 km/h)",
                f"{sp_comp:.1f}%",
                f"Vi phạm: {sp_viol} | Max Δ = {sp_max:.0f} km/h",
                "tier2-card-good" if sp_viol == 0 else "tier2-card-warn",
            )
        )

    cards.extend(
        [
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
    )

    items = [
        f'<div class="tier2-card {cls}">'
        f'<div class="tier2-card-label">{_esc(label)}</div>'
        f'<div class="tier2-card-val">{_esc(val)}</div>'
        f'<div class="tier2-card-sub">{_esc(sub)}</div>'
        f"</div>"
        for label, val, sub, cls in cards
    ]
    return f'<div class="tier2-card-grid">{"".join(items)}</div>'


def render_fd_summary_html(fd_stats: dict[str, Any]) -> str:
    """Render compact HTML summary bar for highway Fundamental Diagram regimes."""
    shares = fd_stats.get("regime_shares_pct") or {}
    cap_flow = float(fd_stats.get("capacity_flow_vph", 0.0))
    cap_occ = float(fd_stats.get("critical_occupancy_at_capacity_pct", 0.0))
    corr = float(fd_stats.get("speed_occupancy_corr", 0.0))
    chips = [
        f'<span class="mttd-chip">Sức chứa q<sub>max</sub>: <b>{cap_flow:,.0f} xe/h</b> (Occ {cap_occ:.1f}%)</span>',
        f'<span class="mttd-chip">Free-flow: <b>{float(shares.get("free_flow", 0.0)):.1f}%</b></span>',
        f'<span class="mttd-chip">Transition: <b>{float(shares.get("transition", 0.0)):.1f}%</b></span>',
        f'<span class="mttd-chip">Congested: <b>{float(shares.get("congested", 0.0)):.1f}%</b></span>',
        f'<span class="mttd-chip">Tương quan v–o: <b>{corr:.3f}</b></span>',
    ]
    return f'<div class="mttd-summary-bar">{"".join(chips)}</div>'


def render_domain_shift_cards_html(
    shift_df: Any,
    *,
    source_label: str = "SUMO",
    target_label: str = "CCTV",
) -> str:
    """Render compact PSI/KS domain shift summary cards between two traffic sources."""
    if shift_df is None or len(shift_df) == 0:
        return (
            '<div class="tier2-card-grid">'
            '<div class="tier2-card tier2-card-neutral">'
            f'<div class="tier2-card-label">Dịch chuyển miền ({_esc(source_label)} → {_esc(target_label)})</div>'
            '<div class="tier2-card-val">—</div>'
            '<div class="tier2-card-sub">Không đủ dữ liệu để tính PSI / KS-test.</div>'
            "</div></div>"
        )

    max_row = shift_df.sort_values("psi", ascending=False).iloc[0]
    max_psi = float(max_row["psi"])
    max_feat = str(max_row["feature"])
    major_cnt = int((shift_df["severity"].astype(str) == "severe").sum())
    mod_cnt = int((shift_df["severity"].astype(str) == "moderate").sum())
    sig_ks_cnt = int((shift_df["ks_pvalue"].astype(float) < 0.05).sum())
    total_feats = int(len(shift_df))

    if major_cnt > 0:
        overall_txt, overall_cls = "Dịch chuyển lớn", "tier2-card-bad"
    elif mod_cnt > 0:
        overall_txt, overall_cls = "Dịch chuyển vừa", "tier2-card-warn"
    else:
        overall_txt, overall_cls = "Ổn định", "tier2-card-good"

    cards = [
        (
            f"Trạng thái miền ({source_label} → {target_label})",
            overall_txt,
            f"{major_cnt} lớn • {mod_cnt} vừa / {total_feats} đặc trưng",
            overall_cls,
        ),
        (
            "PSI lớn nhất",
            f"{max_psi:.3f}",
            f"Đặc trưng: {max_feat}",
            "tier2-card-bad"
            if max_psi >= 0.25
            else ("tier2-card-warn" if max_psi >= 0.10 else "tier2-card-good"),
        ),
        (
            "KS-test khác biệt (p < 0.05)",
            f"{sig_ks_cnt}/{total_feats}",
            "Số đặc trưng lệch phân bố có ý nghĩa",
            "tier2-card-warn" if sig_ks_cnt > 0 else "tier2-card-good",
        ),
    ]
    items = [
        f'<div class="tier2-card {cls}">'
        f'<div class="tier2-card-label">{_esc(label)}</div>'
        f'<div class="tier2-card-val" style="font-size:1.18rem;">{_esc(val)}</div>'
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
