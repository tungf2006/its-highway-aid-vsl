"""Backward-compatible theme facade re-exporting styles and HTML UI components (TV 5)."""

from __future__ import annotations

from src.tv5_eval_dashboard.styles import (
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_ORDER,
    PRESENTATION_CSS,
    PRINT_MODEL_COLORS,
    TMC_CSS,
    apply_figure_theme,
    get_model_colors,
)
from src.tv5_eval_dashboard.ui_components import (
    _delta_pill,
    _esc,
    format_reduction_delta,
    render_advisory_vsl_cards_html,
    render_alarm_console_html,
    render_data_health_badge_html,
    render_domain_shift_cards_html,
    render_fd_summary_html,
    render_gantry_html,
    render_mttd_summary_html,
    render_parallel_compare_cards_html,
    render_stat_verdict_card_html,
    render_vsl_safety_cards_html,
    render_what_if_delta_cards_html,
)

__all__ = [
    "MODEL_COLORS",
    "MODEL_LABELS",
    "MODEL_ORDER",
    "PRESENTATION_CSS",
    "PRINT_MODEL_COLORS",
    "TMC_CSS",
    "_delta_pill",
    "_esc",
    "apply_figure_theme",
    "format_reduction_delta",
    "get_model_colors",
    "render_advisory_vsl_cards_html",
    "render_alarm_console_html",
    "render_data_health_badge_html",
    "render_domain_shift_cards_html",
    "render_fd_summary_html",
    "render_gantry_html",
    "render_mttd_summary_html",
    "render_parallel_compare_cards_html",
    "render_stat_verdict_card_html",
    "render_vsl_safety_cards_html",
    "render_what_if_delta_cards_html",
]
