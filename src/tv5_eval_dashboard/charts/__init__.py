"""Modular dual-theme Plotly figure builders for TV5 TMC Dashboard & reports."""

from __future__ import annotations

from src.tv5_eval_dashboard.charts.benchmark import (
    build_confusion_matrix_figure,
    build_feature_importance_figure,
    build_mttd_distribution_figure,
    build_pr_figure,
    build_reliability_diagram_figure,
    build_roc_figure,
    build_segmented_bar_figure,
    build_traffic_shift_figure,
)
from src.tv5_eval_dashboard.charts.corridor import (
    _summarize_model_on_scenario,
    build_corridor_profile_figure,
    build_fundamental_diagram_figure,
    build_parallel_model_timeline_figure,
    build_space_time_heatmap_figure,
    summarize_scenario_detections,
)
from src.tv5_eval_dashboard.charts.sim2real import build_sim_to_real_timeline_figure
from src.tv5_eval_dashboard.charts.styles import PAIR_STATION_LOOKUP, STATION_DISPLAY_LABELS
from src.tv5_eval_dashboard.charts.vsl import (
    build_vsl_delay_figure,
    build_vsl_safety_smoothness_figure,
    build_vsl_station_impact_figure,
)

__all__ = [
    "PAIR_STATION_LOOKUP",
    "STATION_DISPLAY_LABELS",
    "_summarize_model_on_scenario",
    "build_confusion_matrix_figure",
    "build_corridor_profile_figure",
    "build_feature_importance_figure",
    "build_fundamental_diagram_figure",
    "build_mttd_distribution_figure",
    "build_parallel_model_timeline_figure",
    "build_pr_figure",
    "build_reliability_diagram_figure",
    "build_roc_figure",
    "build_segmented_bar_figure",
    "build_sim_to_real_timeline_figure",
    "build_space_time_heatmap_figure",
    "build_traffic_shift_figure",
    "build_vsl_delay_figure",
    "build_vsl_safety_smoothness_figure",
    "build_vsl_station_impact_figure",
    "summarize_scenario_detections",
]
