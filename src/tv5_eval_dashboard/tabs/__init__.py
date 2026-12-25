"""Modular tab renderers for the ITS TMC Streamlit Control Room Dashboard (TV 5)."""

from src.tv5_eval_dashboard.tabs.tab_benchmark import render_benchmark_tab
from src.tv5_eval_dashboard.tabs.tab_corridor import render_corridor_tab
from src.tv5_eval_dashboard.tabs.tab_sim2real import render_sim2real_tab
from src.tv5_eval_dashboard.tabs.tab_vsl import render_vsl_tab

__all__ = [
    "render_benchmark_tab",
    "render_corridor_tab",
    "render_sim2real_tab",
    "render_vsl_tab",
]
