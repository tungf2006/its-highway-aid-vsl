"""Tab 3: Variable Speed Limit (VSL) effectiveness KPIs and station impact plots."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.tv5_eval_dashboard.charts import (
    build_vsl_delay_figure,
    build_vsl_safety_smoothness_figure,
    build_vsl_station_impact_figure,
)
from src.tv5_eval_dashboard.metrics import (
    compute_vsl_kpi_summary,
    compute_vsl_safety_metrics,
)
from src.tv5_eval_dashboard.theme import (
    format_reduction_delta,
    render_vsl_safety_cards_html,
)


def render_vsl_tab(*, vsl_df: pd.DataFrame) -> None:
    """Render Tab 3 VSL control effectiveness KPIs (strictly 3 metrics)."""
    st.subheader("Đánh giá hiệu quả điều tiết tốc độ biến thiên VSL (Có VSL vs Không VSL)")
    vsl_kpi = compute_vsl_kpi_summary(vsl_df)

    k1, k2, k3 = st.columns(3)
    with k1:
        st.metric(
            label="Tổng độ trễ toàn tuyến",
            value=f"{vsl_kpi['delay_vsl_veh_hr']:.2f} xe·giờ",
            delta=format_reduction_delta(vsl_kpi["delay_reduction_pct"]),
            delta_color="inverse",
        )
    with k2:
        st.metric(
            label="Số lượt phanh gấp",
            value=f"{vsl_kpi['hard_braking_vsl']:,} lượt",
            delta=format_reduction_delta(vsl_kpi["hard_braking_reduction_pct"]),
            delta_color="inverse",
        )
    with k3:
        st.metric(
            label="Chiều dài hàng chờ tối đa",
            value=f"{vsl_kpi['max_queue_vsl_m']:.0f} m",
            delta=format_reduction_delta(vsl_kpi["max_queue_reduction_pct"]),
            delta_color="inverse",
        )

    vsl_fig = build_vsl_delay_figure(vsl_df, theme="dark")
    st.plotly_chart(vsl_fig, width="stretch")

    col_q, col_b = st.columns(2)
    with col_q:
        st.plotly_chart(
            build_vsl_station_impact_figure(vsl_df, theme="dark", panel="queue"),
            width="stretch",
        )
    with col_b:
        st.plotly_chart(
            build_vsl_station_impact_figure(vsl_df, theme="dark", panel="braking"),
            width="stretch",
        )

    # ---- 2D-VSL: Safety Compliance (<=20 km/h) & Speed Smoothness ----
    st.subheader("Kiểm định an toàn chuyển bậc gantry (≤ 20 km/h) & độ mượt dòng xe VSL")
    vsl_safety = compute_vsl_safety_metrics(vsl_df)
    st.markdown(render_vsl_safety_cards_html(vsl_safety), unsafe_allow_html=True)

    col_d, col_g = st.columns(2)
    with col_d:
        st.plotly_chart(
            build_vsl_safety_smoothness_figure(vsl_df, theme="dark", panel="dispersion"),
            width="stretch",
        )
    with col_g:
        st.plotly_chart(
            build_vsl_safety_smoothness_figure(vsl_df, theme="dark", panel="gradient"),
            width="stretch",
        )

    dl1, dl2 = st.columns(2)
    with dl1:
        vsl_kpi_df = pd.DataFrame([vsl_kpi])
        st.download_button(
            label="⬇️ Tải vsl_kpi_summary.csv",
            data=vsl_kpi_df.to_csv(index=False).encode("utf-8"),
            file_name="vsl_kpi_summary.csv",
            mime="text/csv",
            key="dl_vsl_kpi",
        )
    with dl2:
        vsl_safety_df = pd.DataFrame([vsl_safety])
        st.download_button(
            label="⬇️ Tải vsl_safety_summary.csv",
            data=vsl_safety_df.to_csv(index=False).encode("utf-8"),
            file_name="vsl_safety_summary.csv",
            mime="text/csv",
            key="dl_vsl_safety",
        )
