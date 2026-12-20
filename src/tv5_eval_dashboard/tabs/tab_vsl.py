"""Tab 3: Variable Speed Limit (VSL) effectiveness KPIs, scenario filter & directional safety."""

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


def _filter_vsl_dataframe(vsl_df: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == "ALL":
        return vsl_df
    scn_col = vsl_df["scenario_id"].astype(str)
    if scope == "VN_STANDARD":
        return vsl_df[scn_col.str.lower().str.contains("vn_standard", na=False)]
    if scope == "VN_BAD":
        return vsl_df[scn_col.str.lower().str.contains("vn_bad", na=False)]
    return vsl_df[scn_col == scope]


def render_vsl_tab(*, vsl_df: pd.DataFrame) -> None:
    """Render Tab 3 VSL control effectiveness KPIs and 3-way directional safety checks."""
    st.subheader("Đánh giá hiệu quả điều tiết tốc độ biến thiên VSL (Có VSL vs Không VSL)")

    scenarios = sorted(vsl_df["scenario_id"].astype(str).unique().tolist())
    filter_options = ["ALL", "VN_STANDARD", "VN_BAD", *scenarios]
    option_labels = {
        "ALL": "Tất cả kịch bản",
        "VN_STANDARD": "Nhóm hành vi chuẩn (vn_standard)",
        "VN_BAD": "Nhóm hành vi kém (vn_bad)",
    }
    selected_scope = st.selectbox(
        "Lọc kịch bản / hành vi lái VSL",
        options=filter_options,
        index=0,
        format_func=lambda k: option_labels.get(k, k),
        key="tab3_vsl_scope_filter",
    )
    filtered_vsl = _filter_vsl_dataframe(vsl_df, selected_scope)
    present_groups = (
        set(filtered_vsl["vsl_enabled"].astype(int).unique().tolist()) if not filtered_vsl.empty else set()
    )
    if present_groups != {0, 1}:
        st.warning(
            "Bộ lọc hiện tại chưa có đủ cả 2 nhóm `vsl_enabled=0` và `vsl_enabled=1`. "
            "Đang hiển thị toàn bộ dữ liệu."
        )
        filtered_vsl = vsl_df

    vsl_kpi = compute_vsl_kpi_summary(filtered_vsl)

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

    vsl_fig = build_vsl_delay_figure(filtered_vsl, theme="dark")
    st.plotly_chart(vsl_fig, width="stretch")

    col_q, col_b = st.columns(2)
    with col_q:
        st.plotly_chart(
            build_vsl_station_impact_figure(filtered_vsl, theme="dark", panel="queue"),
            width="stretch",
        )
    with col_b:
        st.plotly_chart(
            build_vsl_station_impact_figure(filtered_vsl, theme="dark", panel="braking"),
            width="stretch",
        )

    # ---- Directional Safety Compliance (Temporal / Upstream Decel / Downstream Release) ----
    st.subheader("Kiểm định an toàn chuyển bậc gantry (≤ 20 km/h) & độ mượt dòng xe VSL")
    vsl_safety = compute_vsl_safety_metrics(filtered_vsl)
    st.markdown(render_vsl_safety_cards_html(vsl_safety), unsafe_allow_html=True)

    col_d, col_g = st.columns(2)
    with col_d:
        st.plotly_chart(
            build_vsl_safety_smoothness_figure(filtered_vsl, theme="dark", panel="dispersion"),
            width="stretch",
        )
    with col_g:
        st.plotly_chart(
            build_vsl_safety_smoothness_figure(filtered_vsl, theme="dark", panel="gradient"),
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
