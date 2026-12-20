"""Tab 4: Sim-to-Real CCTV virtual loop verification & domain shift diagnostics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.tv5_eval_dashboard.charts import build_sim_to_real_timeline_figure, build_traffic_shift_figure
from src.tv5_eval_dashboard.data_loader import (
    build_sim_to_real_detail_table,
    filter_sim_to_real_clip,
    get_cached_traffic_shift,
    load_sim_to_real_bundle,
)
from src.tv5_eval_dashboard.theme import render_advisory_vsl_cards_html, render_domain_shift_cards_html


def render_sim2real_tab(
    *,
    processed_dir: Path,
    output_dir: Path,
    sensor_df: pd.DataFrame | None = None,
) -> None:
    """Render Tab 4 Sim-to-Real CCTV clip comparison, video verification, and PSI/KS domain shift."""
    st.subheader("Kiểm Chứng Chuyển Giao Từ SUMO Sang Video CCTV Cao Tốc (Sim-to-Real)")
    video_df, pred_v_cal8, pred_v_mlp, adv_vsl_df, is_real_s2r = load_sim_to_real_bundle(
        processed_dir, output_dir
    )

    if is_real_s2r:
        st.success(
            "Đang hiển thị kết quả **Sim-to-Real thực tế** trích xuất từ video CCTV "
            f"(`{processed_dir / 'video_sensor_data.csv'}`)."
        )
    else:
        st.info(
            "Đang hiển thị **dữ liệu mẫu Virtual Loop CCTV (300s)** để minh họa trực quan. "
            "Để nạp clip thật, chạy `video_virtual_loop.py` → `scripts/run_sim_to_real_eval.py` "
            "hoặc tải trực tiếp clip `.mp4` bên dưới."
        )

    clip_ids = sorted(video_df["scenario_id"].astype(str).unique().tolist())
    if len(clip_ids) > 1:
        selected_clip = st.selectbox(
            "Chọn clip CCTV kiểm chứng",
            options=clip_ids,
            key="s2r_clip_selector",
        )
    else:
        selected_clip = clip_ids[0]

    video_clip_df, pred_clip_cal8, pred_clip_mlp, adv_clip_df = filter_sim_to_real_clip(
        video_df, pred_v_cal8, pred_v_mlp, adv_vsl_df, selected_clip
    )

    cal8_vsl_rows = adv_clip_df[adv_clip_df["model_name"] == "cal_8"]
    mlp_vsl_rows = adv_clip_df[adv_clip_df["model_name"] == "mlp"]
    cal8_alarms = int(pred_clip_cal8["pred_incident"].sum())
    mlp_alarms = int(pred_clip_mlp["pred_incident"].sum())
    cal8_min_vsl = float(cal8_vsl_rows["advisory_vsl_s00_kmh"].min()) if not cal8_vsl_rows.empty else 100.0
    mlp_min_vsl = float(mlp_vsl_rows["advisory_vsl_s00_kmh"].min()) if not mlp_vsl_rows.empty else 100.0

    st.markdown(
        render_advisory_vsl_cards_html(cal8_min_vsl, mlp_min_vsl, cal8_alarms, mlp_alarms),
        unsafe_allow_html=True,
    )

    if sensor_df is not None and not sensor_df.empty and not video_clip_df.empty:
        try:
            s2r_shift_df = get_cached_traffic_shift(sensor_df, video_clip_df, include_pair_features=True)
            st.markdown(
                render_domain_shift_cards_html(s2r_shift_df, source_label="SUMO", target_label="CCTV"),
                unsafe_allow_html=True,
            )
            with st.expander("📊 Chi tiết dịch chuyển phân bố Sim-to-Real (PSI / KS-test)", expanded=False):
                st.plotly_chart(
                    build_traffic_shift_figure(
                        s2r_shift_df,
                        title="Dịch chuyển phân bố SUMO → CCTV (PSI theo đặc trưng)",
                        theme="dark",
                    ),
                    width="stretch",
                )
                st.dataframe(s2r_shift_df, width="stretch", hide_index=True)
        except ValueError as exc:
            st.caption(f"Chưa thể tính Sim-to-Real Domain Shift: {exc}")

    left_col, right_col = st.columns([1.35, 1.0])
    with left_col:
        s2r_fig = build_sim_to_real_timeline_figure(
            video_clip_df, pred_clip_cal8, pred_clip_mlp, theme="dark"
        )
        st.plotly_chart(s2r_fig, width="stretch")

    with right_col:
        st.markdown("#### 🎥 Khung Hình Camera CCTV Xác Nhận (TIMS Bước 2)")
        uploaded_clip = st.file_uploader(
            "Tải lên clip CCTV cao tốc cố định (.mp4 / .mov / .avi) để đối chiếu trực quan",
            type=["mp4", "mov", "avi"],
            key="sim_to_real_video_uploader",
        )
        if uploaded_clip is not None:
            st.video(uploaded_clip)
        else:
            st.caption(
                "Chưa tải clip `.mp4`. Khi trình diễn trước hội đồng, chọn clip CCTV cố định "
                "tại đây để chiếu song song cùng chuỗi cảm biến vòng dò ảo (S00–S01) và cảnh báo Cal #8 vs. MLP."
            )

    st.markdown("#### 📋 Bảng Đối Chứng Chi Tiết Theo Chu Kỳ 30s (California #8 vs. MLP)")
    merged_tbl = build_sim_to_real_detail_table(video_clip_df, pred_clip_cal8, pred_clip_mlp)
    st.dataframe(merged_tbl, width="stretch", hide_index=True)
