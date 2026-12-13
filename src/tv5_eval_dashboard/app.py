"""TV 5: Traffic Management Center (TMC) Dashboard — Streamlit + Plotly.

Run:
    streamlit run src/tv5_eval_dashboard/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when launched via `streamlit run src/tv5_eval_dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import OUTPUT_DATA_DIR, PROCESSED_DATA_DIR, STATION_IDS, STATION_POSITIONS_M
from src.tv5_eval_dashboard.metrics import compute_roc_data, compute_vsl_kpi_summary

st.set_page_config(
    page_title="TMC Control Room — Cao tốc VN (Nhóm Thanh Tùng)",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@500;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .tmc-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 18px;
        color: #f8fafc;
    }
    .tmc-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        background: #0284c7;
        color: #f8fafc;
        margin-bottom: 6px;
    }
    .vsl-sign {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 48px;
        height: 48px;
        border-radius: 50%;
        border: 5px solid #dc2626;
        background: #ffffff;
        color: #0f172a;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        font-size: 15px;
    }
    .vsl-sign-normal { border-color: #16a34a; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dashboard_data():
    sensor_path = PROCESSED_DATA_DIR / "sensor_data.csv"
    gt_path = PROCESSED_DATA_DIR / "ground_truth.csv"
    vsl_path = OUTPUT_DATA_DIR / "vsl_comparison.csv"
    metrics_path = OUTPUT_DATA_DIR / "metrics_summary.csv"

    if not sensor_path.exists() or not gt_path.exists():
        return None, None, None, None, {}

    sensor_df = pd.read_csv(sensor_path)
    gt_df = pd.read_csv(gt_path)
    vsl_df = pd.read_csv(vsl_path) if vsl_path.exists() else None
    metrics_df = pd.read_csv(metrics_path) if metrics_path.exists() else None

    preds: dict[str, pd.DataFrame] = {}
    for p_file in sorted(OUTPUT_DATA_DIR.glob("predictions_*.csv")):
        model_key = p_file.stem.replace("predictions_", "")
        preds[model_key] = pd.read_csv(p_file)
    return sensor_df, gt_df, vsl_df, metrics_df, preds


sensor_df, gt_df, vsl_df, metrics_df, preds_map = load_dashboard_data()

st.markdown(
    """
    <div class="tmc-header">
        <span class="tmc-badge">ITS TMC CONTROL ROOM • NHÓM THANH TÙNG</span>
        <h2 style="margin: 4px 0 4px 0;">Giám Sát Sự Cố Cao Tốc 5 km (California + ML) & Điều Tiết VSL</h2>
        <p style="margin: 0; color: #94a3b8; font-size: 14px;">
            11 trạm cảm biến vòng từ E1 (500 m/trạm, chu kỳ 30s) • 3 làn chính + 1 làn khẩn cấp • Chế độ Replay dữ liệu chuẩn Data Contract
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if sensor_df is None or gt_df is None:
    st.warning(
        "Chưa tìm thấy dữ liệu trong `data/processed/`. Hãy chạy `python scripts/run_pipeline_demo.py` trước rồi tải lại trang."
    )
    st.stop()

with st.sidebar:
    st.header("Điều khiển TMC")
    scenarios = sorted(sensor_df["scenario_id"].unique().tolist())
    selected_scenario = st.selectbox("Kịch bản mô phỏng", scenarios, index=0)

    available_models = list(preds_map.keys())
    selected_model = st.selectbox(
        "Thuật toán AID hiển thị",
        available_models if available_models else ["(Chưa chạy pipeline)"],
    )

    sc_times = sorted(sensor_df[sensor_df["scenario_id"] == selected_scenario]["timestamp"].unique().tolist())
    selected_t = st.slider(
        "Mốc thời gian Replay (giây)",
        min_value=int(sc_times[0]),
        max_value=int(sc_times[-1]),
        value=int(sc_times[len(sc_times) // 2]),
        step=30,
    )
    st.caption(f"Thời gian mô phỏng: **{selected_t // 60:02d}:{selected_t % 60:02d}**")

tab1, tab2, tab3 = st.tabs(
    ["🗺️ Bản Đồ Cao Tốc 5 km & VSL", "📊 Benchmark AID (California vs ML)", "🚦 Hiệu Quả Điều Tiết VSL"]
)

with tab1:
    snap_df = sensor_df[
        (sensor_df["scenario_id"] == selected_scenario) & (sensor_df["timestamp"] == selected_t)
    ].sort_values("position_m")
    gt_snap = gt_df[
        (gt_df["scenario_id"] == selected_scenario) & (gt_df["timestamp"] == selected_t)
    ]

    pred_snap = None
    if selected_model in preds_map:
        p_df = preds_map[selected_model]
        pred_snap = p_df[(p_df["scenario_id"] == selected_scenario) & (p_df["timestamp"] == selected_t)]

    active_gt_pairs = gt_snap[gt_snap["is_incident"] == 1]["pair_id"].tolist()
    active_pred_pairs = (
        pred_snap[pred_snap["pred_incident"] == 1]["pair_id"].tolist() if pred_snap is not None else []
    )
    max_occ = float(snap_df["occupancy_pct"].max())
    min_spd = float(snap_df["speed_kmh"].min())
    emg_viol = float(snap_df["emergency_lane_flow_vph"].max())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trạng thái sự cố thật", ", ".join(active_gt_pairs) if active_gt_pairs else "Bình thường")
    c2.metric(f"Cảnh báo ({selected_model})", ", ".join(active_pred_pairs) if active_pred_pairs else "Không")
    c3.metric("Occupancy cao nhất", f"{max_occ:.1f}%", delta=f"Min Speed: {min_spd:.1f} km/h", delta_color="off")
    c4.metric("Lấn làn khẩn cấp (VN)", f"{emg_viol:.0f} xe/h")

    # Corridor Occupancy & Speed Longitudinal Chart
    fig_corridor = go.Figure()
    fig_corridor.add_trace(
        go.Bar(
            x=snap_df["station_id"],
            y=snap_df["occupancy_pct"],
            name="Occupancy (%)",
            marker_color=[
                "#dc2626" if o >= 30 else ("#f59e0b" if o >= 20 else "#0284c7")
                for o in snap_df["occupancy_pct"]
            ],
        )
    )
    fig_corridor.add_trace(
        go.Scatter(
            x=snap_df["station_id"],
            y=snap_df["speed_kmh"],
            name="Tốc độ trung bình (km/h)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#10b981", width=3),
            marker=dict(size=8),
        )
    )
    fig_corridor.update_layout(
        title=f"Phân bố Occupancy & Tốc độ dọc 11 trạm E1 (t = {selected_t}s)",
        xaxis_title="Trạm cảm biến E1 (cách nhau 500 m: S00 @ 500m → S10 @ 5500m)",
        yaxis=dict(title="Occupancy (%)", range=[0, 100]),
        yaxis2=dict(title="Tốc độ (km/h)", overlaying="y", side="right", range=[0, 120]),
        template="plotly_dark",
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_corridor, width="stretch")

    # VSL Gantry Signs strip
    st.subheader("Biển báo Tốc độ Biến thiên (VSL Gantry) dọc tuyến")
    sign_speeds = {sid: 100 for sid in STATION_IDS}
    for pid in active_pred_pairs:
        idx = int(pid[1:])
        sign_speeds[STATION_IDS[idx]] = min(sign_speeds[STATION_IDS[idx]], 60)
        if idx - 1 >= 0:
            sign_speeds[STATION_IDS[idx - 1]] = min(sign_speeds[STATION_IDS[idx - 1]], 80)
        if idx - 2 >= 0:
            sign_speeds[STATION_IDS[idx - 2]] = min(sign_speeds[STATION_IDS[idx - 2]], 80)

    cols = st.columns(len(STATION_IDS))
    for i, sid in enumerate(STATION_IDS):
        spd = sign_speeds[sid]
        css_cls = "vsl-sign vsl-sign-normal" if spd == 100 else "vsl-sign"
        cols[i].markdown(
            f"<div style='text-align:center;'>"
            f"<div class='{css_cls}'>{spd}</div>"
            f"<div style='font-size:12px;margin-top:4px;font-weight:600;'>{sid}</div>"
            f"<div style='font-size:11px;color:#94a3b8;'>{STATION_POSITIONS_M[sid]}m</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

with tab2:
    if metrics_df is not None:
        st.subheader("Bảng tổng hợp chỉ số ITS (DR, FAR, MTTD, PI, ROC-AUC)")
        st.dataframe(metrics_df, width="stretch", hide_index=True)

    if preds_map:
        st.subheader("Đường cong ROC đối chứng các mô hình AID")
        fig_roc = go.Figure()
        palette = ["#38bdf8", "#f59e0b", "#10b981", "#a855f7", "#f43f5e"]
        for i, (m_name, p_df) in enumerate(preds_map.items()):
            fpr, tpr, auc_val = compute_roc_data(gt_df, p_df)
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{m_name} (AUC = {auc_val:.3f})",
                    line=dict(width=2.5, color=palette[i % len(palette)]),
                )
            )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#64748b"))
        )
        fig_roc.update_layout(
            xaxis_title="False Positive Rate (FPR)",
            yaxis_title="True Positive Rate (TPR)",
            template="plotly_dark",
            height=420,
        )
        st.plotly_chart(fig_roc, width="stretch")

with tab3:
    if vsl_df is None:
        st.info("Chưa có `data/outputs/vsl_comparison.csv`. Hãy chạy pipeline demo hoặc TV 4 TraCI VSL.")
    else:
        kpi = compute_vsl_kpi_summary(vsl_df)
        k1, k2, k3 = st.columns(3)
        k1.metric(
            "Tổng tổn thất thời gian (xe·giờ)",
            f"{kpi['delay_with_vsl_veh_hr']} (VSL)",
            delta=f"-{kpi['delay_reduction_pct']}% so với No-VSL ({kpi['delay_no_vsl_veh_hr']})",
            delta_color="inverse",
        )
        k2.metric(
            "Số lượt phanh gấp (≤ -4.5 m/s²)",
            f"{kpi['hard_braking_with_vsl']} (VSL)",
            delta=f"-{kpi['hard_braking_reduction_pct']}% so với No-VSL ({kpi['hard_braking_no_vsl']})",
            delta_color="inverse",
        )
        k3.metric(
            "Chiều dài hàng chờ cực đại (m)",
            f"{kpi['max_queue_with_vsl_m']} m (VSL)",
            delta=f"-{kpi['max_queue_reduction_pct']}% so với No-VSL ({kpi['max_queue_no_vsl_m']} m)",
            delta_color="inverse",
        )

        agg = (
            vsl_df.groupby(["vsl_enabled", "timestamp"], as_index=False)
            .agg({"total_delay_veh_hr": "max", "hard_braking_count": "sum", "queue_length_m": "max"})
        )
        fig_vsl = go.Figure()
        for flag, label, color in [(0, "Không VSL (Baseline)", "#ef4444"), (1, "Có VSL (100→80→60 km/h)", "#10b981")]:
            sub = agg[agg["vsl_enabled"] == flag]
            fig_vsl.add_trace(
                go.Scatter(x=sub["timestamp"], y=sub["total_delay_veh_hr"], mode="lines", name=label, line=dict(width=3, color=color))
            )
        fig_vsl.update_layout(
            title="So sánh tổn thất thời gian tích lũy (xe·giờ): Không VSL vs Có VSL",
            xaxis_title="Thời gian mô phỏng (giây)",
            yaxis_title="Tổng tổn thất thời gian (xe·giờ)",
            template="plotly_dark",
            height=400,
        )
        st.plotly_chart(fig_vsl, width="stretch")
