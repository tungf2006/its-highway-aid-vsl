"""TMC Streamlit Control Room Dashboard for Vietnam Expressway AID & VSL (TV 5B)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import (  # noqa: E402
    OUTPUT_DATA_DIR,
    PROCESSED_DATA_DIR,
    STATION_IDS,
    STATION_PAIRS,
    STATION_POSITIONS_M,
)
from src.tv4_ml_vsl.vsl_controller import RuleBasedVSLController  # noqa: E402
from src.tv5_eval_dashboard.metrics import (  # noqa: E402
    compute_roc_data,
    compute_vsl_kpi_summary,
)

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
    grid-template-columns: repeat(11, minmax(64px, 1fr));
    gap: 8px;
    background-color: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 16px 12px;
    margin: 12px 0 18px 0;
    overflow-x: auto;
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
</style>
"""


def _resolve_data_dirs() -> tuple[Path, Path]:
    """Resolve processed and output directories with optional env var overrides."""
    processed_env = os.environ.get("ITS_PROCESSED_DIR")
    output_env = os.environ.get("ITS_OUTPUT_DIR")
    processed_dir = Path(processed_env) if processed_env else PROCESSED_DATA_DIR
    output_dir = Path(output_env) if output_env else OUTPUT_DATA_DIR
    return processed_dir, output_dir


def _format_reduction_delta(pct: float) -> str:
    """Format a VSL reduction percentage so reductions display as '-X.X%'."""
    if pct >= 0.0:
        return f"-{pct:.1f}%"
    return f"+{abs(pct):.1f}%"


def _load_datasets(
    processed_dir: Path,
    output_dir: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, pd.DataFrame],
] | None:
    """Load required CSV artifacts; return None if any required file is missing."""
    sensor_path = processed_dir / "sensor_data.csv"
    gt_path = processed_dir / "ground_truth.csv"
    vsl_path = output_dir / "vsl_comparison.csv"
    summary_path = output_dir / "metrics_summary.csv"

    required_files = [sensor_path, gt_path, vsl_path, summary_path]
    if any(not p.is_file() or p.stat().st_size == 0 for p in required_files):
        return None

    predictions: dict[str, pd.DataFrame] = {}
    for model_name in MODEL_ORDER:
        pred_path = output_dir / f"predictions_{model_name}.csv"
        if pred_path.is_file() and pred_path.stat().st_size > 0:
            predictions[model_name] = pd.read_csv(pred_path)

    if not predictions:
        return None

    sensor_df = pd.read_csv(sensor_path)
    gt_df = pd.read_csv(gt_path, keep_default_na=False)
    vsl_df = pd.read_csv(vsl_path)
    summary_df = pd.read_csv(summary_path)
    return sensor_df, gt_df, vsl_df, summary_df, predictions


def _compute_gantry_speeds_at_timestamp(
    scenario_sensor_df: pd.DataFrame,
    scenario_pred_df: pd.DataFrame,
    selected_ts: int,
) -> dict[str, float]:
    """Run RuleBasedVSLController causally up to selected_ts to get S00..S10 signs."""
    controller = RuleBasedVSLController()
    sensor_upto = scenario_sensor_df[scenario_sensor_df["timestamp"] <= selected_ts]
    pred_upto = scenario_pred_df[scenario_pred_df["timestamp"] <= selected_ts]

    pred_by_ts: dict[int, list[dict[str, Any]]] = {
        int(ts): grp[["pair_id", "alarm_state", "pred_incident"]].to_dict("records")
        for ts, grp in pred_upto.groupby("timestamp", sort=True)
    }

    latest_limits: dict[str, float] = {sid: 100.0 for sid in STATION_IDS}
    for ts, grp in sensor_upto.groupby("timestamp", sort=True):
        ts_int = int(ts)
        snapshot = {
            str(row["station_id"]): {
                "flow_vph": float(row["flow_vph"]),
                "speed_kmh": float(row["speed_kmh"]),
                "occupancy_pct": float(row["occupancy_pct"]),
            }
            for _, row in grp.iterrows()
        }
        alarms = pred_by_ts.get(ts_int, [])
        latest_limits = controller.compute_speed_limits(ts_int, alarms, snapshot)
    return latest_limits


def _render_gantry_html(gantry_speeds: dict[str, float]) -> str:
    """Render 11 circular VSL gantry signs (100 green ring; 80/60 red ring)."""
    items: list[str] = []
    for sid in STATION_IDS:
        limit = int(round(gantry_speeds.get(sid, 100.0)))
        sign_cls = "vsl-sign-normal" if limit >= 100 else "vsl-sign-restricted"
        km_label = f"{STATION_POSITIONS_M[sid] / 1000.0:.1f} km"
        items.append(
            f'<div class="gantry-item">'
            f'<div class="vsl-sign {sign_cls}">{limit}</div>'
            f'<div class="gantry-station">{sid}</div>'
            f'<div class="gantry-km">{km_label}</div>'
            f"</div>"
        )
    return f'<div class="gantry-strip">{"".join(items)}</div>'


def _build_corridor_profile_figure(
    snap_df: pd.DataFrame,
    active_alarm_pairs: list[str],
) -> go.Figure:
    """Create dual-axis Plotly Occupancy (bar) + Speed (line) corridor profile."""
    ordered = snap_df.set_index("station_id").reindex(STATION_IDS).reset_index()
    occ_vals = ordered["occupancy_pct"].to_numpy(dtype=float)
    spd_vals = ordered["speed_kmh"].to_numpy(dtype=float)

    bar_colors = [
        "#EF4444" if occ >= 30.0 else "#F59E0B" if occ >= 20.0 else "#0EA5E9"
        for occ in occ_vals
    ]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=STATION_IDS,
            y=occ_vals,
            name="Chiếm dụng (%)",
            marker_color=bar_colors,
            opacity=0.82,
            hovertemplate="Trạm %{x}<br>Occupancy: %{y:.1f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=STATION_IDS,
            y=spd_vals,
            name="Tốc độ (km/h)",
            mode="lines+markers",
            line={"color": "#38BDF8", "width": 3},
            marker={"size": 8, "color": "#E0F2FE", "line": {"color": "#0284C7", "width": 2}},
            hovertemplate="Trạm %{x}<br>Tốc độ: %{y:.1f} km/h<extra></extra>",
        ),
        secondary_y=True,
    )

    pair_lookup = {pair_id: (up_s, down_s) for pair_id, up_s, down_s in STATION_PAIRS}
    for pair_id in active_alarm_pairs:
        if pair_id in pair_lookup:
            up_s, down_s = pair_lookup[pair_id]
            fig.add_vrect(
                x0=up_s,
                x1=down_s,
                fillcolor="rgba(239, 68, 68, 0.16)",
                line_width=1,
                line_color="rgba(239, 68, 68, 0.7)",
                annotation_text=f"Sự cố {pair_id}",
                annotation_position="top left",
                annotation_font_color="#FCA5A5",
            )

    fig.update_layout(
        title="Hồ sơ Chiếm dụng & Tốc độ dọc tuyến 5 km (S00 → S10)",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1120",
        font={"family": "Inter, sans-serif", "color": "#E2E8F0"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 48, "r": 48, "t": 60, "b": 42},
        height=410,
    )
    fig.update_xaxes(title_text="Trạm cảm biến vòng từ E1", gridcolor="#1E293B")
    fig.update_yaxes(
        title_text="Tỷ lệ chiếm dụng (%)",
        range=[0, 100],
        gridcolor="#1E293B",
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Tốc độ trung bình (km/h)",
        range=[0, 115],
        showgrid=False,
        secondary_y=True,
    )
    return fig


def _build_roc_figure(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
) -> go.Figure:
    """Create multi-model Plotly ROC curve figure."""
    fig = go.Figure()
    for model_name in MODEL_ORDER:
        if model_name not in predictions:
            continue
        try:
            fpr, tpr, auc_val = compute_roc_data(gt_df, predictions[model_name])
        except ValueError:
            continue
        label = f"{MODEL_LABELS.get(model_name, model_name)} (AUC = {auc_val:.4f})"
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=label,
                line={"color": MODEL_COLORS.get(model_name, "#38BDF8"), "width": 2.6},
                hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>" + label + "</extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Ngẫu nhiên (AUC = 0.50)",
            line={"color": "#475569", "width": 1.5, "dash": "dash"},
        )
    )

    fig.update_layout(
        title="Đường cong ROC — So sánh 5 mô hình AID (California vs ML)",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1120",
        font={"family": "Inter, sans-serif", "color": "#E2E8F0"},
        xaxis={"title": "False Positive Rate (FPR)", "range": [0, 1], "gridcolor": "#1E293B"},
        yaxis={"title": "True Positive Rate (TPR)", "range": [0, 1.02], "gridcolor": "#1E293B"},
        legend={"yanchor": "bottom", "y": 0.04, "xanchor": "right", "x": 0.98},
        margin={"l": 50, "r": 30, "t": 54, "b": 46},
        height=430,
    )
    return fig


def _build_vsl_delay_figure(vsl_df: pd.DataFrame) -> go.Figure:
    """Plot cumulative corridor delay comparing VSL OFF vs VSL ON (multi-scenario safe)."""
    agg = (
        vsl_df.groupby(["vsl_enabled", "scenario_id", "timestamp"], sort=True)
        .agg({"total_delay_veh_hr": "max"})
        .groupby(["vsl_enabled", "timestamp"], sort=True)
        .sum()
        .reset_index()
    )

    no_vsl = agg[agg["vsl_enabled"] == 0]
    with_vsl = agg[agg["vsl_enabled"] == 1]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=no_vsl["timestamp"] / 60.0,
            y=no_vsl["total_delay_veh_hr"],
            mode="lines",
            name="Không VSL (Baseline)",
            line={"color": "#EF4444", "width": 2.8, "dash": "dot"},
            hovertemplate="t = %{x:.1f} phút<br>Độ trễ: %{y:.2f} xe·giờ<extra>Không VSL</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=with_vsl["timestamp"] / 60.0,
            y=with_vsl["total_delay_veh_hr"],
            mode="lines",
            name="Có VSL (Điều tiết tự động 100→80→60)",
            line={"color": "#10B981", "width": 3.0},
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.14)",
            hovertemplate="t = %{x:.1f} phút<br>Độ trễ: %{y:.2f} xe·giờ<extra>Có VSL</extra>",
        )
    )

    fig.update_layout(
        title={"text": "Độ trễ tích lũy toàn tuyến: Không VSL vs Có VSL", "y": 0.96, "x": 0.0, "xanchor": "left"},
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1120",
        font={"family": "Inter, sans-serif", "color": "#E2E8F0"},
        xaxis={"title": "Thời gian mô phỏng (phút)", "gridcolor": "#1E293B"},
        yaxis={"title": "Tổng độ trễ tích lũy (xe·giờ)", "gridcolor": "#1E293B"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        margin={"l": 52, "r": 30, "t": 88, "b": 46},
        height=430,
    )
    return fig


def main() -> None:
    """Render the 3-tab ITS TMC Control Room Streamlit dashboard."""
    st.set_page_config(
        page_title="TMC Control Room — Cao tốc Việt Nam AID & VSL",
        page_icon="🛣️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(TMC_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="tmc-header">
            <div class="tmc-title">Trung Tâm Điều Hành Giao Thông Cao Tốc (TMC) — AID & VSL</div>
            <div class="tmc-subtitle">
                CORRIDOR: 5.0 KM (3 MAIN LANES + 1 EMERGENCY SHOULDER) &bull;
                11 E1 LOOPS (S00–S10) &bull; SAMPLING: 30s &bull; VSL: 100 → 80 → 60 KM/H
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    processed_dir, output_dir = _resolve_data_dirs()
    loaded = _load_datasets(processed_dir, output_dir)
    if loaded is None:
        st.warning(
            "Chưa tìm thấy dữ liệu mô phỏng và kết quả phân tích trong "
            f"`{processed_dir}` / `{output_dir}`. "
            "Vui lòng chạy lệnh `python scripts/run_pipeline_demo.py` trước khi mở bảng điều khiển."
        )
        st.stop()
        return

    sensor_df, gt_df, vsl_df, summary_df, predictions = loaded

    # Sidebar controls
    st.sidebar.header("🎛️ Bộ Điều Khiển TMC")
    scenarios = sorted(sensor_df["scenario_id"].astype(str).unique().tolist())
    default_scn_idx = (
        scenarios.index("vn_bad_high_acc2") if "vn_bad_high_acc2" in scenarios else 0
    )
    selected_scenario = st.sidebar.selectbox(
        "Kịch bản cao tốc",
        options=scenarios,
        index=default_scn_idx,
    )

    available_models = [m for m in MODEL_ORDER if m in predictions]
    default_model_idx = (
        available_models.index("cal_8") if "cal_8" in available_models else 0
    )
    selected_model = st.sidebar.selectbox(
        "Thuật toán AID hiển thị",
        options=available_models,
        index=default_model_idx,
        format_func=lambda m: MODEL_LABELS.get(m, m),
    )

    scn_sensor = sensor_df[sensor_df["scenario_id"].astype(str) == selected_scenario]
    scn_gt = gt_df[gt_df["scenario_id"].astype(str) == selected_scenario]
    scn_pred = predictions[selected_model]
    scn_pred = scn_pred[scn_pred["scenario_id"].astype(str) == selected_scenario]

    timestamps = sorted(int(t) for t in scn_sensor["timestamp"].unique().tolist())
    inc_rows = scn_gt[scn_gt["is_incident"] == 1]
    if not inc_rows.empty:
        target_ts = int(inc_rows["incident_start_t"].iloc[0]) + 180
        default_ts = min(timestamps, key=lambda t: abs(t - target_ts))
    else:
        default_ts = timestamps[len(timestamps) // 2]

    selected_ts = int(
        st.sidebar.select_slider(
            "Mốc thời gian giám sát (giây)",
            options=timestamps,
            value=default_ts,
            format_func=lambda t: f"t = {t}s ({t // 60:02d}:{t % 60:02d})",
        )
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🗺️ Bản Đồ Cao Tốc 5 km & VSL",
            "📊 Benchmark AID (California vs ML)",
            "🚦 Hiệu Quả Điều Tiết VSL",
        ]
    )

    # ---- TAB 1: Live 5 km Highway Corridor & VSL Gantries ----
    with tab1:
        snap_df = scn_sensor[scn_sensor["timestamp"] == selected_ts].copy()
        pred_snap = scn_pred[scn_pred["timestamp"] == selected_ts].copy()
        active_alarms_df = pred_snap[pred_snap["pred_incident"] == 1]
        active_alarm_pairs = active_alarms_df["pair_id"].astype(str).tolist()

        mean_speed = float(snap_df["speed_kmh"].mean())
        min_spd_row = snap_df.loc[snap_df["speed_kmh"].idxmin()]
        min_speed = float(min_spd_row["speed_kmh"])
        min_speed_station = str(min_spd_row["station_id"])

        max_occ_row = snap_df.loc[snap_df["occupancy_pct"].idxmax()]
        max_occ = float(max_occ_row["occupancy_pct"])
        max_occ_station = str(max_occ_row["station_id"])

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric(
                label="Tốc độ TB tuyến",
                value=f"{mean_speed:.1f} km/h",
                delta=f"t = {selected_ts}s",
                delta_color="off",
            )
        with c2:
            st.metric(
                label="Tốc độ thấp nhất (Min Speed)",
                value=f"{min_speed:.1f} km/h",
                delta=f"Trạm {min_speed_station}",
                delta_color="off",
            )
        with c3:
            st.metric(
                label="Chiếm dụng cao nhất",
                value=f"{max_occ:.1f}%",
                delta=f"Trạm {max_occ_station}",
                delta_color="off",
            )
        with c4:
            alarm_text = (
                ", ".join(active_alarm_pairs) if active_alarm_pairs else "Thông thoáng"
            )
            st.metric(
                label="Báo động sự cố xác nhận",
                value=f"{len(active_alarm_pairs)} / {len(STATION_PAIRS)} cặp",
                delta=alarm_text,
                delta_color="off",
            )

        st.subheader("Biển báo tốc độ biến thiên VSL trên 11 giá long môn (S00 → S10)")
        gantry_speeds = _compute_gantry_speeds_at_timestamp(
            scn_sensor, scn_pred, selected_ts
        )
        st.markdown(_render_gantry_html(gantry_speeds), unsafe_allow_html=True)

        corridor_fig = _build_corridor_profile_figure(snap_df, active_alarm_pairs)
        st.plotly_chart(corridor_fig, width="stretch")

    # ---- TAB 2: AID Benchmark (California vs ML) ----
    with tab2:
        st.subheader("Bảng so sánh chỉ số hiệu năng AID (xếp hạng theo PI tăng dần)")
        display_df = summary_df.copy()
        display_df["Thuật toán"] = display_df["model_name"].map(
            lambda m: MODEL_LABELS.get(str(m), str(m))
        )
        bench_cols = [
            "Thuật toán",
            "model_name",
            "DR_pct",
            "FAR_pct",
            "MTTD_s",
            "PI",
            "ROC_AUC",
            "wave_false_alarms",
        ]
        display_df = display_df[[c for c in bench_cols if c in display_df.columns]].rename(
            columns={
                "model_name": "Mã mô hình",
                "DR_pct": "DR (%)",
                "FAR_pct": "FAR (%)",
                "MTTD_s": "MTTD (s)",
                "ROC_AUC": "ROC-AUC",
                "wave_false_alarms": "Báo giả sóng nén",
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True)

        roc_fig = _build_roc_figure(gt_df, predictions)
        st.plotly_chart(roc_fig, width="stretch")

    # ---- TAB 3: VSL Control Effectiveness ----
    with tab3:
        st.subheader("Đánh giá hiệu quả điều tiết tốc độ biến thiên VSL (Có VSL vs Không VSL)")
        vsl_kpi = compute_vsl_kpi_summary(vsl_df)

        k1, k2, k3 = st.columns(3)
        with k1:
            st.metric(
                label="Tổng độ trễ toàn tuyến",
                value=f"{vsl_kpi['delay_vsl_veh_hr']:.2f} xe·giờ",
                delta=_format_reduction_delta(vsl_kpi["delay_reduction_pct"]),
                delta_color="inverse",
            )
        with k2:
            st.metric(
                label="Số lượt phanh gấp",
                value=f"{vsl_kpi['hard_braking_vsl']:,} lượt",
                delta=_format_reduction_delta(vsl_kpi["hard_braking_reduction_pct"]),
                delta_color="inverse",
            )
        with k3:
            st.metric(
                label="Chiều dài hàng chờ tối đa",
                value=f"{vsl_kpi['max_queue_vsl_m']:.0f} m",
                delta=_format_reduction_delta(vsl_kpi["max_queue_reduction_pct"]),
                delta_color="inverse",
            )

        vsl_fig = _build_vsl_delay_figure(vsl_df)
        st.plotly_chart(vsl_fig, width="stretch")


if __name__ == "__main__":
    main()
