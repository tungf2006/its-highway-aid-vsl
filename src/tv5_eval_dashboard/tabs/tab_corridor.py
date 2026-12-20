"""Tab 1: Live 5 km corridor, VSL gantry Auto-Play Replay Engine, and Space-Time Heatmap."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.common.config import STATION_PAIRS
from src.tv5_eval_dashboard.alarm_console import build_parallel_model_comparison_timeline
from src.tv5_eval_dashboard.charts import (
    build_corridor_profile_figure,
    build_fundamental_diagram_figure,
    build_parallel_model_timeline_figure,
    build_space_time_heatmap_figure,
    summarize_scenario_detections,
)
from src.tv5_eval_dashboard.data_loader import (
    compute_gantry_speeds_at_timestamp,
    get_cached_alarm_event_log,
    get_cached_fundamental_diagram,
    get_cached_gantry_timeline,
)
from src.tv5_eval_dashboard.theme import (
    MODEL_LABELS,
    MODEL_ORDER,
    render_alarm_console_html,
    render_fd_summary_html,
    render_gantry_html,
    render_mttd_summary_html,
    render_parallel_compare_cards_html,
)

SPEED_PRESETS: dict[str, float] = {
    "1x": 1.0,
    "2x": 0.5,
    "4x": 0.25,
}


def resolve_default_timestamp(timestamps: list[int], scn_gt: pd.DataFrame) -> int:
    """Pick default showcase timestamp (~180s after incident start, or midpoint)."""
    if not timestamps:
        return 0
    inc_rows = scn_gt[scn_gt["is_incident"] == 1]
    if not inc_rows.empty:
        target_ts = int(inc_rows["incident_start_t"].iloc[0]) + 180
        return min(timestamps, key=lambda t: abs(t - target_ts))
    return timestamps[len(timestamps) // 2]


def resolve_incident_start_timestamp(timestamps: list[int], scn_gt: pd.DataFrame) -> int:
    """Return timestamp closest to 30s before incident onset (or first timestamp)."""
    if not timestamps:
        return 0
    inc_rows = scn_gt[scn_gt["is_incident"] == 1]
    if not inc_rows.empty:
        onset = int(inc_rows["incident_start_t"].iloc[0])
        target_ts = max(timestamps[0], onset - 30)
        return min(timestamps, key=lambda t: abs(t - target_ts))
    return timestamps[0]


def step_timestamp(
    timestamps: list[int],
    current_ts: int,
    delta_steps: int,
    *,
    wrap: bool = False,
) -> int:
    """Advance or rewind current_ts within sorted timestamps list."""
    if not timestamps:
        return current_ts
    if current_ts in timestamps:
        idx = timestamps.index(current_ts)
    else:
        closest = min(timestamps, key=lambda t: abs(t - current_ts))
        idx = timestamps.index(closest)

    new_idx = idx + int(delta_steps)
    if wrap:
        return timestamps[new_idx % len(timestamps)]
    bounded = max(0, min(len(timestamps) - 1, new_idx))
    return timestamps[bounded]


def _set_timestamp(ts: int, *, stop_playback: bool = False) -> None:
    st.session_state["tmc_current_ts"] = int(ts)
    st.session_state["replay_ts_slider"] = int(ts)
    st.session_state["tmc_skip_next_advance"] = True
    if stop_playback:
        st.session_state["tmc_is_playing"] = False


def _on_slider_change() -> None:
    new_ts = int(st.session_state["replay_ts_slider"])
    st.session_state["tmc_current_ts"] = new_ts
    st.session_state["tmc_skip_next_advance"] = True


def _render_corridor_live_body(
    *,
    scn_sensor: pd.DataFrame,
    scn_gt: pd.DataFrame,
    scn_pred: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    selected_scenario: str,
    selected_model: str,
    timestamps: list[int],
    timeline: dict[int, dict[str, float]],
    auto_advance: bool,
) -> None:
    """Render synchronized Auto-Play Replay controls, 4 KPIs, VSL gantries, and charts."""
    default_ts = resolve_default_timestamp(timestamps, scn_gt)
    incident_ts = resolve_incident_start_timestamp(timestamps, scn_gt)

    if st.session_state.get("tmc_current_ts") not in timestamps:
        st.session_state["tmc_current_ts"] = default_ts

    is_playing = bool(st.session_state.get("tmc_is_playing", False))
    loop_enabled = bool(st.session_state.get("replay_loop", False))
    speed_label = str(st.session_state.get("replay_speed", "2x"))
    if speed_label not in SPEED_PRESETS:
        speed_label = "2x"

    # Handle automatic frame advancement inside timed fragments
    if auto_advance and is_playing:
        if st.session_state.get("tmc_skip_next_advance", False):
            st.session_state["tmc_skip_next_advance"] = False
        else:
            cur_ts = int(st.session_state["tmc_current_ts"])
            if cur_ts >= timestamps[-1] and not loop_enabled:
                st.session_state["tmc_is_playing"] = False
                st.session_state["tmc_skip_next_advance"] = True
                st.rerun()
                return
            next_ts = step_timestamp(timestamps, cur_ts, 1, wrap=loop_enabled)
            st.session_state["tmc_current_ts"] = next_ts
            st.session_state["replay_ts_slider"] = next_ts

    # Keep slider widget state synchronized before rendering it
    if st.session_state.get("replay_ts_slider") != st.session_state["tmc_current_ts"]:
        st.session_state["replay_ts_slider"] = int(st.session_state["tmc_current_ts"])

    # Replay Control Bar
    with st.container(border=True):
        ctrl_col, speed_col, status_col = st.columns([2.7, 0.95, 0.85])
        with ctrl_col:
            btn_cols = st.columns(5)
            with btn_cols[0]:
                st.button(
                    "Đầu",
                    icon=":material/first_page:",
                    key="replay_start",
                    help="Quay về đầu tuyến (mốc thời gian đầu tiên)",
                    width="stretch",
                    on_click=_set_timestamp,
                    args=(timestamps[0],),
                    kwargs={"stop_playback": False},
                )
            with btn_cols[1]:
                prev_ts = step_timestamp(timestamps, int(st.session_state["tmc_current_ts"]), -1)
                st.button(
                    "-30s",
                    icon=":material/skip_previous:",
                    key="replay_prev",
                    help="Lùi lại 1 chu kỳ cảm biến (-30s)",
                    width="stretch",
                    on_click=_set_timestamp,
                    args=(prev_ts,),
                    kwargs={"stop_playback": False},
                )
            with btn_cols[2]:
                toggle_label = "Dừng" if is_playing else "Phát"
                toggle_icon = ":material/pause:" if is_playing else ":material/play_arrow:"
                if st.button(
                    toggle_label,
                    icon=toggle_icon,
                    key="replay_toggle",
                    help="Tự động phát hoặc tạm dừng diễn biến tuyến",
                    type="primary" if not is_playing else "secondary",
                    width="stretch",
                ):
                    new_playing = not is_playing
                    st.session_state["tmc_is_playing"] = new_playing
                    if new_playing:
                        if int(st.session_state["tmc_current_ts"]) >= timestamps[-1] and not loop_enabled:
                            st.session_state["tmc_current_ts"] = timestamps[0]
                            st.session_state["replay_ts_slider"] = timestamps[0]
                        st.session_state["tmc_skip_next_advance"] = True
                    st.rerun()
                    return
            with btn_cols[3]:
                next_step_ts = step_timestamp(
                    timestamps, int(st.session_state["tmc_current_ts"]), 1, wrap=loop_enabled
                )
                st.button(
                    "+30s",
                    icon=":material/skip_next:",
                    key="replay_next",
                    help="Tiến tới 1 chu kỳ cảm biến (+30s)",
                    width="stretch",
                    on_click=_set_timestamp,
                    args=(next_step_ts,),
                    kwargs={"stop_playback": False},
                )
            with btn_cols[4]:
                st.button(
                    "Sự cố",
                    icon=":material/warning:",
                    key="replay_jump_incident",
                    help="Nhảy thẳng tới thời điểm 30s trước khi xảy ra sự cố thật",
                    width="stretch",
                    on_click=_set_timestamp,
                    args=(incident_ts,),
                    kwargs={"stop_playback": False},
                )

        with speed_col:
            selected_speed = st.segmented_control(
                "Tốc độ phát",
                options=list(SPEED_PRESETS.keys()),
                default="2x",
                key="replay_speed",
                label_visibility="collapsed",
                width="stretch",
            )
            if selected_speed is not None and selected_speed != speed_label and is_playing:
                st.session_state["tmc_skip_next_advance"] = True
                st.rerun()
                return

        with status_col:
            st.checkbox("Lặp lại", value=False, key="replay_loop")
            pill_cls = "replay-status-playing" if is_playing else "replay-status-paused"
            cur_show = int(st.session_state["tmc_current_ts"])
            mode_txt = f"AUTO {speed_label}" if is_playing else "PAUSED"
            st.markdown(
                f'<div class="replay-status-pill {pill_cls}">'
                f"{mode_txt} &bull; {cur_show // 60:02d}:{cur_show % 60:02d}"
                f"</div>",
                unsafe_allow_html=True,
            )

        selected_ts = int(
            st.select_slider(
                "Mốc thời gian giám sát (giây)",
                options=timestamps,
                key="replay_ts_slider",
                on_change=_on_slider_change,
                format_func=lambda t: f"t = {t}s ({t // 60:02d}:{t % 60:02d})",
            )
        )
        st.session_state["tmc_current_ts"] = selected_ts

    # Live KPI metrics (strictly 4 metrics in Tab 1)
    snap_df = scn_sensor[scn_sensor["timestamp"] == selected_ts].copy()
    pred_snap = scn_pred[scn_pred["timestamp"] == selected_ts].copy()
    active_alarms_df = pred_snap[pred_snap["pred_incident"] == 1]
    active_alarm_pairs = active_alarms_df["pair_id"].astype(str).tolist()

    valid_speed = snap_df.dropna(subset=["speed_kmh"]) if not snap_df.empty else snap_df
    valid_occ = snap_df.dropna(subset=["occupancy_pct"]) if not snap_df.empty else snap_df

    if snap_df.empty or valid_speed.empty or valid_occ.empty:
        st.info(f"Không có dữ liệu cảm biến hợp lệ tại mốc thời gian t = {selected_ts}s.")
    else:
        mean_speed = float(valid_speed["speed_kmh"].mean())
        min_spd_row = valid_speed.loc[valid_speed["speed_kmh"].idxmin()]
        min_speed = float(min_spd_row["speed_kmh"])
        min_speed_station = str(min_spd_row["station_id"])

        max_occ_row = valid_occ.loc[valid_occ["occupancy_pct"].idxmax()]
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
            alarm_text = ", ".join(active_alarm_pairs) if active_alarm_pairs else "Thông thoáng"
            st.metric(
                label="Báo động sự cố xác nhận",
                value=f"{len(active_alarm_pairs)} / {len(STATION_PAIRS)} cặp",
                delta=alarm_text,
                delta_color="off",
            )

    st.subheader("Biển báo tốc độ biến thiên VSL trên 11 giá long môn (S00 → S10)")
    gantry_speeds = compute_gantry_speeds_at_timestamp(
        scn_sensor,
        scn_pred,
        selected_ts,
        timeline=timeline,
    )
    st.markdown(render_gantry_html(gantry_speeds), unsafe_allow_html=True)

    if not snap_df.empty and not valid_speed.empty and not valid_occ.empty:
        corridor_fig = build_corridor_profile_figure(snap_df, active_alarm_pairs, theme="dark")
        st.plotly_chart(corridor_fig, width="stretch")

    # ---- Space-Time Heatmap (1B) ----
    st.subheader("Bản đồ Không–Thời gian (Space-Time Heatmap) & Đối chiếu MTTD")
    hm_col1, hm_col2 = st.columns([1.0, 1.0])
    with hm_col1:
        hm_metric = st.segmented_control(
            "Biến hiển thị",
            options=["speed_kmh", "occupancy_pct"],
            default="speed_kmh",
            format_func=lambda m: "Tốc độ (km/h)" if m == "speed_kmh" else "Chiếm dụng (%)",
            key="spacetime_metric",
        )
        if hm_metric is None:
            hm_metric = "speed_kmh"
    with hm_col2:
        compare_choices = ["none"] + [m for m in MODEL_ORDER if m in predictions and m != selected_model]
        default_cmp = (
            "mlp"
            if selected_model == "cal_8" and "mlp" in compare_choices
            else ("cal_8" if selected_model == "mlp" and "cal_8" in compare_choices else "none")
        )
        compare_model = st.selectbox(
            "Mô hình đối chứng trên bản đồ",
            options=compare_choices,
            index=compare_choices.index(default_cmp),
            format_func=lambda m: "Không đối chứng" if m == "none" else MODEL_LABELS.get(m, m),
            key="spacetime_compare_model",
        )

    compare_pred: pd.DataFrame | None = None
    compare_label: str | None = None
    if compare_model != "none" and compare_model in predictions:
        comp_all = predictions[compare_model]
        compare_pred = comp_all[comp_all["scenario_id"].astype(str) == selected_scenario]
        compare_label = MODEL_LABELS.get(compare_model, compare_model)

    primary_label = MODEL_LABELS.get(selected_model, selected_model)
    det_summary = summarize_scenario_detections(scn_gt, scn_pred, compare_pred=compare_pred)
    st.markdown(
        render_mttd_summary_html(det_summary, primary_label, compare_label),
        unsafe_allow_html=True,
    )

    spacetime_fig = build_space_time_heatmap_figure(
        scn_sensor,
        scn_gt,
        scn_pred,
        metric=hm_metric,
        current_ts=selected_ts,
        compare_pred=compare_pred,
        model_label=primary_label,
        compare_label=compare_label,
        theme="dark",
    )
    st.plotly_chart(spacetime_fig, width="stretch")

    # ---- Parallel 2-Model Comparison & TMC Alarm Console (2E) ----
    st.subheader("So Sánh Song Song 2 Mô Hình & Nhật Ký Cảnh Báo TMC")
    if compare_pred is not None and compare_label is not None:
        tl_df = build_parallel_model_comparison_timeline(
            scn_gt, scn_pred, compare_pred, label_a=primary_label, label_b=compare_label
        )
        cur_rows = tl_df[tl_df["timestamp"] == selected_ts]
        if not cur_rows.empty:
            st.markdown(
                render_parallel_compare_cards_html(cur_rows.iloc[0].to_dict(), primary_label, compare_label),
                unsafe_allow_html=True,
            )
        parallel_fig = build_parallel_model_timeline_figure(
            scn_gt,
            scn_pred,
            compare_pred,
            label_a=primary_label,
            label_b=compare_label,
            current_ts=selected_ts,
            theme="dark",
        )
        st.plotly_chart(parallel_fig, width="stretch")

    alarm_df = get_cached_alarm_event_log(scn_sensor, scn_gt, scn_pred, primary_label)
    log_col1, log_col2 = st.columns([1.0, 1.3])
    with log_col1:
        log_scope = st.segmented_control(
            "Phạm vi nhật ký",
            options=["upto_now", "full"],
            default="upto_now",
            format_func=lambda v: "Tới mốc t hiện tại" if v == "upto_now" else "Toàn kịch bản",
            key="alarm_console_scope",
        )
        if log_scope is None:
            log_scope = "upto_now"
    with log_col2:
        sev_filter = st.multiselect(
            "Lọc mức độ cảnh báo",
            options=["CRITICAL", "WARNING", "INFO", "RESOLVED"],
            default=["CRITICAL", "WARNING", "INFO", "RESOLVED"],
            key="alarm_console_severity",
        )

    filtered_log = alarm_df.copy()
    if log_scope == "upto_now" and not filtered_log.empty:
        filtered_log = filtered_log[filtered_log["timestamp"] <= selected_ts]
    if not filtered_log.empty:
        filtered_log = filtered_log[filtered_log["severity"].isin(sev_filter)]

    st.markdown(
        render_alarm_console_html(filtered_log, current_ts=selected_ts, max_rows=35),
        unsafe_allow_html=True,
    )
    st.download_button(
        label="⬇️ Tải nhật ký cảnh báo (tmc_alarm_log.csv)",
        data=alarm_df.to_csv(index=False).encode("utf-8"),
        file_name=f"tmc_alarm_log_{selected_scenario}_{selected_model}.csv",
        mime="text/csv",
        key="dl_tmc_alarm_log",
    )

    # ---- Phase 4B: Highway Fundamental Diagram (q-o & v-q) ----
    st.subheader("Biểu Đồ Cơ Bản Dòng Xe (Fundamental Diagram: q–o & v–q)")
    fd_stats = get_cached_fundamental_diagram(scn_sensor)
    st.markdown(render_fd_summary_html(fd_stats), unsafe_allow_html=True)
    st.plotly_chart(build_fundamental_diagram_figure(scn_sensor, fd_stats, theme="dark"), width="stretch")


@st.fragment
def _replay_fragment_paused(**kwargs) -> None:
    _render_corridor_live_body(**kwargs, auto_advance=False)


@st.fragment(run_every=SPEED_PRESETS["1x"])
def _replay_fragment_1x(**kwargs) -> None:
    _render_corridor_live_body(**kwargs, auto_advance=True)


@st.fragment(run_every=SPEED_PRESETS["2x"])
def _replay_fragment_2x(**kwargs) -> None:
    _render_corridor_live_body(**kwargs, auto_advance=True)


@st.fragment(run_every=SPEED_PRESETS["4x"])
def _replay_fragment_4x(**kwargs) -> None:
    _render_corridor_live_body(**kwargs, auto_advance=True)


def render_corridor_tab(
    *,
    scn_sensor: pd.DataFrame,
    scn_gt: pd.DataFrame,
    scn_pred: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    selected_scenario: str,
    selected_model: str,
) -> None:
    """Initialize replay state per scenario and dispatch to paused or timed fragment."""
    timestamps = sorted(int(t) for t in scn_sensor["timestamp"].unique().tolist())
    if not timestamps:
        st.info("Kịch bản hiện tại chưa có dữ liệu cảm biến.")
        return

    if st.session_state.get("tmc_active_scenario") != selected_scenario:
        default_ts = resolve_default_timestamp(timestamps, scn_gt)
        st.session_state["tmc_active_scenario"] = selected_scenario
        st.session_state["tmc_current_ts"] = default_ts
        st.session_state["replay_ts_slider"] = default_ts
        st.session_state["tmc_is_playing"] = False
        st.session_state["tmc_skip_next_advance"] = False

    jump_ts = st.session_state.pop("tv5_jump_timestamp", None)
    if jump_ts is not None:
        snapped = min(timestamps, key=lambda t: abs(t - int(jump_ts)))
        st.session_state["tmc_current_ts"] = snapped
        st.session_state["replay_ts_slider"] = snapped
        st.session_state["tmc_is_playing"] = False
        st.session_state["tmc_skip_next_advance"] = True

    jump_banner = str(st.session_state.get("tv5_jump_banner", "")).strip()
    if jump_banner:
        b_col, c_col = st.columns([5.0, 1.0])
        with b_col:
            st.info(f"🔎 Đang xem lại ca lỗi từ Tab 2: {jump_banner}")
        with c_col:
            if st.button("Đóng", key="clear_jump_banner_btn"):
                st.session_state.pop("tv5_jump_banner", None)
                st.rerun()

    st.session_state.setdefault("tmc_is_playing", False)
    st.session_state.setdefault("tmc_skip_next_advance", False)

    timeline = get_cached_gantry_timeline(scn_sensor, scn_pred)

    payload = {
        "scn_sensor": scn_sensor,
        "scn_gt": scn_gt,
        "scn_pred": scn_pred,
        "predictions": predictions,
        "selected_scenario": selected_scenario,
        "selected_model": selected_model,
        "timestamps": timestamps,
        "timeline": timeline,
    }

    if not st.session_state.get("tmc_is_playing", False):
        _replay_fragment_paused(**payload)
        return

    speed_label = str(st.session_state.get("replay_speed", "2x"))
    if speed_label == "1x":
        _replay_fragment_1x(**payload)
    elif speed_label == "4x":
        _replay_fragment_4x(**payload)
    else:
        _replay_fragment_2x(**payload)
