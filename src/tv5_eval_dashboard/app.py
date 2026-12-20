"""TMC Streamlit Control Room Dashboard entrypoint for Vietnam Expressway AID & VSL (TV 5B)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Re-exported helper aliases for backwards compatibility with existing tests & scripts.
from src.tv5_eval_dashboard.charts import (
    build_confusion_matrix_figure as _build_confusion_matrix_figure,
    build_corridor_profile_figure as _build_corridor_profile_figure,
    build_feature_importance_figure as _build_feature_importance_figure,
    build_fundamental_diagram_figure as _build_fundamental_diagram_figure,
    build_mttd_distribution_figure as _build_mttd_distribution_figure,
    build_parallel_model_timeline_figure as _build_parallel_model_timeline_figure,
    build_pr_figure as _build_pr_figure,
    build_reliability_diagram_figure as _build_reliability_diagram_figure,
    build_roc_figure as _build_roc_figure,
    build_segmented_bar_figure as _build_segmented_bar_figure,
    build_sim_to_real_timeline_figure as _build_sim_to_real_timeline_figure,
    build_space_time_heatmap_figure as _build_space_time_heatmap_figure,
    build_traffic_shift_figure as _build_traffic_shift_figure,
    build_vsl_delay_figure as _build_vsl_delay_figure,
    build_vsl_safety_smoothness_figure as _build_vsl_safety_smoothness_figure,
    build_vsl_station_impact_figure as _build_vsl_station_impact_figure,
)
from src.tv5_eval_dashboard.data_loader import (
    build_demo_sim_to_real_bundle as _build_demo_sim_to_real_bundle,
    build_segmented_dataframe as _build_segmented_dataframe,
    build_sim_to_real_detail_table as _build_sim_to_real_detail_table,
    clear_data_loader_caches,
    compute_gantry_speeds_at_timestamp as _compute_gantry_speeds_at_timestamp,
    filter_sim_to_real_clip as _filter_sim_to_real_clip,
    find_corrupt_or_nonempty_required_files,
    find_unreadable_csv_files,
    get_cached_data_health,
    load_datasets as _load_datasets,
    load_sim_to_real_bundle as _load_sim_to_real_bundle,
    resolve_data_dirs as _resolve_data_dirs,
)
from src.tv5_eval_dashboard.manifest import load_experiment_manifest
from src.tv5_eval_dashboard.run_history import (
    diff_run_snapshots,
    list_run_snapshots,
    load_run_snapshot,
    resolve_history_dir,
    save_run_snapshot,
)
from src.tv5_eval_dashboard.tabs import (
    render_benchmark_tab,
    render_corridor_tab,
    render_sim2real_tab,
    render_vsl_tab,
)
from src.tv5_eval_dashboard.theme import (
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_ORDER,
    PRESENTATION_CSS,
    TMC_CSS,
    format_reduction_delta as _format_reduction_delta,
    render_advisory_vsl_cards_html as _render_advisory_vsl_cards_html,
    render_data_health_badge_html,
    render_gantry_html as _render_gantry_html,
)


def _should_auto_bootstrap_demo() -> bool:
    """Return True when live demo hosting requests automatic dataset generation."""
    return os.environ.get("ITS_AUTO_BOOTSTRAP_DEMO", "").strip().lower() in {"1", "true", "yes"}


def _bootstrap_demo_artifacts(processed_dir: Path, output_dir: Path) -> None:
    """Generate mock datasets, 5 AID predictions, evaluations, and experiment manifest."""
    from scripts.run_full_evaluation import run_full_evaluation
    from scripts.run_pipeline_demo import main as run_pipeline_demo

    run_pipeline_demo(processed_dir=processed_dir, output_dir=output_dir)
    run_full_evaluation(
        processed_dir=processed_dir,
        output_dir=output_dir,
        strict_all_models=True,
    )
    clear_data_loader_caches()


def _render_tech_lead_tools(output_dir: Path) -> None:
    """Render compact CSV Contract Sandbox and Multi-Run Diff inside a collapsed sidebar expander."""
    import pandas as pd

    from src.common.schemas import (
        validate_ground_truth,
        validate_predictions,
        validate_sensor_data,
        validate_vsl_comparison,
    )

    st.caption("**1. Kiểm định nhanh CSV theo Data Contract**")
    schema_key = st.selectbox(
        "Loại bảng dữ liệu",
        options=["sensor_data", "ground_truth", "predictions", "vsl_comparison"],
        key="tl_csv_schema",
    )
    uploaded_csv = st.file_uploader(
        "Tải CSV cần kiểm tra",
        type=["csv"],
        key="tl_csv_uploader",
    )
    validators = {
        "sensor_data": validate_sensor_data,
        "ground_truth": validate_ground_truth,
        "predictions": validate_predictions,
        "vsl_comparison": validate_vsl_comparison,
    }
    if uploaded_csv is not None:
        try:
            df = pd.read_csv(uploaded_csv)
            validators[schema_key](df)
            st.success(f"PASS `{schema_key}` ({len(df):,} dòng).")
        except (
            ValueError,
            KeyError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
        ) as exc:
            st.error(f"FAIL `{schema_key}`: {exc}")

    st.divider()
    st.caption("**2. So sánh 2 phiên đánh giá (Run History Diff)**")
    snap_label = st.text_input("Nhãn phiên lưu", value="baseline", key="tl_snap_label")
    if st.button("💾 Lưu snapshot hiện tại", key="tl_save_snap_btn"):
        try:
            snap_path = save_run_snapshot(output_dir, label=snap_label)
            st.success(f"Đã lưu `{snap_path.name}`")
        except FileNotFoundError as exc:
            st.warning(str(exc))

    history_dir = resolve_history_dir(output_dir)
    snapshots = list_run_snapshots(history_dir)
    if len(snapshots) >= 2:
        snap_ids = [str(s["snapshot_id"]) for s in snapshots]
        snap_map = {str(s["snapshot_id"]): Path(s["path"]) for s in snapshots}
        base_id = st.selectbox("Bản gốc (Base)", options=snap_ids, index=1, key="tl_diff_base")
        target_id = st.selectbox("Bản mới (Target)", options=snap_ids, index=0, key="tl_diff_target")
        if base_id != target_id:
            diff_res = diff_run_snapshots(
                load_run_snapshot(snap_map[base_id]),
                load_run_snapshot(snap_map[target_id]),
            )
            models_diff = diff_res["models_diff"]
            if not models_diff.empty:
                compact = models_diff[
                    ["model_name", "DR_pct_delta", "FAR_pct_delta", "MTTD_s_delta", "PI_delta"]
                ].copy()
                st.dataframe(compact, width="stretch", hide_index=True)
    else:
        st.caption(f"Hiện có {len(snapshots)} snapshot. Lưu ít nhất 2 bản để xem chênh lệch.")


def main() -> None:
    """Render the modular 4-tab ITS TMC Control Room Streamlit dashboard."""
    st.set_page_config(
        page_title="TMC Control Room — AID (Cal #8 vs MLP) & VSL: SUMO → Video",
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
                CORRIDOR: 5.0 KM (3 MAIN + 1 EMERGENCY) &bull;
                CALIFORNIA #8 VS. MLP &bull; VSL: 100 → 80 → 60 KM/H &bull; SIM-TO-REAL CCTV
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    processed_dir, output_dir = _resolve_data_dirs()
    loaded = _load_datasets(processed_dir, output_dir)
    if loaded is None:
        nonempty_files = find_corrupt_or_nonempty_required_files(processed_dir, output_dir)
        if nonempty_files:
            unreadable_files = find_unreadable_csv_files(nonempty_files)
            flagged_files = unreadable_files if unreadable_files else nonempty_files
            file_list = ", ".join(p.name for p in flagged_files)
            if unreadable_files:
                st.error(
                    "Không thể đọc hoặc phân tích cú pháp tệp CSV hiện có: "
                    f"`{file_list}` trong `{processed_dir}` / `{output_dir}`. "
                    "Hệ thống dừng khởi tạo demo để tránh ghi đè dữ liệu gốc."
                )
            else:
                st.error(
                    "Dữ liệu hiện có chưa đầy đủ (đã tồn tại tệp khác rỗng: "
                    f"`{file_list}`) trong `{processed_dir}` / `{output_dir}`. "
                    "Vui lòng chạy lại pipeline đánh giá hoặc kiểm tra các tệp còn thiếu; "
                    "hệ thống không tự động ghi đè dữ liệu hiện có."
                )
            st.stop()
            return
        if _should_auto_bootstrap_demo():
            with st.spinner("Đang khởi tạo dữ liệu mẫu & đánh giá hệ thống lần đầu..."):
                _bootstrap_demo_artifacts(processed_dir, output_dir)
            loaded = _load_datasets(processed_dir, output_dir)
        if loaded is None:
            st.warning(
                "Chưa tìm thấy dữ liệu mô phỏng và kết quả phân tích trong "
                f"`{processed_dir}` / `{output_dir}`. "
                "Vui lòng chạy lệnh `python scripts/run_pipeline_demo.py` trước khi mở bảng điều khiển."
            )
            if st.button(
                "🚀 Khởi tạo nhanh Dữ liệu Demo (1-Click)",
                key="bootstrap_demo_btn",
                type="primary",
            ):
                with st.spinner("Đang sinh dữ liệu demo & chạy đánh giá 5 mô hình AID..."):
                    _bootstrap_demo_artifacts(processed_dir, output_dir)
                st.rerun()
            st.stop()
            return

    sensor_df, gt_df, vsl_df, summary_df, predictions = loaded

    st.sidebar.header("🎛️ Bộ Điều Khiển TMC")
    scenarios = sorted(sensor_df["scenario_id"].astype(str).unique().tolist())
    default_scn_idx = scenarios.index("vn_bad_high_acc2") if "vn_bad_high_acc2" in scenarios else 0
    available_models = [m for m in MODEL_ORDER if m in predictions]
    default_model_idx = available_models.index("cal_8") if "cal_8" in available_models else 0

    # Apply cross-tab Failure Case Inspector jump BEFORE rendering keyed sidebar selectboxes.
    pending_jump = st.session_state.pop("tv5_pending_jump", None)
    if isinstance(pending_jump, dict):
        jump_scn = str(pending_jump.get("scenario_id", ""))
        jump_model = str(pending_jump.get("model_name", ""))
        if jump_scn in scenarios:
            st.session_state["tv5_selected_scenario"] = jump_scn
        if jump_model in available_models:
            st.session_state["tv5_selected_model"] = jump_model
        if "timestamp" in pending_jump:
            st.session_state["tv5_jump_timestamp"] = int(pending_jump["timestamp"])
        st.session_state["tv5_jump_banner"] = str(pending_jump.get("banner", ""))
        st.session_state["tmc_is_playing"] = False

    if st.session_state.get("tv5_selected_scenario") not in scenarios:
        st.session_state["tv5_selected_scenario"] = scenarios[default_scn_idx]
    if st.session_state.get("tv5_selected_model") not in available_models:
        st.session_state["tv5_selected_model"] = available_models[default_model_idx]

    selected_scenario = st.sidebar.selectbox(
        "Kịch bản cao tốc",
        options=scenarios,
        key="tv5_selected_scenario",
    )

    selected_model = st.sidebar.selectbox(
        "Thuật toán AID hiển thị",
        options=available_models,
        format_func=lambda m: MODEL_LABELS.get(m, m),
        key="tv5_selected_model",
    )

    st.sidebar.divider()
    health = get_cached_data_health(
        processed_dir=processed_dir,
        output_dir=output_dir,
        sensor_df=sensor_df,
        gt_df=gt_df,
        vsl_df=vsl_df,
        predictions=predictions,
    )
    st.sidebar.markdown(render_data_health_badge_html(health), unsafe_allow_html=True)
    with st.sidebar.expander("📋 Chi tiết Data Health & Manifest", expanded=False):
        st.caption(f"**Nguồn:** {health['source_label']}")
        st.caption(f"{health['source_reason']}")
        for tbl_name, status in health["table_status"].items():
            icon = "✅" if status == "PASS" else "❌"
            st.caption(f"{icon} `{tbl_name}`: {status}")

        if health["manifest_present"]:
            cfg_sha = str(health.get("manifest_config_sha") or "—")
            st.caption(f"**Git commit:** `{health.get('manifest_git_sha') or 'unknown'}`")
            st.caption(f"**Config SHA-256:** `{cfg_sha[:12]}`")
            st.caption(f"**Generated:** `{health.get('manifest_generated_at') or '—'}`")
            manifest_data = load_experiment_manifest(output_dir)
            if manifest_data is not None:
                st.download_button(
                    label="⬇️ Tải experiment_manifest.json",
                    data=json.dumps(manifest_data, indent=2, ensure_ascii=False).encode("utf-8"),
                    file_name="experiment_manifest.json",
                    mime="application/json",
                    key="dl_experiment_manifest",
                )
        else:
            st.caption("Chạy `python scripts/run_full_evaluation.py --strict-all-models` để tạo manifest.")

    presentation_mode = st.sidebar.toggle(
        "🖥️ Chế độ Trình chiếu (Presentation Mode)",
        value=False,
        key="tv5_presentation_mode",
    )
    if presentation_mode:
        st.markdown(PRESENTATION_CSS, unsafe_allow_html=True)

    with st.sidebar.expander("🛠️ Công cụ Tech Lead (CSV & Run Diff)", expanded=False):
        _render_tech_lead_tools(output_dir)

    st.sidebar.caption(f"Thư mục: `{processed_dir.name}/` & `{output_dir.name}/`")

    scn_sensor = sensor_df[sensor_df["scenario_id"].astype(str) == selected_scenario]
    scn_gt = gt_df[gt_df["scenario_id"].astype(str) == selected_scenario]
    scn_pred = predictions[selected_model]
    scn_pred = scn_pred[scn_pred["scenario_id"].astype(str) == selected_scenario]

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🗺️ Bản Đồ Cao Tốc 5 km & VSL",
            "📊 Benchmark AID (California vs MLP)",
            "🚦 Hiệu Quả Điều Tiết VSL",
            "📹 Kiểm Chứng Video Thực Tế (Sim-to-Real)",
        ]
    )

    with tab1:
        render_corridor_tab(
            scn_sensor=scn_sensor,
            scn_gt=scn_gt,
            scn_pred=scn_pred,
            predictions=predictions,
            selected_scenario=selected_scenario,
            selected_model=selected_model,
        )

    with tab2:
        render_benchmark_tab(
            sensor_df=sensor_df,
            gt_df=gt_df,
            summary_df=summary_df,
            predictions=predictions,
            selected_model=selected_model,
        )

    with tab3:
        render_vsl_tab(vsl_df=vsl_df)

    with tab4:
        render_sim2real_tab(
            processed_dir=processed_dir,
            output_dir=output_dir,
            sensor_df=sensor_df,
        )


if __name__ == "__main__":
    main()
