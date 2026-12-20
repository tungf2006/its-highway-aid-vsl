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
    build_mttd_distribution_figure as _build_mttd_distribution_figure,
    build_parallel_model_timeline_figure as _build_parallel_model_timeline_figure,
    build_pr_figure as _build_pr_figure,
    build_roc_figure as _build_roc_figure,
    build_segmented_bar_figure as _build_segmented_bar_figure,
    build_sim_to_real_timeline_figure as _build_sim_to_real_timeline_figure,
    build_space_time_heatmap_figure as _build_space_time_heatmap_figure,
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
    selected_scenario = st.sidebar.selectbox(
        "Kịch bản cao tốc",
        options=scenarios,
        index=default_scn_idx,
    )

    available_models = [m for m in MODEL_ORDER if m in predictions]
    default_model_idx = available_models.index("cal_8") if "cal_8" in available_models else 0
    selected_model = st.sidebar.selectbox(
        "Thuật toán AID hiển thị",
        options=available_models,
        index=default_model_idx,
        format_func=lambda m: MODEL_LABELS.get(m, m),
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
        render_sim2real_tab(processed_dir=processed_dir, output_dir=output_dir)


if __name__ == "__main__":
    main()
