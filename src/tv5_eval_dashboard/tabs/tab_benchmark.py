"""Tab 2: AID benchmark, PR-AUC, MTTD distribution, stats (CI/McNemar), What-If Lab & XAI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.common.config import load_config
from src.tv5_eval_dashboard.charts import (
    build_confusion_matrix_figure,
    build_feature_importance_figure,
    build_mttd_distribution_figure,
    build_pr_figure,
    build_reliability_diagram_figure,
    build_roc_figure,
    build_segmented_bar_figure,
    build_traffic_shift_figure,
)
from src.tv5_eval_dashboard.data_loader import (
    get_cached_bootstrap_summary,
    get_cached_calibration_bundle,
    get_cached_california_what_if,
    get_cached_failure_analysis,
    get_cached_feature_importance,
    get_cached_mcnemar_matrix,
    get_cached_ml_threshold_what_if,
    get_cached_segmented_dataframe,
    get_cached_threshold_optimization,
    get_cached_traffic_shift,
)
from src.tv5_eval_dashboard.metrics import (
    compute_aid_metrics,
    compute_confusion_matrix,
    compute_mcnemar_test,
    compute_pr_data,
)
from src.tv5_eval_dashboard.theme import (
    MODEL_LABELS,
    MODEL_ORDER,
    render_stat_verdict_card_html,
    render_what_if_delta_cards_html,
)


def _fmt_ci(point: float | None, low: float | None, high: float | None, fmt: str = ".2f") -> str:
    if point is None or pd.isna(point):
        return "—"
    if low is None or high is None or pd.isna(low) or pd.isna(high):
        return f"{float(point):{fmt}}"
    return f"{float(point):{fmt}} [{float(low):{fmt}}, {float(high):{fmt}}]"


def render_benchmark_tab(
    *,
    sensor_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    selected_model: str,
) -> None:
    """Render Tab 2 AID benchmark, Tier 2 statistical rigor, What-If Lab & XAI."""
    st.subheader("Bảng so sánh chỉ số hiệu năng AID (xếp hạng theo PI tăng dần)")
    display_df = summary_df.copy()
    if "PR_AUC" not in display_df.columns:
        pr_map: dict[str, float | None] = {}
        for m_name, p_df in predictions.items():
            try:
                _r, _p, ap_val, _prev = compute_pr_data(gt_df, p_df)
                pr_map[m_name] = ap_val
            except ValueError:
                pr_map[m_name] = None
        display_df["PR_AUC"] = display_df["model_name"].astype(str).map(pr_map)

    display_df["Thuật toán"] = display_df["model_name"].map(lambda m: MODEL_LABELS.get(str(m), str(m)))
    bench_cols = [
        "Thuật toán",
        "model_name",
        "TP",
        "FP",
        "TN",
        "FN",
        "DR_pct",
        "FAR_pct",
        "MTTD_s",
        "PI",
        "ROC_AUC",
        "PR_AUC",
        "wave_false_alarms",
    ]
    display_df = display_df[[c for c in bench_cols if c in display_df.columns]].rename(
        columns={
            "model_name": "Mã mô hình",
            "DR_pct": "DR (%)",
            "FAR_pct": "FAR (%)",
            "MTTD_s": "MTTD (s)",
            "ROC_AUC": "ROC-AUC",
            "PR_AUC": "PR-AUC",
            "wave_false_alarms": "Báo giả sóng nén",
        }
    )
    st.dataframe(display_df, width="stretch", hide_index=True)

    roc_col, cm_col = st.columns([1.35, 1.0])
    with roc_col:
        roc_fig = build_roc_figure(gt_df, predictions, theme="dark")
        st.plotly_chart(roc_fig, width="stretch")
    with cm_col:
        selected_cm = compute_confusion_matrix(gt_df, predictions[selected_model])
        cm_fig = build_confusion_matrix_figure(
            selected_cm, MODEL_LABELS.get(selected_model, selected_model), theme="dark"
        )
        st.plotly_chart(cm_fig, width="stretch")

    # ---- 2B: PR-AUC & MTTD Distribution ----
    st.subheader("Precision–Recall (PR-AUC) & Phân bố thời gian phát hiện (MTTD)")
    pr_col, mttd_col = st.columns([1.15, 1.1])
    with pr_col:
        pr_fig = build_pr_figure(gt_df, predictions, theme="dark")
        st.plotly_chart(pr_fig, width="stretch")
    with mttd_col:
        mttd_group = st.segmented_control(
            "Nhóm phân bố MTTD",
            options=["incident_type", "scenario_group"],
            default="incident_type",
            format_func=lambda k: "Loại sự cố (1 làn vs 2 làn)" if k == "incident_type" else "Hành vi VN",
            key="tab2_mttd_group",
        )
        if mttd_group is None:
            mttd_group = "incident_type"
        mttd_fig = build_mttd_distribution_figure(gt_df, predictions, group_by=mttd_group, theme="dark")
        st.plotly_chart(mttd_fig, width="stretch")

    # ---- 2A: Statistical Rigor (Bootstrap 95% CI & McNemar's Test) ----
    st.subheader("Kiểm định thống kê (Bootstrap 95% CI & McNemar's Test)")
    ci_raw_df = get_cached_bootstrap_summary(gt_df, predictions, n_bootstrap=300)
    if not ci_raw_df.empty:
        ci_view = pd.DataFrame(
            {
                "Thuật toán": ci_raw_df["model_name"].map(lambda m: MODEL_LABELS.get(str(m), str(m))),
                "DR (%) [95% CI]": [
                    _fmt_ci(r.DR_point, r.DR_ci_low, r.DR_ci_high, ".2f")
                    for r in ci_raw_df.itertuples(index=False)
                ],
                "FAR (%) [95% CI]": [
                    _fmt_ci(r.FAR_point, r.FAR_ci_low, r.FAR_ci_high, ".2f")
                    for r in ci_raw_df.itertuples(index=False)
                ],
                "MTTD (s) [95% CI]": [
                    _fmt_ci(r.MTTD_point, r.MTTD_ci_low, r.MTTD_ci_high, ".1f")
                    for r in ci_raw_df.itertuples(index=False)
                ],
                "PI [95% CI]": [
                    _fmt_ci(r.PI_point, r.PI_ci_low, r.PI_ci_high, ".4f")
                    for r in ci_raw_df.itertuples(index=False)
                ],
            }
        )
        st.dataframe(ci_view, width="stretch", hide_index=True)

    avail_models = [m for m in MODEL_ORDER if m in predictions]
    mc_matrix = get_cached_mcnemar_matrix(gt_df, predictions)
    if len(avail_models) >= 2:
        mc_c1, mc_c2 = st.columns(2)
        default_a = avail_models.index("cal_8") if "cal_8" in avail_models else 0
        default_b = avail_models.index("mlp") if "mlp" in avail_models else min(1, len(avail_models) - 1)
        with mc_c1:
            model_a = st.selectbox(
                "Mô hình A (McNemar)",
                options=avail_models,
                index=default_a,
                format_func=lambda m: MODEL_LABELS.get(m, m),
                key="mcnemar_model_a",
            )
        with mc_c2:
            model_b = st.selectbox(
                "Mô hình B (McNemar)",
                options=avail_models,
                index=default_b,
                format_func=lambda m: MODEL_LABELS.get(m, m),
                key="mcnemar_model_b",
            )
        if model_a != model_b:
            mc_res = compute_mcnemar_test(gt_df, predictions[model_a], predictions[model_b])
            st.markdown(
                render_stat_verdict_card_html(
                    mc_res,
                    MODEL_LABELS.get(model_a, model_a),
                    MODEL_LABELS.get(model_b, model_b),
                ),
                unsafe_allow_html=True,
            )
        else:
            st.info("Vui lòng chọn 2 mô hình khác nhau để chạy kiểm định cặp McNemar.")

        with st.expander("Xem bảng kiểm định cặp McNemar toàn bộ mô hình"):
            st.dataframe(mc_matrix, width="stretch", hide_index=True)

    # ---- 2C: Interactive What-If Lab ----
    with st.expander(
        "🧪 Phòng Thí Nghiệm What-If — Tinh Chỉnh Ngưỡng Trực Tiếp (Cal #8 / RF / MLP)",
        expanded=False,
    ):
        cfg_cal = load_config()["california"]
        wi_model = st.selectbox(
            "Chọn mô hình để thử nghiệm ngưỡng",
            options=avail_models,
            index=avail_models.index("cal_8") if "cal_8" in avail_models else 0,
            format_func=lambda m: MODEL_LABELS.get(m, m),
            key="what_if_model",
        )
        baseline_metrics = compute_aid_metrics(gt_df, predictions[wi_model])

        if wi_model in {"cal_orig", "cal_7", "cal_8"}:
            cfg_key = "original" if wi_model == "cal_orig" else ("algo7" if wi_model == "cal_7" else "algo8")
            c_def = cfg_cal[cfg_key]
            wc1, wc2, wc3, wc4 = st.columns(4)
            with wc1:
                t1_val = st.slider(
                    "Ngưỡng T1 (OCCDF %)",
                    min_value=2.0,
                    max_value=25.0,
                    value=float(c_def["T1"]),
                    step=0.5,
                    key=f"wi_t1_{wi_model}",
                )
            with wc2:
                t2_val = st.slider(
                    "Ngưỡng T2 (OCCRDF)",
                    min_value=0.05,
                    max_value=0.80,
                    value=float(c_def["T2"]),
                    step=0.05,
                    key=f"wi_t2_{wi_model}",
                )
            with wc3:
                if wi_model == "cal_orig":
                    t3_val = st.slider(
                        "Ngưỡng T3 (DOCCTD)",
                        min_value=-0.20,
                        max_value=0.60,
                        value=float(c_def["T3"]),
                        step=0.05,
                        key=f"wi_t3_{wi_model}",
                    )
                else:
                    t3_val = st.slider(
                        "Ngưỡng T3 (Occ hạ lưu %)",
                        min_value=10.0,
                        max_value=50.0,
                        value=float(c_def["T3"]),
                        step=1.0,
                        key=f"wi_t3_{wi_model}",
                    )
            with wc4:
                p_val = (
                    1
                    if wi_model == "cal_orig"
                    else st.slider(
                        "Bước bền bỉ (Persistence)",
                        min_value=1,
                        max_value=5,
                        value=int(c_def.get("persistence_steps", 2)),
                        step=1,
                        key=f"wi_p_{wi_model}",
                    )
                )
            wi_res = get_cached_california_what_if(
                sensor_df, gt_df, wi_model, float(t1_val), float(t2_val), float(t3_val), int(p_val)
            )
        else:
            wc1, wc2 = st.columns(2)
            with wc1:
                prob_th = st.slider(
                    "Ngưỡng xác suất sự cố (p)",
                    min_value=0.05,
                    max_value=0.95,
                    value=0.50,
                    step=0.05,
                    key=f"wi_prob_{wi_model}",
                )
            with wc2:
                p_val = st.slider(
                    "Bước bền bỉ (Persistence)",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1,
                    key=f"wi_mlp_{wi_model}",
                )
            wi_res = get_cached_ml_threshold_what_if(gt_df, predictions[wi_model], float(prob_th), int(p_val))

        st.markdown(
            render_what_if_delta_cards_html(baseline_metrics, wi_res["metrics"]),
            unsafe_allow_html=True,
        )
        wi_left, wi_right = st.columns([1.0, 1.35])
        with wi_left:
            st.plotly_chart(
                build_confusion_matrix_figure(wi_res["cm"], wi_res["operating_point"]["label"], theme="dark"),
                width="stretch",
            )
        with wi_right:
            curve_kind = st.segmented_control(
                "Đường cong đối chiếu",
                options=["roc", "pr"],
                default="pr",
                format_func=lambda k: "ROC Curve" if k == "roc" else "Precision–Recall Curve",
                key="wi_curve_kind",
            )
            if curve_kind == "roc":
                wi_curve_fig = build_roc_figure(
                    gt_df, predictions, operating_point=wi_res["operating_point"], theme="dark"
                )
            else:
                wi_curve_fig = build_pr_figure(
                    gt_df, predictions, operating_point=wi_res["operating_point"], theme="dark"
                )
            st.plotly_chart(wi_curve_fig, width="stretch")

    # ---- 2D-XAI: Feature Importance ----
    st.subheader("XAI — Độ quan trọng đặc trưng & Giá trị dữ liệu làn khẩn cấp Việt Nam")
    xai_model = st.segmented_control(
        "Mô hình phân tích XAI",
        options=["rf", "mlp"],
        default="rf",
        format_func=lambda m: "Random Forest" if m == "rf" else "MLP Neural Net",
        key="tab2_xai_model",
    )
    if xai_model is None:
        xai_model = "rf"
    fi_df = get_cached_feature_importance(sensor_df, gt_df, model_type=xai_model)
    vn_row = fi_df[fi_df["is_vn_specific"]]
    if not vn_row.empty:
        vr = vn_row.iloc[0]
        st.info(
            f"Đặc trưng đặc thù Việt Nam **`emergency_lane_flow_vph` (`emg_flow_up`)** đạt "
            f"**Hạng #{int(vr['rank'])} / {len(fi_df)}**, đóng góp **{float(vr['importance_pct']):.1f}%** "
            f"vào hiệu năng phân loại sự cố ({MODEL_LABELS.get(xai_model, xai_model)})."
        )
    fi_fig = build_feature_importance_figure(
        fi_df, model_label=MODEL_LABELS.get(xai_model, xai_model), theme="dark"
    )
    st.plotly_chart(fi_fig, width="stretch")

    # ---- Segmented Analysis ----
    st.subheader("Phân tích phân tầng (Hành vi VN / Loại sự cố / Mức lưu lượng)")
    seg_df = get_cached_segmented_dataframe(gt_df, predictions, sensor_df=sensor_df)
    if not seg_df.empty:
        dim_labels = {
            "by_scenario_group": "Nhóm hành vi (vn_standard vs vn_bad)",
            "by_incident_type": "Loại sự cố (breakdown_1lane vs accident_2lanes)",
            "by_flow_level": "Mức lưu lượng (low / medium / high)",
        }
        metric_labels = {
            "FAR_pct": "FAR (%)",
            "PI": "Performance Index (PI)",
            "DR_pct": "DR (%)",
            "MTTD_s": "MTTD (s)",
            "wave_false_alarms": "Báo giả sóng nén",
        }
        sel_dim_col, sel_met_col = st.columns(2)
        with sel_dim_col:
            selected_dim = st.selectbox(
                "Chiều phân tích",
                options=list(dim_labels.keys()),
                format_func=lambda k: dim_labels[k],
                key="tab2_seg_dim",
            )
        with sel_met_col:
            selected_metric = st.selectbox(
                "Chỉ số so sánh",
                options=list(metric_labels.keys()),
                format_func=lambda k: metric_labels[k],
                key="tab2_seg_metric",
            )

        seg_fig = build_segmented_bar_figure(
            seg_df,
            selected_dim,
            selected_metric,
            metric_labels[selected_metric],
            theme="dark",
        )
        st.plotly_chart(seg_fig, width="stretch")

        seg_view = seg_df[seg_df["dimension"] == selected_dim].drop(columns=["dimension"]).copy()
        seg_view["Thuật toán"] = seg_view["model_name"].map(lambda m: MODEL_LABELS.get(str(m), str(m)))
        st.dataframe(seg_view, width="stretch", hide_index=True)

    dl1, dl2, dl3, dl4 = st.columns(4)
    with dl1:
        st.download_button(
            label="⬇️ metrics_summary.csv",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="metrics_summary.csv",
            mime="text/csv",
            key="dl_metrics_summary",
        )
    with dl2:
        st.download_button(
            label="⬇️ metrics_segmented.csv",
            data=seg_df.to_csv(index=False).encode("utf-8"),
            file_name="metrics_segmented.csv",
            mime="text/csv",
            key="dl_metrics_segmented",
        )
    with dl3:
        st.download_button(
            label="⬇️ bootstrap_ci_summary.csv",
            data=ci_raw_df.to_csv(index=False).encode("utf-8"),
            file_name="bootstrap_ci_summary.csv",
            mime="text/csv",
            key="dl_bootstrap_ci",
        )
    with dl4:
        st.download_button(
            label="⬇️ mcnemar_pairwise.csv",
            data=mc_matrix.to_csv(index=False).encode("utf-8"),
            file_name="mcnemar_pairwise.csv",
            mime="text/csv",
            key="dl_mcnemar_pairwise",
        )

    # ---- Phase 4B: Deep ITS Diagnostics (Expanders keep top-level tab count strictly == 4) ----
    st.subheader("Chẩn đoán nâng cao (Hiệu chỉnh, Dịch chuyển dòng xe & Phân tích lỗi)")

    with st.expander("📐 Hiệu chỉnh xác suất & Reliability Curve (ECE / MCE / Brier)", expanded=False):
        cal_bundle = get_cached_calibration_bundle(gt_df, predictions, n_bins=10)
        if cal_bundle:
            cal_rows = [
                {
                    "Thuật toán": MODEL_LABELS.get(m, m),
                    "model_name": m,
                    "ECE": round(float(res["ece"]), 4),
                    "MCE": round(float(res["mce"]), 4),
                    "Brier": round(float(res["brier_score"]), 4),
                    "Độ tin cậy TB": round(float(res["mean_confidence"]), 4),
                    "Tỷ lệ sự cố thật": round(float(res["positive_rate"]), 4),
                }
                for m, res in cal_bundle.items()
            ]
            st.dataframe(pd.DataFrame(cal_rows), width="stretch", hide_index=True)
            st.plotly_chart(build_reliability_diagram_figure(cal_bundle, theme="dark"), width="stretch")

            if selected_model in predictions:
                opt_obj = st.selectbox(
                    f"Tối ưu ngưỡng xác suất hậu kỳ cho {MODEL_LABELS.get(selected_model, selected_model)}",
                    options=["f1", "youden", "pi"],
                    format_func=lambda k: {
                        "f1": "F1-Score (tối đa)",
                        "youden": "Youden's J (tối đa)",
                        "pi": "Performance Index PI (tối thiểu)",
                    }[k],
                    key="tab2_cal_objective",
                )
                try:
                    opt_res = get_cached_threshold_optimization(
                        gt_df, predictions[selected_model], objective=opt_obj
                    )
                    st.info(
                        f"Ngưỡng tối ưu (`{opt_obj}`): **`{opt_res['best_threshold']:.2f}`** "
                        f"(giá trị mục tiêu = **`{opt_res['best_objective_value']:.4f}`**, "
                        f"so với ngưỡng 0.50 = `{opt_res['default_050']['objective_value']:.4f}`)."
                    )
                except ValueError as exc:
                    st.caption(f"Không thể tối ưu ngưỡng cho mô hình hiện tại: {exc}")
        else:
            st.caption("Chưa có điểm số hợp lệ để tính hiệu chỉnh xác suất.")

    with st.expander(
        "🌊 Dịch chuyển phân bố dòng xe Việt Nam (vn_standard vs vn_bad — PSI / KS)",
        expanded=False,
    ):
        scn_col = sensor_df["scenario_id"].astype(str).str.lower()
        std_df = sensor_df[scn_col.str.contains("vn_standard", na=False)]
        bad_df = sensor_df[scn_col.str.contains("vn_bad", na=False)]
        if std_df.empty or bad_df.empty:
            st.caption("Cần có đồng thời kịch bản `vn_standard` và `vn_bad` để phân tích PSI / KS-test.")
        else:
            vn_shift_df = get_cached_traffic_shift(std_df, bad_df, include_pair_features=True)
            st.plotly_chart(
                build_traffic_shift_figure(
                    vn_shift_df,
                    title="Dịch chuyển phân bố dòng xe Việt Nam: vn_standard → vn_bad (PSI)",
                    theme="dark",
                ),
                width="stretch",
            )
            st.dataframe(vn_shift_df, width="stretch", hide_index=True)

    with st.expander("🔎 Phân tích nguyên nhân lỗi (Failure Case Inspector)", expanded=False):
        if selected_model in predictions:
            late_thr = st.slider(
                "Ngưỡng coi là phát hiện trễ (giây)",
                min_value=30,
                max_value=180,
                value=60,
                step=30,
                key="tab2_late_thr_s",
            )
            cases_df, tax_df = get_cached_failure_analysis(
                sensor_df, gt_df, predictions[selected_model], late_mttd_threshold_s=float(late_thr)
            )
            if cases_df.empty:
                st.success(
                    f"Không ghi nhận ca lỗi nào (FP / bỏ sót / trễ > {late_thr}s) cho "
                    f"**{MODEL_LABELS.get(selected_model, selected_model)}**."
                )
            else:
                st.markdown("**Tổng hợp theo nguyên nhân ITS:**")
                st.dataframe(tax_df, width="stretch", hide_index=True)
                st.markdown("**Chi tiết từng ca lỗi:**")
                case_options = list(range(len(cases_df)))
                chosen_idx = st.selectbox(
                    "Chọn ca lỗi để xem lại trên Bản đồ tuyến Tab 1",
                    options=case_options,
                    format_func=lambda i: (
                        f"{cases_df.iloc[i]['error_type']} | {cases_df.iloc[i]['scenario_id']} | "
                        f"t={int(cases_df.iloc[i]['timestamp'])}s | {cases_df.iloc[i]['pair_id']} | "
                        f"{cases_df.iloc[i]['root_cause']}"
                    ),
                    key="tab2_failure_case_idx",
                )
                chosen = cases_df.iloc[int(chosen_idx)]
                if st.button("🔍 Xem ca lỗi này trên Tab 1", key="tab2_jump_to_tab1_btn"):
                    st.session_state["tv5_pending_jump"] = {
                        "scenario_id": str(chosen["scenario_id"]),
                        "model_name": str(selected_model),
                        "timestamp": int(chosen["timestamp"]),
                        "banner": (
                            f"{chosen['error_type']} ({chosen['root_cause']}) tại "
                            f"{chosen['scenario_id']} • {chosen['pair_id']} • t={int(chosen['timestamp'])}s"
                        ),
                    }
                    st.rerun()
                st.dataframe(cases_df, width="stretch", hide_index=True)
