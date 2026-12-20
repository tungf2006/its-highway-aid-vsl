"""AID benchmark, ROC/PR, MTTD, Confusion Matrix, XAI, Calibration & Drift charts (TV 5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.tv5_eval_dashboard.metrics import (
    compute_incident_detection_delays,
    compute_pr_data,
    compute_roc_data,
)
from src.tv5_eval_dashboard.theme import (
    MODEL_LABELS,
    MODEL_ORDER,
    apply_figure_theme,
    get_model_colors,
)


def build_roc_figure(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    *,
    operating_point: dict[str, Any] | None = None,
    theme: str = "dark",
) -> go.Figure:
    """Create multi-model Plotly ROC curve figure with optional What-If operating point."""
    colors = get_model_colors(theme)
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
                line={"color": colors.get(model_name, "#38BDF8"), "width": 2.6},
                hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>" + label + "</extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Ngẫu nhiên (AUC = 0.50)",
            line={"color": "#64748B" if theme == "light" else "#475569", "width": 1.5, "dash": "dash"},
        )
    )

    if operating_point is not None:
        op_label = str(operating_point.get("label", "Điểm What-If"))
        fig.add_trace(
            go.Scatter(
                x=[float(operating_point["fpr"])],
                y=[float(operating_point["tpr"])],
                mode="markers",
                name=f"What-If: {op_label}",
                marker={
                    "symbol": "star",
                    "size": 16,
                    "color": "#FACC15",
                    "line": {"width": 1.5, "color": "#0F172A"},
                },
                hovertemplate=(f"<b>{op_label}</b><br>FPR: %{{x:.4f}}<br>TPR: %{{y:.4f}}<extra></extra>"),
            )
        )

    fig.update_layout(
        title="Đường cong ROC — So sánh 5 mô hình AID (California vs ML)",
        xaxis={"title": "False Positive Rate (FPR)", "range": [0, 1]},
        yaxis={"title": "True Positive Rate (TPR)", "range": [0, 1.04]},
        legend={"yanchor": "bottom", "y": 0.04, "xanchor": "right", "x": 0.98},
        margin={"l": 50, "r": 30, "t": 54, "b": 46},
        height=430,
    )
    return apply_figure_theme(fig, theme=theme)


def build_pr_figure(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    *,
    operating_point: dict[str, Any] | None = None,
    theme: str = "dark",
) -> go.Figure:
    """Create multi-model Precision-Recall curve figure with prevalence baseline."""
    colors = get_model_colors(theme)
    fig = go.Figure()
    prevalence: float | None = None

    for model_name in MODEL_ORDER:
        if model_name not in predictions:
            continue
        try:
            recall, precision, ap_val, prev = compute_pr_data(gt_df, predictions[model_name])
        except ValueError:
            continue
        prevalence = prev
        label = f"{MODEL_LABELS.get(model_name, model_name)} (AP = {ap_val:.4f})"
        fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=label,
                line={"color": colors.get(model_name, "#38BDF8"), "width": 2.6},
                hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra>" + label + "</extra>",
            )
        )

    if prevalence is not None:
        fig.add_trace(
            go.Scatter(
                x=[0.0, 1.0],
                y=[prevalence, prevalence],
                mode="lines",
                name=f"Cơ sở ngẫu nhiên ({prevalence * 100:.1f}%)",
                line={"color": "#64748B" if theme == "light" else "#475569", "width": 1.5, "dash": "dash"},
            )
        )

    if operating_point is not None:
        op_label = str(operating_point.get("label", "Điểm What-If"))
        fig.add_trace(
            go.Scatter(
                x=[float(operating_point["recall"])],
                y=[float(operating_point["precision"])],
                mode="markers",
                name=f"What-If: {op_label}",
                marker={
                    "symbol": "star",
                    "size": 16,
                    "color": "#FACC15",
                    "line": {"width": 1.5, "color": "#0F172A"},
                },
                hovertemplate=(
                    f"<b>{op_label}</b><br>Recall: %{{x:.4f}}<br>Precision: %{{y:.4f}}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Đường cong Precision–Recall (PR-AUC) — Dữ liệu mất cân bằng",
        xaxis={"title": "Recall (Độ bao phủ sự cố)", "range": [0, 1.02]},
        yaxis={"title": "Precision (Độ chính xác báo động)", "range": [0, 1.04]},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 55, "r": 25, "t": 54, "b": 100},
        height=440,
    )
    return apply_figure_theme(fig, theme=theme)


def build_mttd_distribution_figure(
    gt_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    *,
    group_by: str = "incident_type",
    theme: str = "dark",
) -> go.Figure:
    """Create boxplot of per-incident detection delays (MTTD_s) by model and incident type."""
    colors = get_model_colors(theme)
    frames: list[pd.DataFrame] = []
    for model_name in MODEL_ORDER:
        if model_name not in predictions:
            continue
        delay_df = compute_incident_detection_delays(gt_df, predictions[model_name])
        if not delay_df.empty:
            frames.append(delay_df)

    fig = go.Figure()
    if frames:
        all_delays = pd.concat(frames, ignore_index=True)
        detected_only = all_delays[all_delays["detected"] & all_delays["mttd_s"].notna()].copy()
        type_label_map = {
            "breakdown_1lane": "Xe hỏng (1 làn)",
            "accident_2lanes": "Tai nạn (2 làn)",
            "vn_standard": "VN chuẩn",
            "vn_bad": "VN ý thức kém",
        }
        for model_name in MODEL_ORDER:
            if model_name not in predictions:
                continue
            m_df = detected_only[detected_only["model_name"] == model_name]
            if m_df.empty:
                continue
            if group_by in {"incident_type", "scenario_group"}:
                x_vals = m_df[group_by].astype(str).map(lambda k: type_label_map.get(k, k))
            else:
                x_vals = ["Toàn bộ sự cố"] * len(m_df)
            fig.add_trace(
                go.Box(
                    x=x_vals,
                    y=m_df["mttd_s"].to_numpy(dtype=float),
                    name=MODEL_LABELS.get(model_name, model_name),
                    marker_color=colors.get(model_name, "#38BDF8"),
                    boxpoints="all",
                    jitter=0.25,
                    pointpos=0,
                    hovertemplate=(
                        f"{MODEL_LABELS.get(model_name, model_name)}<br>"
                        "Nhóm: %{x}<br>MTTD: %{y:.0f}s<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title="Phân bố thời gian phát hiện sự cố (MTTD) theo mô hình",
        xaxis={"title": "Phân nhóm kịch bản" if group_by == "scenario_group" else "Loại sự cố"},
        yaxis={"title": "Độ trễ phát hiện MTTD (giây)", "rangemode": "tozero"},
        boxmode="group",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 55, "r": 25, "t": 54, "b": 100},
        height=440,
    )
    return apply_figure_theme(fig, theme=theme)


def build_feature_importance_figure(
    fi_df: pd.DataFrame,
    *,
    model_label: str,
    theme: str = "dark",
) -> go.Figure:
    """Create horizontal bar chart of ML feature importance highlighting VN shoulder feature."""
    ordered = fi_df.sort_values("importance_pct", ascending=True).reset_index(drop=True)
    vn_color = "#D97706" if theme == "light" else "#F59E0B"
    std_color = "#0284C7" if theme == "light" else "#38BDF8"
    bar_colors = [vn_color if bool(v) else std_color for v in ordered["is_vn_specific"].tolist()]
    x_vals = ordered["importance_pct"].to_numpy(dtype=float)
    total_pos = float(ordered["importance_mean"].clip(lower=0.0).sum())
    if total_pos > 1e-12:
        raw_err = (ordered["importance_std"].to_numpy(dtype=float) / total_pos) * 100.0
        err_pct = np.clip(raw_err, 0.0, 25.0)
        has_err = bool(np.any(err_pct > 0.05))
    else:
        err_pct = None
        has_err = False

    err_arr = err_pct if (has_err and err_pct is not None) else np.zeros_like(x_vals)
    max_x = float(np.max(x_vals)) if len(x_vals) > 0 else 10.0
    max_reach = float(np.max(x_vals + err_arr)) if len(x_vals) > 0 else 10.0
    is_vn_flags = ordered["is_vn_specific"].astype(bool).tolist()

    bar_texts = ["" if is_vn else f"{v:.1f}%" for v, is_vn in zip(x_vals.tolist(), is_vn_flags, strict=True)]
    inside_cutoff = max(5.0, 0.32 * max_x)
    bar_text_positions = [
        "inside" if (not is_vn and v >= inside_cutoff) else "outside"
        for v, is_vn in zip(x_vals.tolist(), is_vn_flags, strict=True)
    ]

    is_rf = "rf" in ordered["model_type"].astype(str).unique().tolist()
    method_tag = "Gini MDI ± SE" if is_rf else "Permutation AP"
    err_color = "rgba(51,65,85,0.55)" if theme == "light" else "rgba(148,163,184,0.65)"

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=ordered["label_vi"].astype(str).tolist(),
            orientation="h",
            marker_color=bar_colors,
            error_x=(
                {
                    "type": "data",
                    "array": err_pct,
                    "visible": True,
                    "thickness": 1.2,
                    "color": err_color,
                }
                if has_err and err_pct is not None
                else None
            ),
            text=bar_texts,
            textposition=bar_text_positions,
            insidetextanchor="start",
            insidetextfont={"color": "#FFFFFF", "size": 11},
            outsidetextfont={"color": "#1E293B" if theme == "light" else "#E2E8F0", "size": 11},
            cliponaxis=False,
            hovertemplate=("<b>%{y}</b><br>Tỷ trọng: %{x:.2f}%<extra></extra>"),
        )
    )

    vn_rows = ordered[ordered["is_vn_specific"]]
    if not vn_rows.empty:
        vr_pos = int(vn_rows.index[0])
        vr = vn_rows.iloc[0]
        vx = float(vr["importance_pct"])
        v_err = float(err_arr[vr_pos]) if vr_pos < len(err_arr) else 0.0
        fig.add_annotation(
            x=vx + v_err,
            y=str(vr["label_vi"]),
            text=f"★ Đặc trưng VN (Hạng #{int(vr['rank'])} • {vx:.1f}%)",
            showarrow=True,
            arrowhead=2,
            ax=42,
            ay=0,
            xanchor="left",
            standoff=4,
            font={"color": "#92400E" if theme == "light" else "#FCD34D", "size": 11},
            bgcolor="#FEF3C7" if theme == "light" else "rgba(245,158,11,0.18)",
            bordercolor=vn_color,
        )

    fig.update_layout(
        title=f"XAI — Độ quan trọng đặc trưng ({model_label}, {method_tag})",
        xaxis={"title": "Tỷ trọng đóng góp (%)", "range": [0, max(20.0, max_reach * 1.48)]},
        yaxis={"title": "", "automargin": True},
        margin={"l": 20, "r": 48, "t": 56, "b": 48},
        height=510,
    )
    return apply_figure_theme(fig, theme=theme)


def build_confusion_matrix_figure(
    cm: dict[str, int],
    model_label: str,
    *,
    theme: str = "dark",
) -> go.Figure:
    """Create a 2x2 Confusion Matrix heatmap for interval-pair predictions."""
    z_vals = [
        [int(cm["TN"]), int(cm["FP"])],
        [int(cm["FN"]), int(cm["TP"])],
    ]
    text_labels = [
        [f"TN<br><b>{cm['TN']:,}</b>", f"FP<br><b>{cm['FP']:,}</b>"],
        [f"FN<br><b>{cm['FN']:,}</b>", f"TP<br><b>{cm['TP']:,}</b>"],
    ]
    x_labels = ["Dự đoán: 0 (BT)", "Dự đoán: 1 (Sự cố)"]
    y_labels = ["Thực tế: 0 (BT)", "Thực tế: 1 (Sự cố)"]

    if theme == "light":
        colorscale = [[0.0, "#F8FAFC"], [0.5, "#93C5FD"], [1.0, "#1D4ED8"]]
        text_color = "#0F172A"
        max_val = max(max(row) for row in z_vals) if z_vals else 1
        fig = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=x_labels,
                y=y_labels,
                colorscale=colorscale,
                showscale=False,
                hovertemplate="%{y}<br>%{x}<br>Số chu kỳ: %{z:,}<extra></extra>",
            )
        )
        for r_idx in range(2):
            for c_idx in range(2):
                cell_val = z_vals[r_idx][c_idx]
                cell_color = "#FFFFFF" if max_val > 0 and cell_val >= 0.6 * max_val else text_color
                fig.add_annotation(
                    x=x_labels[c_idx],
                    y=y_labels[r_idx],
                    text=text_labels[r_idx][c_idx],
                    showarrow=False,
                    font={"size": 15, "color": cell_color, "family": "JetBrains Mono, monospace"},
                )
    else:
        fig = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=x_labels,
                y=y_labels,
                text=text_labels,
                texttemplate="%{text}",
                textfont={"size": 15, "color": "#F8FAFC", "family": "JetBrains Mono, monospace"},
                colorscale=[[0.0, "#111827"], [0.5, "#1E3A8A"], [1.0, "#0284C7"]],
                showscale=False,
                hovertemplate="%{y}<br>%{x}<br>Số chu kỳ: %{z:,}<extra></extra>",
            )
        )

    fig.update_layout(
        title={"text": f"Confusion Matrix<br><sup>{model_label}</sup>", "y": 0.95},
        yaxis={"autorange": "reversed"},
        margin={"l": 16, "r": 16, "t": 68, "b": 40},
        height=430,
    )
    return apply_figure_theme(fig, theme=theme)


def build_segmented_bar_figure(
    seg_df: pd.DataFrame,
    dimension: str,
    metric_col: str,
    metric_label: str,
    *,
    theme: str = "dark",
) -> go.Figure:
    """Create grouped bar chart comparing models across segments in one dimension."""
    colors = get_model_colors(theme)
    sub = seg_df[seg_df["dimension"] == dimension].copy()
    fig = go.Figure()
    for model_name in MODEL_ORDER:
        m_df = sub[sub["model_name"] == model_name]
        if m_df.empty:
            continue
        y_vals = pd.to_numeric(m_df[metric_col], errors="coerce").fillna(0.0)
        fig.add_trace(
            go.Bar(
                x=m_df["segment"],
                y=y_vals,
                name=MODEL_LABELS.get(model_name, model_name),
                marker_color=colors.get(model_name, "#38BDF8"),
                hovertemplate=(
                    "Phân nhóm: %{x}<br>"
                    + f"{metric_label}: "
                    + "%{y:.4f}<extra>"
                    + MODEL_LABELS.get(model_name, model_name)
                    + "</extra>"
                ),
            )
        )

    fig.update_layout(
        title=f"So sánh theo phân tầng — {metric_label}",
        barmode="group",
        xaxis={"title": "Phân nhóm kịch bản"},
        yaxis={"title": metric_label},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.32,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 50, "r": 25, "t": 54, "b": 130},
        height=460,
    )
    return apply_figure_theme(fig, theme=theme)


def build_reliability_diagram_figure(
    calibration_results: dict[str, dict[str, Any]],
    *,
    theme: str = "dark",
) -> go.Figure:
    """Create reliability diagram comparing predicted probabilities vs empirical frequencies."""
    colors = get_model_colors(theme)
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Hiệu chỉnh lý tưởng (ECE = 0)",
            line={"color": "#64748B" if theme == "light" else "#94A3B8", "width": 1.6, "dash": "dash"},
        )
    )

    for model_name in MODEL_ORDER:
        cal = calibration_results.get(model_name)
        if not cal:
            continue
        bins_raw = cal.get("bins")
        if bins_raw is None or len(bins_raw) == 0:
            continue
        bins_df = bins_raw if isinstance(bins_raw, pd.DataFrame) else pd.DataFrame(bins_raw)
        non_empty = bins_df[bins_df["count"] > 0]
        if non_empty.empty:
            continue
        ece = float(cal["ece"])
        brier = float(cal["brier_score"])
        label = f"{MODEL_LABELS.get(model_name, model_name)} (ECE={ece:.4f}, Brier={brier:.4f})"
        fig.add_trace(
            go.Scatter(
                x=non_empty["mean_confidence"].to_numpy(dtype=float),
                y=non_empty["empirical_accuracy"].to_numpy(dtype=float),
                mode="lines+markers",
                name=label,
                line={"color": colors.get(model_name, "#38BDF8"), "width": 2.4},
                marker={"size": 7},
                hovertemplate=(
                    "Độ tin cậy TB: %{x:.3f}<br>Tần suất sự cố thật: %{y:.3f}<extra>" + label + "</extra>"
                ),
            )
        )

    fig.update_layout(
        title="Biểu đồ Reliability Curve — Chẩn đoán hiệu chỉnh xác suất (ECE / Brier)",
        xaxis={"title": "Xác suất / Điểm dự đoán trung bình", "range": [0, 1.02]},
        yaxis={"title": "Tần suất sự cố thực tế", "range": [0, 1.02]},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.24,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 55, "r": 25, "t": 56, "b": 116},
        height=440,
    )
    return apply_figure_theme(fig, theme=theme)


def build_traffic_shift_figure(
    shift_df: pd.DataFrame,
    *,
    title: str = "Dịch chuyển phân bố dòng xe (PSI theo từng đặc trưng)",
    theme: str = "dark",
) -> go.Figure:
    """Create horizontal PSI bar chart colored by shift severity (0.10 / 0.25 thresholds)."""
    if shift_df.empty:
        fig = go.Figure()
        fig.update_layout(title=title, height=300)
        return apply_figure_theme(fig, theme=theme)

    ordered = shift_df.sort_values("psi", ascending=True).reset_index(drop=True)
    sev_palette = {
        "stable": "#059669" if theme == "light" else "#10B981",
        "moderate": "#D97706" if theme == "light" else "#F59E0B",
        "severe": "#DC2626" if theme == "light" else "#EF4444",
    }
    bar_colors = [sev_palette.get(str(s), "#38BDF8") for s in ordered["severity"].tolist()]
    psi_vals = ordered["psi"].to_numpy(dtype=float)
    max_psi = float(np.max(psi_vals)) if len(psi_vals) > 0 else 0.3

    fig = go.Figure(
        go.Bar(
            x=psi_vals,
            y=ordered["feature"].astype(str).tolist(),
            orientation="h",
            marker_color=bar_colors,
            text=[f"{v:.3f}" for v in psi_vals.tolist()],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="Đặc trưng: %{y}<br>PSI: %{x:.4f}<extra></extra>",
        )
    )
    if max_psi >= 1.5:
        fig.add_vline(
            x=0.10,
            line_dash="dot",
            line_color="#D97706" if theme == "light" else "#F59E0B",
        )
        fig.add_vline(
            x=0.25,
            line_dash="dash",
            line_color="#DC2626" if theme == "light" else "#EF4444",
            annotation_text="Ngưỡng PSI: 0.10 (Vừa) | 0.25 (Lớn)",
            annotation_position="top right",
            annotation_font_size=11,
        )
    else:
        fig.add_vline(
            x=0.10,
            line_dash="dot",
            line_color="#D97706" if theme == "light" else "#F59E0B",
            annotation_text="0.10 (Vừa)",
            annotation_position="top left",
            annotation_font_size=11,
        )
        fig.add_vline(
            x=0.25,
            line_dash="dash",
            line_color="#DC2626" if theme == "light" else "#EF4444",
            annotation_text="0.25 (Lớn)",
            annotation_position="top right",
            annotation_font_size=11,
        )
    fig.update_layout(
        title=title,
        xaxis={"title": "Chỉ số dịch chuyển phân bố (PSI)", "range": [0, max(0.32, max_psi * 1.25)]},
        yaxis={"title": "", "automargin": True},
        margin={"l": 20, "r": 50, "t": 62, "b": 46},
        height=max(320, 46 * len(ordered) + 120),
    )
    return apply_figure_theme(fig, theme=theme)
