"""TV 5: Evaluation metrics engine and TMC Streamlit dashboard package."""

from src.tv5_eval_dashboard.manifest import (
    build_experiment_manifest,
    evaluate_data_health,
    load_experiment_manifest,
    write_experiment_manifest,
)
from src.tv5_eval_dashboard.metrics import (
    compute_aid_bootstrap_ci,
    compute_aid_metrics,
    compute_confusion_matrix,
    compute_incident_detection_delays,
    compute_mcnemar_test,
    compute_pairwise_mcnemar_matrix,
    compute_pr_data,
    compute_roc_data,
    compute_segmented_aid_metrics,
    compute_vsl_kpi_summary,
    compute_vsl_safety_metrics,
)

__all__ = [
    "build_experiment_manifest",
    "compute_aid_bootstrap_ci",
    "compute_aid_metrics",
    "compute_confusion_matrix",
    "compute_incident_detection_delays",
    "compute_mcnemar_test",
    "compute_pairwise_mcnemar_matrix",
    "compute_pr_data",
    "compute_roc_data",
    "compute_segmented_aid_metrics",
    "compute_vsl_kpi_summary",
    "compute_vsl_safety_metrics",
    "evaluate_data_health",
    "load_experiment_manifest",
    "write_experiment_manifest",
]
