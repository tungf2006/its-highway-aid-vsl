"""TV 5: Evaluation metrics engine and TMC Streamlit dashboard package."""

from src.tv5_eval_dashboard.calibration import (
    compute_calibration_metrics,
    optimize_decision_threshold,
)
from src.tv5_eval_dashboard.drift import (
    classify_psi_severity,
    compute_psi,
    compute_traffic_distribution_shift,
)
from src.tv5_eval_dashboard.error_analysis import (
    extract_failure_cases,
    summarize_failure_taxonomy,
)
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
    compute_fundamental_diagram_stats,
    compute_incident_detection_delays,
    compute_mcnemar_test,
    compute_pairwise_mcnemar_matrix,
    compute_pr_data,
    compute_roc_data,
    compute_segmented_aid_metrics,
    compute_vsl_kpi_summary,
    compute_vsl_safety_metrics,
)
from src.tv5_eval_dashboard.run_history import (
    diff_run_snapshots,
    list_run_snapshots,
    load_run_snapshot,
    save_run_snapshot,
)

__all__ = [
    "build_experiment_manifest",
    "classify_psi_severity",
    "compute_aid_bootstrap_ci",
    "compute_aid_metrics",
    "compute_calibration_metrics",
    "compute_confusion_matrix",
    "compute_fundamental_diagram_stats",
    "compute_incident_detection_delays",
    "compute_mcnemar_test",
    "compute_pairwise_mcnemar_matrix",
    "compute_pr_data",
    "compute_psi",
    "compute_roc_data",
    "compute_segmented_aid_metrics",
    "compute_traffic_distribution_shift",
    "compute_vsl_kpi_summary",
    "compute_vsl_safety_metrics",
    "diff_run_snapshots",
    "evaluate_data_health",
    "extract_failure_cases",
    "list_run_snapshots",
    "load_experiment_manifest",
    "load_run_snapshot",
    "optimize_decision_threshold",
    "save_run_snapshot",
    "summarize_failure_taxonomy",
    "write_experiment_manifest",
]
