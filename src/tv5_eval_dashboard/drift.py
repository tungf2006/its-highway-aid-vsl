"""ITS traffic distribution shift analyzer (vn_standard vs vn_bad & SUMO vs CCTV) (Phase 4A)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.common.schemas import validate_sensor_data
from src.tv4_ml_vsl.features import extract_pair_features

BASE_SENSOR_FEATURES: tuple[str, ...] = (
    "flow_vph",
    "speed_kmh",
    "occupancy_pct",
    "emergency_lane_flow_vph",
)
PAIR_SHIFT_FEATURES: tuple[str, ...] = (
    "occ_diff",
    "occ_rel_diff",
    "speed_diff",
)
SHIFT_REPORT_COLUMNS: list[str] = [
    "feature",
    "source",
    "ref_mean",
    "ref_std",
    "target_mean",
    "target_std",
    "mean_shift",
    "psi",
    "ks_stat",
    "ks_pvalue",
    "severity",
]


def classify_psi_severity(psi: float) -> str:
    """Classify Population Stability Index magnitude into stable / moderate / severe."""
    if psi < 0.1:
        return "stable"
    if psi < 0.25:
        return "moderate"
    return "severe"


def compute_psi(
    reference: np.ndarray,
    target: np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute smoothed Population Stability Index (PSI) between reference and target samples."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2; got {n_bins}")

    ref = np.asarray(reference, dtype=float)
    tgt = np.asarray(target, dtype=float)
    ref = ref[np.isfinite(ref)]
    tgt = tgt[np.isfinite(tgt)]

    if ref.size == 0 or tgt.size == 0:
        raise ValueError("Both reference and target arrays must contain at least one finite value.")

    if float(np.ptp(ref)) <= 1e-12 and float(np.ptp(tgt)) <= 1e-12:
        if abs(float(ref[0]) - float(tgt[0])) <= 1e-12:
            return 0.0
        lo = min(float(ref[0]), float(tgt[0]))
        hi = max(float(ref[0]), float(tgt[0]))
        edges = np.array([-np.inf, 0.5 * (lo + hi), np.inf], dtype=float)
    else:
        quantile_edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
        if quantile_edges.size >= 3:
            edges = quantile_edges.copy()
        else:
            combined_min = float(min(np.min(ref), np.min(tgt)))
            combined_max = float(max(np.max(ref), np.max(tgt)))
            if abs(combined_max - combined_min) <= 1e-12:
                return 0.0
            edges = np.linspace(combined_min, combined_max, n_bins + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    tgt_counts, _ = np.histogram(tgt, bins=edges)

    p_ref = (ref_counts / float(ref.size)) + eps
    p_tgt = (tgt_counts / float(tgt.size)) + eps
    p_ref = p_ref / float(np.sum(p_ref))
    p_tgt = p_tgt / float(np.sum(p_tgt))

    psi_val = float(np.sum((p_tgt - p_ref) * np.log(p_tgt / p_ref)))
    return max(0.0, psi_val)


def _summarize_feature_shift(
    feature_name: str,
    source_name: str,
    ref_vals: np.ndarray,
    tgt_vals: np.ndarray,
    *,
    n_bins: int,
) -> dict[str, object]:
    """Compute PSI, KS-test, and summary shift stats for one numeric feature."""
    ref = ref_vals[np.isfinite(ref_vals)]
    tgt = tgt_vals[np.isfinite(tgt_vals)]

    ref_mean = float(np.mean(ref))
    ref_std = float(np.std(ref))
    tgt_mean = float(np.mean(tgt))
    tgt_std = float(np.std(tgt))
    psi = compute_psi(ref, tgt, n_bins=n_bins)

    ks_result = ks_2samp(ref, tgt)
    ks_stat = float(ks_result.statistic)
    ks_pvalue = float(ks_result.pvalue)

    return {
        "feature": feature_name,
        "source": source_name,
        "ref_mean": ref_mean,
        "ref_std": ref_std,
        "target_mean": tgt_mean,
        "target_std": tgt_std,
        "mean_shift": tgt_mean - ref_mean,
        "psi": psi,
        "ks_stat": ks_stat,
        "ks_pvalue": ks_pvalue,
        "severity": classify_psi_severity(psi),
    }


def compute_traffic_distribution_shift(
    ref_sensor_df: pd.DataFrame,
    target_sensor_df: pd.DataFrame,
    *,
    include_pair_features: bool = True,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compare traffic feature distributions (PSI & KS-test) across two sensor datasets."""
    validate_sensor_data(ref_sensor_df)
    validate_sensor_data(target_sensor_df)

    rows: list[dict[str, object]] = []
    for feat in BASE_SENSOR_FEATURES:
        rows.append(
            _summarize_feature_shift(
                feat,
                "sensor",
                ref_sensor_df[feat].to_numpy(dtype=float),
                target_sensor_df[feat].to_numpy(dtype=float),
                n_bins=n_bins,
            )
        )

    if include_pair_features:
        ref_pairs = extract_pair_features(ref_sensor_df)
        tgt_pairs = extract_pair_features(target_sensor_df)
        if not ref_pairs.empty and not tgt_pairs.empty:
            for feat in PAIR_SHIFT_FEATURES:
                rows.append(
                    _summarize_feature_shift(
                        feat,
                        "station_pair",
                        ref_pairs[feat].to_numpy(dtype=float),
                        tgt_pairs[feat].to_numpy(dtype=float),
                        n_bins=n_bins,
                    )
                )

    return (
        pd.DataFrame(rows, columns=SHIFT_REPORT_COLUMNS)
        .sort_values("psi", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
