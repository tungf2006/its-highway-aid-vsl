"""Realistic induction-loop noise injection with per-station isolated dropout recovery."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.schemas import MAX_SPEED_KMH, SENSOR_COLUMNS, validate_sensor_data

NOISE_PROFILES: dict[str, dict[str, float]] = {
    "low": {
        "occ_std": 0.5,
        "speed_std": 1.5,
        "flow_rel_std": 0.02,
        "spike_prob": 0.005,
        "spike_occ_mag": 10.0,
        "dropout_prob": 0.01,
    },
    "medium": {
        "occ_std": 1.5,
        "speed_std": 3.5,
        "flow_rel_std": 0.05,
        "spike_prob": 0.015,
        "spike_occ_mag": 18.0,
        "dropout_prob": 0.03,
    },
    "high": {
        "occ_std": 3.0,
        "speed_std": 6.0,
        "flow_rel_std": 0.10,
        "spike_prob": 0.03,
        "spike_occ_mag": 25.0,
        "dropout_prob": 0.08,
    },
}

_NOISY_VALUE_COLS: tuple[str, ...] = (
    "flow_vph",
    "speed_kmh",
    "occupancy_pct",
    "emergency_lane_flow_vph",
)


def inject_sensor_noise(
    sensor_df: pd.DataFrame,
    level: str = "medium",
    seed: int = 42,
) -> pd.DataFrame:
    """Inject deterministic Gaussian noise, loop spikes, and per-station dropouts.

    Dropout imputation via ffill().bfill() is strictly isolated within each
    (scenario_id, station_id) time series sorted by timestamp so values never bleed
    across stations or scenarios. Output is clipped to valid physical bounds and
    validated against Data Contract v1.0.
    """
    if level not in NOISE_PROFILES:
        raise ValueError(f"Unknown noise level: {level!r}. Expected one of {sorted(NOISE_PROFILES)}")

    validate_sensor_data(sensor_df)
    profile = NOISE_PROFILES[level]
    rng = np.random.default_rng(seed)

    work = sensor_df[SENSOR_COLUMNS].copy()
    work["_orig_order"] = np.arange(len(work), dtype=np.int64)

    processed_groups: list[pd.DataFrame] = []
    for _group_key, grp in work.groupby(["scenario_id", "station_id"], sort=True):
        grp_sorted = grp.sort_values("timestamp", kind="mergesort").copy()
        n = len(grp_sorted)

        flow = grp_sorted["flow_vph"].to_numpy(dtype=float)
        speed = grp_sorted["speed_kmh"].to_numpy(dtype=float)
        occ = grp_sorted["occupancy_pct"].to_numpy(dtype=float)
        emg = grp_sorted["emergency_lane_flow_vph"].to_numpy(dtype=float)

        # Gaussian measurement noise
        occ = occ + rng.normal(0.0, profile["occ_std"], size=n)
        speed = speed + rng.normal(0.0, profile["speed_std"], size=n)
        flow = flow * (1.0 + rng.normal(0.0, profile["flow_rel_std"], size=n))
        emg = emg * (1.0 + rng.normal(0.0, profile["flow_rel_std"], size=n))

        # Occasional transient loop occupancy spikes
        spike_mask = rng.random(n) < profile["spike_prob"]
        if spike_mask.any():
            occ = occ + np.where(spike_mask, profile["spike_occ_mag"], 0.0)

        grp_sorted["flow_vph"] = flow
        grp_sorted["speed_kmh"] = speed
        grp_sorted["occupancy_pct"] = occ
        grp_sorted["emergency_lane_flow_vph"] = emg

        # Packet dropouts strictly recovered within this (scenario_id, station_id) series
        dropout_mask = rng.random(n) < profile["dropout_prob"]
        if dropout_mask.all():
            dropout_mask[0] = False
        if dropout_mask.any():
            for col in _NOISY_VALUE_COLS:
                series = grp_sorted[col].astype(float)
                series.iloc[dropout_mask] = np.nan
                grp_sorted[col] = series.ffill().bfill()

        # Clip to physical Data Contract bounds
        grp_sorted["flow_vph"] = grp_sorted["flow_vph"].clip(lower=0.0)
        grp_sorted["emergency_lane_flow_vph"] = grp_sorted["emergency_lane_flow_vph"].clip(lower=0.0)
        grp_sorted["speed_kmh"] = grp_sorted["speed_kmh"].clip(lower=0.0, upper=MAX_SPEED_KMH)
        grp_sorted["occupancy_pct"] = grp_sorted["occupancy_pct"].clip(lower=0.0, upper=100.0)
        grp_sorted["is_noisy"] = 1

        processed_groups.append(grp_sorted)

    out_df = (
        pd.concat(processed_groups, ignore_index=True)
        .sort_values("_orig_order", kind="mergesort")
        .drop(columns=["_orig_order"])
        .reset_index(drop=True)
    )
    out_df = out_df[SENSOR_COLUMNS]
    validate_sensor_data(out_df)
    return out_df


SMOOTH_METHODS: tuple[str, ...] = ("median", "ema", "median_ema")


def smooth_sensor_data(
    sensor_df: pd.DataFrame,
    method: str = "median",
    window: int = 3,
    alpha: float = 0.4,
) -> pd.DataFrame:
    """Apply causal per-station smoothing to suppress loop spikes and Gaussian jitter.

    Supported methods:
    - ``"median"``: causal rolling median (eliminates isolated transient spikes).
    - ``"ema"``: causal exponential moving average (dampens Gaussian noise).
    - ``"median_ema"``: causal median filter followed by EMA.

    Filtering is strictly isolated within each ``(scenario_id, station_id)`` time series
    sorted by ``timestamp`` so values never bleed across stations or leak from future ticks.
    """
    if method not in SMOOTH_METHODS:
        raise ValueError(f"Unknown smooth method: {method!r}. Expected one of {list(SMOOTH_METHODS)}")
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError(f"window must be an integer >= 1, got {window!r}")
    if not np.isfinite(alpha) or alpha <= 0.0 or alpha > 1.0:
        raise ValueError(f"alpha must be in (0.0, 1.0], got {alpha!r}")

    validate_sensor_data(sensor_df)

    work = sensor_df[SENSOR_COLUMNS].copy()
    work["_orig_order"] = np.arange(len(work), dtype=np.int64)

    smoothed_groups: list[pd.DataFrame] = []
    for _group_key, grp in work.groupby(["scenario_id", "station_id"], sort=True):
        grp_sorted = grp.sort_values("timestamp", kind="mergesort").copy()

        for col in _NOISY_VALUE_COLS:
            series = grp_sorted[col].astype(float)
            if method in ("median", "median_ema"):
                series = series.rolling(window=window, min_periods=1).median()
            if method in ("ema", "median_ema"):
                series = series.ewm(alpha=float(alpha), adjust=False).mean()
            grp_sorted[col] = series

        grp_sorted["flow_vph"] = grp_sorted["flow_vph"].clip(lower=0.0)
        grp_sorted["emergency_lane_flow_vph"] = grp_sorted["emergency_lane_flow_vph"].clip(lower=0.0)
        grp_sorted["speed_kmh"] = grp_sorted["speed_kmh"].clip(lower=0.0, upper=MAX_SPEED_KMH)
        grp_sorted["occupancy_pct"] = grp_sorted["occupancy_pct"].clip(lower=0.0, upper=100.0)

        smoothed_groups.append(grp_sorted)

    out_df = (
        pd.concat(smoothed_groups, ignore_index=True)
        .sort_values("_orig_order", kind="mergesort")
        .drop(columns=["_orig_order"])
        .reset_index(drop=True)
    )
    out_df = out_df[SENSOR_COLUMNS]
    validate_sensor_data(out_df)
    return out_df
