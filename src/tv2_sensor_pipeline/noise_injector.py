"""TV 2: Realistic Induction-Loop Sensor Noise Injection (Gaussian, Dropout, Spike)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.schemas import validate_sensor_data

NOISE_PROFILES: dict[str, dict[str, float]] = {
    "low": {"occ_std": 0.8, "speed_std": 1.8, "flow_rel_std": 0.03, "dropout_prob": 0.005, "spike_prob": 0.002},
    "medium": {"occ_std": 1.8, "speed_std": 3.5, "flow_rel_std": 0.06, "dropout_prob": 0.015, "spike_prob": 0.005},
    "high": {"occ_std": 3.2, "speed_std": 6.0, "flow_rel_std": 0.10, "dropout_prob": 0.030, "spike_prob": 0.010},
}


def inject_sensor_noise(
    sensor_df: pd.DataFrame,
    level: str = "medium",
    seed: int = 42,
) -> pd.DataFrame:
    """Inject realistic highway loop-detector noise while keeping schema validity.

    TODO(TV2):
    - Add imputation comparison (forward-fill vs rolling median) to recover dropped packets.
    - Benchmark impact of low/medium/high noise levels on California vs ML FAR.
    """
    validate_sensor_data(sensor_df)
    if level not in NOISE_PROFILES:
        raise ValueError(f"Unknown noise level '{level}'. Choose from {list(NOISE_PROFILES)}.")

    params = NOISE_PROFILES[level]
    rng = np.random.default_rng(seed)
    noisy = sensor_df.copy()
    n = len(noisy)

    # 1. Additive Gaussian measurement noise
    noisy["occupancy_pct"] = np.clip(
        noisy["occupancy_pct"] + rng.normal(0.0, params["occ_std"], size=n), 0.0, 100.0
    )
    noisy["speed_kmh"] = np.clip(
        noisy["speed_kmh"] + rng.normal(0.0, params["speed_std"], size=n), 0.0, 130.0
    )
    noisy["flow_vph"] = np.clip(
        noisy["flow_vph"] * (1.0 + rng.normal(0.0, params["flow_rel_std"], size=n)), 0.0, 10000.0
    )

    # 2. Random short-lived loop-detector spikes (challenging for California Original)
    spike_mask = rng.random(n) < params["spike_prob"]
    noisy.loc[spike_mask, "occupancy_pct"] = np.clip(
        noisy.loc[spike_mask, "occupancy_pct"] + rng.uniform(10.0, 22.0, size=int(spike_mask.sum())),
        0.0,
        100.0,
    )

    # 3. Packet dropout followed by per-station forward-fill recovery
    dropout_mask = rng.random(n) < params["dropout_prob"]
    if dropout_mask.any():
        noisy.loc[dropout_mask, ["occupancy_pct", "speed_kmh", "flow_vph"]] = np.nan
        noisy = noisy.sort_values(["scenario_id", "station_id", "timestamp"])
        for col in ("occupancy_pct", "speed_kmh", "flow_vph"):
            noisy[col] = noisy.groupby(["scenario_id", "station_id"])[col].ffill().bfill()

    noisy["occupancy_pct"] = noisy["occupancy_pct"].round(2)
    noisy["speed_kmh"] = noisy["speed_kmh"].round(2)
    noisy["flow_vph"] = noisy["flow_vph"].round(2)
    noisy["is_noisy"] = 1

    validate_sensor_data(noisy)
    return noisy
