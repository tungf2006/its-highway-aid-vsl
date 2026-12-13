"""Physically-grounded Mock Data Generator for parallel 5-member development.

Allows TV 2, TV 3, TV 4, and TV 5 to develop, unit-test, and run the TMC Dashboard
immediately on Day 1 before TV 1 completes full SUMO runs.

Run:
    python -m src.common.mock_data
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import (
    OUTPUT_DATA_DIR,
    PROCESSED_DATA_DIR,
    STATION_IDS,
    STATION_PAIRS,
    STATION_POSITIONS_M,
)
from src.common.schemas import (
    GROUND_TRUTH_COLUMNS,
    SENSOR_COLUMNS,
    VSL_COMPARISON_COLUMNS,
    validate_ground_truth,
    validate_sensor_data,
    validate_vsl_comparison,
)


@dataclass(frozen=True)
class MockScenarioSpec:
    scenario_id: str
    base_flow_vph: float
    base_speed_kmh: float
    base_occ_pct: float
    incident_id: str
    incident_type: str
    incident_pair_idx: int
    incident_start_t: int
    incident_end_t: int
    severity_occ_delta: float
    has_vn_bad_behavior: bool
    wave_start_t: int | None = None
    wave_origin_station_idx: int | None = None


DEFAULT_MOCK_SCENARIOS: list[MockScenarioSpec] = [
    MockScenarioSpec(
        scenario_id="vn_standard_medium_acc2",
        base_flow_vph=3600.0,
        base_speed_kmh=94.0,
        base_occ_pct=13.0,
        incident_id="INC_001",
        incident_type="accident_2lanes",
        incident_pair_idx=5,  # P05: S05 -> S06 (3000m - 3500m)
        incident_start_t=900,
        incident_end_t=2100,
        severity_occ_delta=36.0,
        has_vn_bad_behavior=False,
    ),
    MockScenarioSpec(
        scenario_id="vn_bad_high_acc2",
        base_flow_vph=5000.0,
        base_speed_kmh=86.0,
        base_occ_pct=18.0,
        incident_id="INC_002",
        incident_type="accident_2lanes",
        incident_pair_idx=4,  # P04: S04 -> S05 (2500m - 3000m)
        incident_start_t=1200,
        incident_end_t=2400,
        severity_occ_delta=40.0,
        has_vn_bad_behavior=True,
        wave_start_t=420,  # Compression wave from slow left-lane trucks before incident
        wave_origin_station_idx=8,
    ),
    MockScenarioSpec(
        scenario_id="vn_bad_low_brk1",
        base_flow_vph=2100.0,
        base_speed_kmh=98.0,
        base_occ_pct=8.5,
        incident_id="INC_003",
        incident_type="breakdown_1lane",
        incident_pair_idx=7,  # P07: S07 -> S08 (4000m - 4500m)
        incident_start_t=1500,
        incident_end_t=2400,
        severity_occ_delta=19.0,
        has_vn_bad_behavior=True,
    ),
]


def generate_mock_datasets(
    duration_s: int = 3600,
    interval_s: int = 30,
    seed: int = 42,
    scenarios: list[MockScenarioSpec] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate schema-validated sensor_data, ground_truth, and vsl_comparison DataFrames."""
    rng = np.random.default_rng(seed)
    specs = scenarios if scenarios is not None else DEFAULT_MOCK_SCENARIOS
    timestamps = list(range(interval_s, duration_s + 1, interval_s))

    sensor_rows: list[dict] = []
    gt_rows: list[dict] = []

    for spec in specs:
        up_idx = spec.incident_pair_idx
        down_idx = spec.incident_pair_idx + 1

        for t in timestamps:
            in_incident = spec.incident_start_t <= t <= spec.incident_end_t
            elapsed_inc = max(0, t - spec.incident_start_t) if in_incident else 0
            # Smooth congestion ramp-up over 90s and discharge over 120s after clearance
            if in_incident:
                inc_factor = min(1.0, (elapsed_inc + 30) / 90.0)
            elif t > spec.incident_end_t and (t - spec.incident_end_t) <= 150:
                inc_factor = max(0.0, 1.0 - (t - spec.incident_end_t) / 150.0)
            else:
                inc_factor = 0.0

            # Compression wave from slow left-lane truck traveling upstream (1 station / 90s)
            wave_station_idx: int | None = None
            if spec.wave_start_t is not None and spec.wave_origin_station_idx is not None:
                dt_wave = t - spec.wave_start_t
                if 0 <= dt_wave < 270:
                    wave_station_idx = spec.wave_origin_station_idx - (dt_wave // 90)

            for s_idx, station_id in enumerate(STATION_IDS):
                occ = spec.base_occ_pct + float(rng.normal(0.0, 1.1))
                speed = spec.base_speed_kmh + float(rng.normal(0.0, 2.5))
                flow = spec.base_flow_vph + float(rng.normal(0.0, 140.0))
                emg_flow = 0.0

                # Incident signature: upstream occupancy rises sharply, downstream starves
                if inc_factor > 0.0:
                    if s_idx == up_idx:
                        occ += spec.severity_occ_delta * inc_factor
                        speed -= 58.0 * inc_factor
                        flow -= 0.42 * spec.base_flow_vph * inc_factor
                        if spec.has_vn_bad_behavior:
                            emg_flow = float(max(0.0, 260.0 * inc_factor + rng.normal(0.0, 25.0)))
                    elif s_idx == up_idx - 1 and elapsed_inc >= 180 and spec.severity_occ_delta >= 30:
                        # Queue spillback 500 m upstream
                        spill = min(1.0, (elapsed_inc - 150) / 180.0)
                        occ += 0.55 * spec.severity_occ_delta * spill
                        speed -= 34.0 * spill
                        if spec.has_vn_bad_behavior:
                            emg_flow = float(max(0.0, 150.0 * spill + rng.normal(0.0, 20.0)))
                    elif s_idx == down_idx:
                        occ -= min(spec.base_occ_pct * 0.65, 9.0) * inc_factor
                        speed += 6.0 * inc_factor
                        flow -= 0.45 * spec.base_flow_vph * inc_factor

                # Compression wave pulse (transient spike moving upstream)
                if wave_station_idx is not None and s_idx == wave_station_idx:
                    occ += 13.5
                    speed -= 22.0

                sensor_rows.append(
                    {
                        "scenario_id": spec.scenario_id,
                        "timestamp": int(t),
                        "station_id": station_id,
                        "position_m": STATION_POSITIONS_M[station_id],
                        "flow_vph": round(float(np.clip(flow, 0.0, 9000.0)), 2),
                        "speed_kmh": round(float(np.clip(speed, 5.0, 120.0)), 2),
                        "occupancy_pct": round(float(np.clip(occ, 0.5, 95.0)), 2),
                        "emergency_lane_flow_vph": round(float(max(0.0, emg_flow)), 2),
                        "is_noisy": 1,
                    }
                )

            for p_idx, (pair_id, up_s, down_s) in enumerate(STATION_PAIRS):
                is_inc = int(in_incident and p_idx == spec.incident_pair_idx)
                is_wave = int(wave_station_idx is not None and p_idx == wave_station_idx)
                gt_rows.append(
                    {
                        "scenario_id": spec.scenario_id,
                        "timestamp": int(t),
                        "pair_id": pair_id,
                        "upstream_station": up_s,
                        "downstream_station": down_s,
                        "is_incident": is_inc,
                        "incident_id": spec.incident_id if is_inc else "",
                        "incident_type": spec.incident_type if is_inc else "none",
                        "incident_start_t": spec.incident_start_t if is_inc else -1,
                        "incident_end_t": spec.incident_end_t if is_inc else -1,
                        "is_compression_wave": is_wave,
                    }
                )

    sensor_df = pd.DataFrame(sensor_rows, columns=SENSOR_COLUMNS)
    gt_df = pd.DataFrame(gt_rows, columns=GROUND_TRUTH_COLUMNS)
    vsl_df = _generate_mock_vsl_comparison(timestamps, rng)

    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)
    validate_vsl_comparison(vsl_df)
    return sensor_df, gt_df, vsl_df


def _generate_mock_vsl_comparison(
    timestamps: list[int], rng: np.random.Generator
) -> pd.DataFrame:
    """Create mock No-VSL vs VSL comparison on scenario `vn_bad_high_acc2`."""
    rows: list[dict] = []
    scenario_id = "vn_bad_high_acc2"
    inc_start, inc_end = 1200, 2400

    for vsl_enabled in (0, 1):
        cum_delay = 0.0
        for t in timestamps:
            active_inc = inc_start <= t <= inc_end
            vsl_active = bool(vsl_enabled == 1 and (inc_start + 60) <= t <= (inc_end + 60))

            for s_idx, station_id in enumerate(STATION_IDS):
                posted = 100.0
                if vsl_active:
                    if s_idx == 4:
                        posted = 60.0
                    elif s_idx in (2, 3):
                        posted = 80.0

                if active_inc and s_idx in (3, 4):
                    if vsl_enabled == 0:
                        mean_spd = 26.0 + float(rng.normal(0.0, 4.0))
                        queue_m = 420.0 if s_idx == 4 else 210.0
                        hard_brakes = int(max(0, rng.poisson(9)))
                        step_delay = 0.95
                    else:
                        mean_spd = 46.0 + float(rng.normal(0.0, 2.5))
                        queue_m = 270.0 if s_idx == 4 else 95.0
                        hard_brakes = int(max(0, rng.poisson(4)))
                        step_delay = 0.68
                else:
                    target = min(posted, 88.0)
                    mean_spd = target + float(rng.normal(0.0, 2.0))
                    queue_m = 0.0
                    hard_brakes = int(rng.poisson(1))
                    step_delay = 0.04

                cum_delay += step_delay / len(STATION_IDS)
                rows.append(
                    {
                        "scenario_id": scenario_id,
                        "vsl_enabled": vsl_enabled,
                        "timestamp": int(t),
                        "station_id": station_id,
                        "posted_speed_kmh": posted,
                        "mean_speed_kmh": round(float(np.clip(mean_spd, 8.0, 110.0)), 2),
                        "queue_length_m": round(float(max(0.0, queue_m + rng.normal(0.0, 10.0))) if queue_m > 0 else 0.0, 1),
                        "total_delay_veh_hr": round(cum_delay, 3),
                        "hard_braking_count": hard_brakes,
                    }
                )

    return pd.DataFrame(rows, columns=VSL_COMPARISON_COLUMNS)


def save_mock_datasets(
    processed_dir: Path = PROCESSED_DATA_DIR,
    output_dir: Path = OUTPUT_DATA_DIR,
) -> tuple[Path, Path, Path]:
    """Generate and persist mock datasets to standard Data Contract paths."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    sensor_df, gt_df, vsl_df = generate_mock_datasets()

    sensor_path = processed_dir / "sensor_data.csv"
    gt_path = processed_dir / "ground_truth.csv"
    vsl_path = output_dir / "vsl_comparison.csv"

    sensor_df.to_csv(sensor_path, index=False)
    gt_df.to_csv(gt_path, index=False)
    vsl_df.to_csv(vsl_path, index=False)
    return sensor_path, gt_path, vsl_path


if __name__ == "__main__":
    s_path, g_path, v_path = save_mock_datasets()
    print(f"[OK] Mock sensor_data saved to:    {s_path}")
    print(f"[OK] Mock ground_truth saved to:   {g_path}")
    print(f"[OK] Mock vsl_comparison saved to: {v_path}")
