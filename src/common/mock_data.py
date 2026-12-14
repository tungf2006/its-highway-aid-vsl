"""Deterministic physical mock dataset generator for Vietnam Expressway AID & VSL."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import (
    OUTPUT_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLING_INTERVAL_S,
    STATION_IDS,
    STATION_PAIRS,
    STATION_POSITIONS_M,
    load_config,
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
    """Specification for a synthetic Vietnam expressway traffic scenario."""

    scenario_id: str
    behavior: str
    demand_level: str
    base_flow_vph: float
    base_speed_kmh: float
    base_occ_pct: float
    incident_id: str
    incident_type: str
    incident_pair_id: str
    incident_start_t: int
    incident_end_t: int
    has_compression_wave: bool = False
    wave_origin_station_idx: int = 9
    wave_start_t: int = 600
    has_emergency_violators: bool = False


DEFAULT_MOCK_SCENARIOS: list[MockScenarioSpec] = [
    MockScenarioSpec(
        scenario_id="vn_standard_medium_acc2",
        behavior="vn_standard",
        demand_level="medium",
        base_flow_vph=3600.0,
        base_speed_kmh=92.0,
        base_occ_pct=13.5,
        incident_id="INC_001",
        incident_type="accident_2lanes",
        incident_pair_id="P04",
        incident_start_t=1200,
        incident_end_t=2100,
        has_compression_wave=False,
        has_emergency_violators=False,
    ),
    MockScenarioSpec(
        scenario_id="vn_bad_high_acc2",
        behavior="vn_bad",
        demand_level="high",
        base_flow_vph=5200.0,
        base_speed_kmh=84.0,
        base_occ_pct=16.5,
        incident_id="INC_002",
        incident_type="accident_2lanes",
        incident_pair_id="P05",
        incident_start_t=1500,
        incident_end_t=2400,
        has_compression_wave=True,
        wave_origin_station_idx=9,
        wave_start_t=600,
        has_emergency_violators=True,
    ),
    MockScenarioSpec(
        scenario_id="vn_bad_low_brk1",
        behavior="vn_bad",
        demand_level="low",
        base_flow_vph=1800.0,
        base_speed_kmh=96.0,
        base_occ_pct=9.0,
        incident_id="INC_003",
        incident_type="breakdown_1lane",
        incident_pair_id="P02",
        incident_start_t=900,
        incident_end_t=1800,
        has_compression_wave=False,
        has_emergency_violators=True,
    ),
]


def _wave_window_for_station(
    spec: MockScenarioSpec, station_idx: int, interval_s: int
) -> tuple[int, int] | None:
    """Return [start_t, end_t] when an upstream-traveling slow-truck wave hits station_idx."""
    if not spec.has_compression_wave:
        return None
    min_station_idx = 3
    if station_idx > spec.wave_origin_station_idx or station_idx < min_station_idx:
        return None
    hops_upstream = spec.wave_origin_station_idx - station_idx
    step_delay_s = 2 * interval_s  # 60s per 500m segment (~30 km/h backward wave speed)
    start_t = spec.wave_start_t + hops_upstream * step_delay_s
    end_t = start_t + interval_s  # 2 consecutive intervals (60s pulse)
    return (start_t, end_t)


def _generate_scenario_sensor_and_gt(
    spec: MockScenarioSpec,
    timestamps: list[int],
    interval_s: int,
    rng: np.random.Generator,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    sensor_rows: list[dict[str, object]] = []
    gt_rows: list[dict[str, object]] = []

    inc_k = int(spec.incident_pair_id[1:])
    is_acc2 = spec.incident_type == "accident_2lanes"

    for ts in timestamps:
        for s_idx, sid in enumerate(STATION_IDS):
            # Baseline traffic with mild realistic stochastic fluctuations
            occ = spec.base_occ_pct + float(rng.normal(0.0, 0.55))
            speed = spec.base_speed_kmh + float(rng.normal(0.0, 1.4))
            flow = spec.base_flow_vph + float(rng.normal(0.0, 75.0))

            # 1. Upstream-propagating slow-truck compression wave (VN bad driving)
            wave_win = _wave_window_for_station(spec, s_idx, interval_s)
            if wave_win is not None and wave_win[0] <= ts <= wave_win[1]:
                occ += 18.0 + float(rng.normal(0.0, 0.6))
                speed -= 28.0 + float(rng.normal(0.0, 1.2))
                flow *= 0.88

            # 2. Real incident congestion upstream & capacity starvation downstream
            if spec.incident_start_t <= ts <= spec.incident_end_t:
                elapsed = ts - spec.incident_start_t
                ramp_up = min(1.0, (elapsed + 2 * interval_s) / (3 * interval_s))
                ramp_down = min(1.0, (elapsed + interval_s) / (3 * interval_s))

                if is_acc2:
                    if s_idx == inc_k:
                        occ += 28.5 * ramp_up
                        speed -= 52.0 * ramp_up
                        flow *= 1.0 - 0.52 * ramp_up
                    elif s_idx == inc_k - 1:
                        spill = min(1.0, max(0.0, (elapsed - 180) / 300.0))
                        occ += 5.5 * spill
                        speed -= 12.0 * spill
                        flow *= 1.0 - 0.15 * spill
                    elif s_idx == inc_k + 1:
                        occ *= 1.0 - 0.52 * ramp_down
                        speed += 4.5 * ramp_down
                        flow *= 1.0 - 0.52 * ramp_down
                    elif s_idx == inc_k + 2:
                        occ *= 1.0 - 0.42 * ramp_down
                        speed += 3.0 * ramp_down
                        flow *= 1.0 - 0.42 * ramp_down
                else:  # breakdown_1lane
                    if s_idx == inc_k:
                        occ += 20.5 * ramp_up
                        speed -= 38.0 * ramp_up
                        flow *= 1.0 - 0.30 * ramp_up
                    elif s_idx == inc_k - 1:
                        spill = min(1.0, max(0.0, (elapsed - 240) / 300.0))
                        occ += 3.0 * spill
                        speed -= 6.0 * spill
                    elif s_idx == inc_k + 1:
                        occ *= 1.0 - 0.48 * ramp_down
                        speed += 3.0 * ramp_down
                        flow *= 1.0 - 0.30 * ramp_down
                    elif s_idx == inc_k + 2:
                        occ *= 1.0 - 0.38 * ramp_down
                        speed += 2.0 * ramp_down
                        flow *= 1.0 - 0.25 * ramp_down
            elif spec.incident_end_t < ts <= spec.incident_end_t + 2 * interval_s:
                # Smooth post-incident clearance recovery
                decay = max(0.0, 1.0 - (ts - spec.incident_end_t) / (3 * interval_s))
                if s_idx == inc_k:
                    occ += 6.0 * decay
                    speed -= 10.0 * decay

            occ = float(np.clip(occ, 0.5, 98.0))
            speed = float(np.clip(speed, 8.0, 120.0))
            flow = float(max(0.0, flow))

            # 3. Vietnam emergency-lane (shoulder) violators during upstream congestion
            if spec.has_emergency_violators and occ > spec.base_occ_pct + 7.5:
                congestion_ratio = min(1.0, (occ - spec.base_occ_pct) / 25.0)
                emg_flow = float(
                    max(
                        0.0,
                        0.08 * spec.base_flow_vph * congestion_ratio
                        + float(rng.uniform(10.0, 35.0)),
                    )
                )
            else:
                emg_flow = 0.0

            sensor_rows.append(
                {
                    "scenario_id": spec.scenario_id,
                    "timestamp": int(ts),
                    "station_id": sid,
                    "position_m": int(STATION_POSITIONS_M[sid]),
                    "flow_vph": round(flow, 2),
                    "speed_kmh": round(speed, 2),
                    "occupancy_pct": round(occ, 2),
                    "emergency_lane_flow_vph": round(emg_flow, 2),
                    "is_noisy": 0,
                }
            )

        # Ground truth per consecutive station pair P00..P09
        for pair_idx, (pair_id, up_s, down_s) in enumerate(STATION_PAIRS):
            in_incident = (
                pair_id == spec.incident_pair_id
                and spec.incident_start_t <= ts <= spec.incident_end_t
            )
            down_wave = _wave_window_for_station(spec, pair_idx + 1, interval_s)
            up_wave = _wave_window_for_station(spec, pair_idx, interval_s)
            in_wave = (
                not in_incident
                and down_wave is not None
                and up_wave is not None
                and down_wave[0] <= ts <= up_wave[1]
            )
            gt_rows.append(
                {
                    "scenario_id": spec.scenario_id,
                    "timestamp": int(ts),
                    "pair_id": pair_id,
                    "upstream_station": up_s,
                    "downstream_station": down_s,
                    "is_incident": 1 if in_incident else 0,
                    "incident_id": spec.incident_id if in_incident else "",
                    "incident_type": spec.incident_type if in_incident else "none",
                    "incident_start_t": int(spec.incident_start_t) if in_incident else -1,
                    "incident_end_t": int(spec.incident_end_t) if in_incident else -1,
                    "is_compression_wave": 1 if in_wave else 0,
                }
            )

    return sensor_rows, gt_rows


def _generate_vsl_comparison(
    spec: MockScenarioSpec,
    timestamps: list[int],
    interval_s: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate paired VSL off (0) vs VSL on (1) comparison dataset per Spec §5.6.1."""
    cfg = load_config()
    vsl_cfg = cfg["vsl"]
    normal_spd = float(vsl_cfg["normal_speed_kmh"])
    u1_spd = float(vsl_cfg["upstream_1_speed_kmh"])
    u2_spd = float(vsl_cfg["upstream_2_speed_kmh"])
    u3_spd = float(vsl_cfg["upstream_3_speed_kmh"])
    max_step = float(vsl_cfg["max_step_change_kmh"])
    min_hold = int(vsl_cfg["min_hold_steps"])

    inc_k = int(spec.incident_pair_id[1:])
    detect_t = spec.incident_start_t + 2 * interval_s  # ~60s detection delay
    rows: list[dict[str, object]] = []

    for vsl_enabled in (0, 1):
        posted: dict[str, float] = {sid: normal_spd for sid in STATION_IDS}
        hold_counters: dict[str, int] = {sid: 0 for sid in STATION_IDS}
        cum_delay_veh_hr = 0.0

        for ts in timestamps:
            incident_active = spec.incident_start_t <= ts <= spec.incident_end_t
            vsl_active = bool(vsl_enabled == 1 and detect_t <= ts <= spec.incident_end_t)

            # Update VSL gantry speeds with safety step limit & hysteresis
            if vsl_enabled == 1:
                targets: dict[str, float] = {sid: normal_spd for sid in STATION_IDS}
                if vsl_active:
                    if 0 <= inc_k < len(STATION_IDS):
                        targets[STATION_IDS[inc_k]] = u1_spd
                    if inc_k - 1 >= 0:
                        targets[STATION_IDS[inc_k - 1]] = u2_spd
                    if inc_k - 2 >= 0:
                        targets[STATION_IDS[inc_k - 2]] = u3_spd

                for sid in STATION_IDS:
                    cur = posted[sid]
                    tgt = targets[sid]
                    if tgt < cur:
                        posted[sid] = max(tgt, cur - max_step)
                        hold_counters[sid] = min_hold
                    elif tgt > cur:
                        if hold_counters[sid] > 0:
                            hold_counters[sid] -= 1
                        else:
                            posted[sid] = min(tgt, cur + max_step)
                    else:
                        if cur < normal_spd:
                            hold_counters[sid] = min_hold

            # Corridor-wide incremental delay for this 30s interval (veh*hr)
            if incident_active:
                elapsed = ts - spec.incident_start_t
                intensity = min(1.0, (elapsed + interval_s) / 240.0)
                base_step_delay = 1.45 * intensity
                step_delay = base_step_delay * (0.81 if vsl_enabled == 1 else 1.0)
                step_delay += float(rng.uniform(0.02, 0.08))
            elif spec.incident_end_t < ts <= spec.incident_end_t + 3 * interval_s:
                step_delay = 0.25 * (0.78 if vsl_enabled == 1 else 1.0)
            else:
                step_delay = 0.03 + float(rng.uniform(0.0, 0.015))

            cum_delay_veh_hr = round(cum_delay_veh_hr + max(0.0, step_delay), 4)

            # Per-station metrics at timestamp ts
            for s_idx, sid in enumerate(STATION_IDS):
                p_spd = posted[sid]
                if incident_active and s_idx in (inc_k, inc_k - 1, inc_k - 2):
                    elapsed = ts - spec.incident_start_t
                    intensity = min(1.0, (elapsed + interval_s) / 240.0)
                    dist_up = inc_k - s_idx  # 0 at incident upstream, 1..2 further upstream
                    weight = {0: 1.0, 1: 0.55, 2: 0.25}[dist_up]

                    if vsl_enabled == 0:
                        mean_spd = spec.base_speed_kmh - 48.0 * intensity * weight
                        queue_m = 460.0 * intensity * weight + float(rng.uniform(5.0, 20.0))
                        hb_mean = 11.0 * intensity * weight
                    else:
                        mean_spd = min(
                            p_spd,
                            spec.base_speed_kmh - 36.0 * intensity * weight,
                        )
                        queue_m = 350.0 * intensity * weight + float(rng.uniform(3.0, 15.0))
                        hb_mean = 5.5 * intensity * weight

                    mean_spd = float(np.clip(mean_spd + float(rng.normal(0.0, 1.0)), 12.0, 115.0))
                    queue_m = float(max(0.0, queue_m))
                    hb_count = int(max(0, round(hb_mean + float(rng.normal(0.0, 0.8)))))
                else:
                    mean_spd = float(
                        np.clip(
                            min(p_spd, spec.base_speed_kmh) + float(rng.normal(0.0, 1.2)),
                            15.0,
                            115.0,
                        )
                    )
                    queue_m = 0.0
                    hb_count = 0

                rows.append(
                    {
                        "scenario_id": spec.scenario_id,
                        "vsl_enabled": int(vsl_enabled),
                        "timestamp": int(ts),
                        "station_id": sid,
                        "posted_speed_kmh": round(float(p_spd), 2),
                        "mean_speed_kmh": round(mean_spd, 2),
                        "queue_length_m": round(queue_m, 2),
                        "total_delay_veh_hr": cum_delay_veh_hr,
                        "hard_braking_count": hb_count,
                    }
                )

    vsl_df = pd.DataFrame(rows, columns=VSL_COMPARISON_COLUMNS)
    validate_vsl_comparison(vsl_df)
    return vsl_df


def generate_mock_datasets(
    duration_s: int = 3600,
    interval_s: int = SAMPLING_INTERVAL_S,
    seed: int = 42,
    scenarios: Sequence[MockScenarioSpec] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate deterministic mock sensor_data, ground_truth, and vsl_comparison DataFrames."""
    if interval_s != SAMPLING_INTERVAL_S:
        raise ValueError(
            f"interval_s must equal configured sampling interval ({SAMPLING_INTERVAL_S}s)"
        )
    if duration_s < interval_s or duration_s % interval_s != 0:
        raise ValueError(
            f"duration_s ({duration_s}) must be a positive multiple of interval_s ({interval_s})"
        )

    scenario_list = list(scenarios) if scenarios is not None else list(DEFAULT_MOCK_SCENARIOS)
    if not scenario_list:
        raise ValueError("scenarios must not be empty")

    rng = np.random.default_rng(seed)
    timestamps = list(range(interval_s, duration_s + 1, interval_s))

    all_sensor_rows: list[dict[str, object]] = []
    all_gt_rows: list[dict[str, object]] = []

    for spec in scenario_list:
        s_rows, g_rows = _generate_scenario_sensor_and_gt(spec, timestamps, interval_s, rng)
        all_sensor_rows.extend(s_rows)
        all_gt_rows.extend(g_rows)

    sensor_df = pd.DataFrame(all_sensor_rows, columns=SENSOR_COLUMNS)
    gt_df = pd.DataFrame(all_gt_rows, columns=GROUND_TRUTH_COLUMNS)

    validate_sensor_data(sensor_df)
    validate_ground_truth(gt_df)

    vsl_spec = next(
        (s for s in scenario_list if s.scenario_id == "vn_bad_high_acc2"),
        scenario_list[0],
    )
    vsl_df = _generate_vsl_comparison(vsl_spec, timestamps, interval_s, rng)

    return sensor_df, gt_df, vsl_df


def save_mock_datasets(
    processed_dir: Path = PROCESSED_DATA_DIR,
    output_dir: Path = OUTPUT_DATA_DIR,
    duration_s: int = 3600,
    interval_s: int = SAMPLING_INTERVAL_S,
    seed: int = 42,
    scenarios: Sequence[MockScenarioSpec] | None = None,
) -> tuple[Path, Path, Path]:
    """Generate and persist sensor_data.csv, ground_truth.csv, and vsl_comparison.csv."""
    proc_path = Path(processed_dir)
    out_path = Path(output_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)

    sensor_df, gt_df, vsl_df = generate_mock_datasets(
        duration_s=duration_s,
        interval_s=interval_s,
        seed=seed,
        scenarios=scenarios,
    )

    sensor_path = proc_path / "sensor_data.csv"
    gt_path = proc_path / "ground_truth.csv"
    vsl_path = out_path / "vsl_comparison.csv"

    sensor_df.to_csv(sensor_path, index=False)
    gt_df.to_csv(gt_path, index=False)
    vsl_df.to_csv(vsl_path, index=False)

    return sensor_path, gt_path, vsl_path
