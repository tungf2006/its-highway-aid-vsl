"""Batch processor converting TV 1 SUMO E1 XML + metadata handoff into Data Contract CSVs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, STATION_PAIRS
from src.common.schemas import validate_ground_truth, validate_sensor_data
from src.tv2_sensor_pipeline.ground_truth import build_ground_truth, locate_pair_for_position
from src.tv2_sensor_pipeline.noise_injector import (
    NOISE_PROFILES,
    inject_sensor_noise,
    smooth_sensor_data,
)
from src.tv2_sensor_pipeline.parser import parse_e1_xml

DEFAULT_HANDOFF_DIR: Path = RAW_DATA_DIR / "sumo_scenarios" / "handoff"
_XML_SUFFIX: str = "_e1_output.xml"
_META_SUFFIX: str = "_incident_metadata.json"


def discover_sumo_handoff_pairs(raw_dir: Path | str) -> list[tuple[str, Path, Path]]:
    """Discover matching (scenario_id, e1_xml_path, metadata_json_path) tuples in raw_dir."""
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"SUMO raw handoff directory not found: {root}")

    xml_files = sorted(root.glob(f"*{_XML_SUFFIX}"))
    if not xml_files:
        raise FileNotFoundError(f"No '*{_XML_SUFFIX}' files found in {root}")

    pairs: list[tuple[str, Path, Path]] = []
    for xml_path in xml_files:
        scenario_id = xml_path.name[: -len(_XML_SUFFIX)]
        meta_path = root / f"{scenario_id}{_META_SUFFIX}"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Missing matching metadata JSON for scenario {scenario_id!r}: {meta_path}"
            )
        pairs.append((scenario_id, xml_path, meta_path))
    return pairs


def load_incident_event_from_metadata(meta_path: Path | str) -> dict[str, Any] | None:
    """Load an incident event dict from TV 1 metadata JSON, or None for no-incident baselines."""
    path = Path(meta_path)
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    incident_type = str(data.get("incident_type", "none"))
    if incident_type == "none" or data.get("position_m") is None:
        return None
    return {
        "scenario_id": str(data["scenario_id"]),
        "incident_id": str(data["incident_id"]),
        "incident_type": incident_type,
        "position_m": float(data["position_m"]),
        "start_t": int(data["start_t"]),
        "end_t": int(data["end_t"]),
    }


def detect_compression_wave_events(
    sensor_df: pd.DataFrame,
    incident_events: Sequence[Mapping[str, Any]] = (),
    occ_threshold_pct: float = 18.0,
    max_occ_diff_pct: float = 8.0,
    min_duration_steps: int = 2,
) -> list[dict[str, Any]]:
    """Detect non-incident compression wave windows where both stations in a pair spike together.

    Compression waves caused by slow trucks hogging the left lane raise both upstream and
    downstream occupancy simultaneously (small |occ_up - occ_down|) outside active incidents.
    """
    validate_sensor_data(sensor_df)

    incident_ranges: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for ev in incident_events:
        sc_id = str(ev["scenario_id"])
        pair_id = str(ev["pair_id"]) if ev.get("pair_id") else locate_pair_for_position(ev["position_m"])
        incident_ranges.setdefault((sc_id, pair_id), []).append((int(ev["start_t"]), int(ev["end_t"])))

    wave_events: list[dict[str, Any]] = []
    for scenario_id, sc_df in sensor_df.groupby("scenario_id", sort=True):
        piv = sc_df.pivot(index="timestamp", columns="station_id", values="occupancy_pct").sort_index()
        timestamps = [int(t) for t in piv.index.tolist()]

        for pair_id, up_st, down_st in STATION_PAIRS:
            if up_st not in piv.columns or down_st not in piv.columns:
                continue

            pair_inc_ranges = incident_ranges.get((str(scenario_id), pair_id), [])
            active_run: list[int] = []
            for ts in timestamps:
                raw_up = piv.at[ts, up_st]
                raw_down = piv.at[ts, down_st]
                if pd.isna(raw_up) or pd.isna(raw_down):
                    is_wave_tick = False
                else:
                    occ_up = float(raw_up)
                    occ_down = float(raw_down)
                    is_inc = any(start_t <= ts <= end_t for start_t, end_t in pair_inc_ranges)
                    is_wave_tick = (
                        not is_inc
                        and occ_up >= occ_threshold_pct
                        and occ_down >= occ_threshold_pct
                        and abs(occ_up - occ_down) <= max_occ_diff_pct
                    )
                if is_wave_tick:
                    active_run.append(ts)
                else:
                    if len(active_run) >= min_duration_steps:
                        wave_events.append(
                            {
                                "scenario_id": str(scenario_id),
                                "pair_id": pair_id,
                                "start_t": active_run[0],
                                "end_t": active_run[-1],
                            }
                        )
                    active_run = []

            if len(active_run) >= min_duration_steps:
                wave_events.append(
                    {
                        "scenario_id": str(scenario_id),
                        "pair_id": pair_id,
                        "start_t": active_run[0],
                        "end_t": active_run[-1],
                    }
                )
    return wave_events


def process_sumo_batch(
    raw_dir: Path | str = DEFAULT_HANDOFF_DIR,
    output_dir: Path | str = PROCESSED_DATA_DIR,
    noise_levels: Sequence[str] = ("low", "medium", "high"),
    smooth_method: str | None = None,
    smooth_window: int = 5,
    smooth_alpha: float = 0.35,
    seed: int = 42,
) -> dict[str, Path]:
    """Parse all TV 1 SUMO E1 XML/JSON pairs into validated sensor_data and ground_truth CSVs."""
    for lvl in noise_levels:
        if lvl not in NOISE_PROFILES:
            raise ValueError(f"Unknown noise level: {lvl!r}. Expected one of {sorted(NOISE_PROFILES)}")

    pairs = discover_sumo_handoff_pairs(raw_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    sensor_frames: list[pd.DataFrame] = []
    incident_events: list[dict[str, Any]] = []
    for scenario_id, xml_path, meta_path in pairs:
        sensor_frames.append(parse_e1_xml(xml_path, scenario_id=scenario_id))
        event = load_incident_event_from_metadata(meta_path)
        if event is not None:
            incident_events.append(event)

    clean_df = pd.concat(sensor_frames, ignore_index=True)
    validate_sensor_data(clean_df)

    wave_events = detect_compression_wave_events(clean_df, incident_events=incident_events)
    gt_df = build_ground_truth(clean_df, incident_events=incident_events, wave_events=wave_events)
    validate_ground_truth(gt_df)

    outputs: dict[str, Path] = {}
    sensor_path = out_root / "sensor_data.csv"
    gt_path = out_root / "ground_truth.csv"
    clean_df.to_csv(sensor_path, index=False)
    gt_df.to_csv(gt_path, index=False)
    outputs["sensor_data"] = sensor_path
    outputs["ground_truth"] = gt_path

    for lvl in noise_levels:
        noisy_df = inject_sensor_noise(clean_df, level=lvl, seed=seed)
        noisy_path = out_root / f"sensor_data_noisy_{lvl}.csv"
        noisy_df.to_csv(noisy_path, index=False)
        outputs[f"sensor_data_noisy_{lvl}"] = noisy_path

        if smooth_method is not None:
            smoothed_df = smooth_sensor_data(
                noisy_df,
                method=smooth_method,
                window=smooth_window,
                alpha=smooth_alpha,
            )
            smooth_path = out_root / f"sensor_data_smoothed_{lvl}.csv"
            smoothed_df.to_csv(smooth_path, index=False)
            outputs[f"sensor_data_smoothed_{lvl}"] = smooth_path

    return outputs


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for TV 2 batch SUMO XML -> Data Contract CSV processing."""
    parser = argparse.ArgumentParser(description="Process TV 1 SUMO handoff XMLs into Data Contract CSVs.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_HANDOFF_DIR,
        help="Directory containing *_e1_output.xml and *_incident_metadata.json files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory where validated CSV outputs will be written.",
    )
    parser.add_argument(
        "--noise-levels",
        nargs="*",
        default=["low", "medium", "high"],
        help="Noise levels to generate (subset of low, medium, high).",
    )
    parser.add_argument(
        "--smooth",
        type=str,
        default=None,
        help="Optional smoothing method applied to noisy outputs (median, ema, median_ema).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic noise.")
    args = parser.parse_args(argv)

    outputs = process_sumo_batch(
        raw_dir=args.raw_dir,
        output_dir=args.out_dir,
        noise_levels=args.noise_levels,
        smooth_method=args.smooth,
        seed=args.seed,
    )
    print(f"Generated {len(outputs)} validated CSV file(s) in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
