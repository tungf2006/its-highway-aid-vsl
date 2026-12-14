"""Single Source of Truth configuration loader and highway geometry constants."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "highway_config.yaml"

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
OUTPUT_DATA_DIR: Path = DATA_DIR / "outputs"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load the YAML configuration file (defaults to configs/highway_config.yaml)."""
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must deserialize to a mapping: {cfg_path}")
    return data


_DEFAULT_CFG = load_config()
_SENSORS_CFG = _DEFAULT_CFG["sensors"]
_HIGHWAY_CFG = _DEFAULT_CFG["highway"]

NUM_STATIONS: int = int(_SENSORS_CFG["num_stations"])
SENSOR_START_M: int = int(_SENSORS_CFG["start_m"])
SENSOR_SPACING_M: int = int(_SENSORS_CFG["spacing_m"])
SAMPLING_INTERVAL_S: int = int(_SENSORS_CFG["sampling_interval_s"])
SPEED_LIMIT_KMH: float = float(_HIGHWAY_CFG["speed_limit_kmh"])

STATION_IDS: list[str] = [f"S{idx:02d}" for idx in range(NUM_STATIONS)]
STATION_POSITIONS_M: dict[str, int] = {
    station_id: SENSOR_START_M + idx * SENSOR_SPACING_M
    for idx, station_id in enumerate(STATION_IDS)
}
STATION_PAIRS: list[tuple[str, str, str]] = [
    (f"P{idx:02d}", STATION_IDS[idx], STATION_IDS[idx + 1])
    for idx in range(NUM_STATIONS - 1)
]
PAIR_IDS: list[str] = [pair_id for pair_id, _up, _down in STATION_PAIRS]
