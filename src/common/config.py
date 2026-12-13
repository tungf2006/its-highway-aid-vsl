"""Central configuration loader (Single Source of Truth)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "highway_config.yaml"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DATA_DIR = DATA_DIR / "outputs"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load highway and algorithm parameters from YAML."""
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


_CFG = load_config()
_NUM_STATIONS = int(_CFG["sensors"]["num_stations"])
_START_M = int(_CFG["sensors"]["start_m"])
_SPACING_M = int(_CFG["sensors"]["spacing_m"])

STATION_IDS: list[str] = [f"S{i:02d}" for i in range(_NUM_STATIONS)]
STATION_POSITIONS_M: dict[str, int] = {
    f"S{i:02d}": _START_M + i * _SPACING_M for i in range(_NUM_STATIONS)
}
STATION_PAIRS: list[tuple[str, str, str]] = [
    (f"P{i:02d}", STATION_IDS[i], STATION_IDS[i + 1])
    for i in range(_NUM_STATIONS - 1)
]
PAIR_IDS: list[str] = [p[0] for p in STATION_PAIRS]
