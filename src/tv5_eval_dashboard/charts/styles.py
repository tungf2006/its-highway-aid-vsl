"""Shared station lookup constants for TV5 Plotly chart builders."""

from __future__ import annotations

from src.common.config import STATION_IDS, STATION_PAIRS, STATION_POSITIONS_M

STATION_DISPLAY_LABELS: dict[str, str] = {
    sid: f"{sid} ({STATION_POSITIONS_M[sid] / 1000.0:.1f} km)" for sid in STATION_IDS
}
PAIR_STATION_LOOKUP: dict[str, tuple[str, str]] = {
    pair_id: (up_s, down_s) for pair_id, up_s, down_s in STATION_PAIRS
}

__all__ = ["PAIR_STATION_LOOKUP", "STATION_DISPLAY_LABELS"]
