"""Shared configuration, Data Contract schemas, interfaces, and mock data generator."""

from src.common.config import (
    PROJECT_ROOT,
    DATA_DIR,
    STATION_IDS,
    STATION_POSITIONS_M,
    STATION_PAIRS,
    load_config,
)
from src.common.interfaces import BaseIncidentDetector, BaseVSLController
from src.common.schemas import (
    SENSOR_COLUMNS,
    GROUND_TRUTH_COLUMNS,
    PREDICTION_COLUMNS,
    VSL_COMPARISON_COLUMNS,
    validate_sensor_data,
    validate_ground_truth,
    validate_predictions,
    validate_vsl_comparison,
)

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "STATION_IDS",
    "STATION_POSITIONS_M",
    "STATION_PAIRS",
    "load_config",
    "BaseIncidentDetector",
    "BaseVSLController",
    "SENSOR_COLUMNS",
    "GROUND_TRUTH_COLUMNS",
    "PREDICTION_COLUMNS",
    "VSL_COMPARISON_COLUMNS",
    "validate_sensor_data",
    "validate_ground_truth",
    "validate_predictions",
    "validate_vsl_comparison",
]
