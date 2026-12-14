"""Core shared configuration, Data Contract validators, interfaces, and mock datasets."""

from src.common.config import (
    CONFIG_PATH,
    DATA_DIR,
    OUTPUT_DATA_DIR,
    PAIR_IDS,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SAMPLING_INTERVAL_S,
    SPEED_LIMIT_KMH,
    STATION_IDS,
    STATION_PAIRS,
    STATION_POSITIONS_M,
    load_config,
)
from src.common.interfaces import BaseIncidentDetector, BaseVSLController
from src.common.mock_data import (
    DEFAULT_MOCK_SCENARIOS,
    MockScenarioSpec,
    generate_mock_datasets,
    save_mock_datasets,
)
from src.common.schemas import (
    GROUND_TRUTH_COLUMNS,
    PREDICTION_COLUMNS,
    SENSOR_COLUMNS,
    VSL_COMPARISON_COLUMNS,
    validate_ground_truth,
    validate_predictions,
    validate_sensor_data,
    validate_vsl_comparison,
)

__all__ = [
    "PROJECT_ROOT",
    "CONFIG_PATH",
    "DATA_DIR",
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "OUTPUT_DATA_DIR",
    "SAMPLING_INTERVAL_S",
    "SPEED_LIMIT_KMH",
    "STATION_IDS",
    "STATION_POSITIONS_M",
    "STATION_PAIRS",
    "PAIR_IDS",
    "load_config",
    "SENSOR_COLUMNS",
    "GROUND_TRUTH_COLUMNS",
    "PREDICTION_COLUMNS",
    "VSL_COMPARISON_COLUMNS",
    "validate_sensor_data",
    "validate_ground_truth",
    "validate_predictions",
    "validate_vsl_comparison",
    "BaseIncidentDetector",
    "BaseVSLController",
    "MockScenarioSpec",
    "DEFAULT_MOCK_SCENARIOS",
    "generate_mock_datasets",
    "save_mock_datasets",
]
