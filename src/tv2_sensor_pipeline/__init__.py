"""TV 2 Sensor Pipeline: SUMO E1 XML parsing, bounded noise injection, and ground-truth generation."""

from src.tv2_sensor_pipeline.ground_truth import build_ground_truth, locate_pair_for_position
from src.tv2_sensor_pipeline.noise_injector import (
    NOISE_PROFILES,
    SMOOTH_METHODS,
    inject_sensor_noise,
    smooth_sensor_data,
)
from src.tv2_sensor_pipeline.parser import parse_e1_xml
from src.tv2_sensor_pipeline.video_virtual_loop import (
    FrameDetection,
    VirtualLoopAggregator,
    VirtualLoopZone,
    extract_virtual_loop_csv_from_video,
)

__all__ = [
    "FrameDetection",
    "NOISE_PROFILES",
    "SMOOTH_METHODS",
    "VirtualLoopAggregator",
    "VirtualLoopZone",
    "build_ground_truth",
    "extract_virtual_loop_csv_from_video",
    "inject_sensor_noise",
    "locate_pair_for_position",
    "parse_e1_xml",
    "smooth_sensor_data",
]
