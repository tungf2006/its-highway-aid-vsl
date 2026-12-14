"""TV 2 Sensor Pipeline: SUMO E1 XML parsing, bounded noise injection, and ground-truth generation."""

from src.tv2_sensor_pipeline.ground_truth import build_ground_truth, locate_pair_for_position
from src.tv2_sensor_pipeline.noise_injector import NOISE_PROFILES, inject_sensor_noise
from src.tv2_sensor_pipeline.parser import parse_e1_xml

__all__ = [
    "NOISE_PROFILES",
    "build_ground_truth",
    "inject_sensor_noise",
    "locate_pair_for_position",
    "parse_e1_xml",
]
