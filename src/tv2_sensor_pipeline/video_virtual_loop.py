"""Sim-to-Real CCTV Virtual Loop extractor (YOLOv8 + ByteTrack -> Data Contract CSV).

Maps 2 fixed-camera Regions of Interest (Upstream ``S00`` & Downstream ``S01``)
plus an optional emergency-lane ROI into strict ``SENSOR_COLUMNS`` rows every 30s
so SUMO-tuned California #7/#8 and SUMO-trained MLP detectors can run directly
on real Vietnamese expressway CCTV videos without modifying the Data Contract.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import SAMPLING_INTERVAL_S, STATION_POSITIONS_M
from src.common.schemas import (
    MAX_SPEED_KMH,
    SENSOR_COLUMNS,
    VALID_STATION_IDS,
    validate_sensor_data,
)

# COCO vehicle classes: car (2), motorcycle (3), bus (5), truck (7)
DEFAULT_VEHICLE_CLASSES: tuple[int, ...] = (2, 3, 5, 7)


@dataclass(frozen=True)
class VirtualLoopZone:
    """Normalized [0.0, 1.0] rectangular virtual loop ROI on a fixed CCTV frame."""

    station_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    meters_per_pixel: float = 0.08
    num_lanes: int = 1

    def __post_init__(self) -> None:
        if self.station_id not in VALID_STATION_IDS:
            raise ValueError(
                f"Invalid station_id {self.station_id!r}; must be in {sorted(VALID_STATION_IDS)}"
            )
        if not (0.0 <= self.x1 < self.x2 <= 1.0):
            raise ValueError(f"Invalid horizontal ROI bounds: ({self.x1}, {self.x2})")
        if not (0.0 <= self.y1 < self.y2 <= 1.0):
            raise ValueError(f"Invalid vertical ROI bounds: ({self.y1}, {self.y2})")
        if self.meters_per_pixel <= 0.0:
            raise ValueError(f"meters_per_pixel must be > 0, got {self.meters_per_pixel}")
        if self.num_lanes < 1:
            raise ValueError(f"num_lanes must be >= 1, got {self.num_lanes}")

    def contains(self, cx_norm: float, cy_norm: float) -> bool:
        """Return True if a normalized vehicle center falls inside this virtual loop."""
        return (self.x1 <= cx_norm <= self.x2) and (self.y1 <= cy_norm <= self.y2)

    def lane_index(self, cx_norm: float, cy_norm: float) -> int | None:
        """Return 0-based lane index inside this ROI if hit, else None."""
        if not self.contains(cx_norm, cy_norm):
            return None
        if self.num_lanes == 1:
            return 0
        rel_x = (cx_norm - self.x1) / max(1e-9, self.x2 - self.x1)
        idx = int(rel_x * self.num_lanes)
        return min(self.num_lanes - 1, max(0, idx))


@dataclass(frozen=True)
class FrameDetection:
    """Single tracked vehicle detection within a video frame (normalized coordinates)."""

    track_id: int
    cx_norm: float
    cy_norm: float
    speed_kmh: float | None = None
    class_id: int = 2


class VirtualLoopAggregator:
    """Aggregates frame-level vehicle tracks into 30s Data-Contract sensor records.

    Decoupled from OpenCV/Ultralytics so unit tests and offline CSV replay can run
    without requiring PyTorch or GPU dependencies.
    """

    def __init__(
        self,
        scenario_id: str,
        upstream_zone: VirtualLoopZone | None = None,
        downstream_zone: VirtualLoopZone | None = None,
        emergency_zone: VirtualLoopZone | None = None,
        sampling_interval_s: int = SAMPLING_INTERVAL_S,
        fps: float = 30.0,
        frame_stride: int = 1,
        frame_width: int = 1920,
        frame_height: int = 1080,
        free_flow_speed_kmh: float = 100.0,
    ) -> None:
        if not scenario_id.strip():
            raise ValueError("scenario_id must be a non-empty string")
        if sampling_interval_s <= 0 or sampling_interval_s % SAMPLING_INTERVAL_S != 0:
            raise ValueError(
                f"sampling_interval_s must be a positive multiple of {SAMPLING_INTERVAL_S}s"
            )
        if fps <= 0.0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")

        self.scenario_id: str = scenario_id.strip()
        self.upstream_zone: VirtualLoopZone = upstream_zone or VirtualLoopZone(
            station_id="S00",
            x1=0.15,
            y1=0.62,
            x2=0.80,
            y2=0.82,
            meters_per_pixel=0.06,
            num_lanes=3,
        )
        self.downstream_zone: VirtualLoopZone = downstream_zone or VirtualLoopZone(
            station_id="S01",
            x1=0.25,
            y1=0.30,
            x2=0.75,
            y2=0.46,
            meters_per_pixel=0.14,
            num_lanes=3,
        )
        if self.upstream_zone.station_id == self.downstream_zone.station_id:
            raise ValueError("upstream_zone and downstream_zone must have distinct station_ids")

        self.emergency_zone: VirtualLoopZone | None = emergency_zone
        self.sampling_interval_s: int = int(sampling_interval_s)
        self.fps: float = float(fps)
        self.frame_stride: int = int(frame_stride)
        self.frame_width: int = int(frame_width)
        self.frame_height: int = int(frame_height)
        self.free_flow_speed_kmh: float = float(np.clip(free_flow_speed_kmh, 0.0, MAX_SPEED_KMH))

        self._prev_positions: dict[int, tuple[int, float, float]] = {}
        self._bucket_frames: dict[int, int] = defaultdict(int)
        self._bucket_frame_bounds: dict[int, tuple[int, int]] = {}
        self._occupied_lane_fracs: dict[tuple[int, str], float] = defaultdict(float)
        self._station_tracks: dict[tuple[int, str], set[int]] = defaultdict(set)
        self._station_speeds: dict[tuple[int, str], list[float]] = defaultdict(list)
        self._emergency_tracks: dict[int, set[int]] = defaultdict(set)

    def _estimate_speed_kmh(
        self,
        det: FrameDetection,
        frame_idx: int,
        meters_per_pixel: float,
    ) -> float | None:
        if det.speed_kmh is not None:
            return float(np.clip(det.speed_kmh, 0.0, MAX_SPEED_KMH))

        prev = self._prev_positions.get(det.track_id)
        if prev is None:
            return None
        prev_frame, prev_x, prev_y = prev
        dt_frames = frame_idx - prev_frame
        if dt_frames <= 0:
            return None

        dx_px = (det.cx_norm - prev_x) * self.frame_width
        dy_px = (det.cy_norm - prev_y) * self.frame_height
        dist_m = math.hypot(dx_px, dy_px) * meters_per_pixel
        dt_s = dt_frames / self.fps
        speed_kmh = (dist_m / dt_s) * 3.6
        return float(np.clip(speed_kmh, 0.0, MAX_SPEED_KMH))

    def update_frame(self, frame_idx: int, detections: Sequence[FrameDetection]) -> None:
        """Ingest all tracked detections for a single video frame."""
        if frame_idx < 0:
            raise ValueError(f"frame_idx must be >= 0, got {frame_idx}")

        bucket_idx = int((frame_idx / self.fps) // self.sampling_interval_s)
        timestamp = (bucket_idx + 1) * self.sampling_interval_s
        self._bucket_frames[timestamp] += 1
        if timestamp not in self._bucket_frame_bounds:
            self._bucket_frame_bounds[timestamp] = (frame_idx, frame_idx)
        else:
            min_f, max_f = self._bucket_frame_bounds[timestamp]
            self._bucket_frame_bounds[timestamp] = (min(min_f, frame_idx), max(max_f, frame_idx))

        zones = (self.upstream_zone, self.downstream_zone)
        zone_lane_hits: dict[str, set[int]] = {z.station_id: set() for z in zones}

        for det in detections:
            for zone in zones:
                lane_idx = zone.lane_index(det.cx_norm, det.cy_norm)
                if lane_idx is not None:
                    zone_lane_hits[zone.station_id].add(lane_idx)
                    self._station_tracks[(timestamp, zone.station_id)].add(det.track_id)
                    est_speed = self._estimate_speed_kmh(det, frame_idx, zone.meters_per_pixel)
                    if est_speed is not None:
                        self._station_speeds[(timestamp, zone.station_id)].append(est_speed)

            if self.emergency_zone is not None and self.emergency_zone.contains(
                det.cx_norm, det.cy_norm
            ):
                self._emergency_tracks[timestamp].add(det.track_id)

            self._prev_positions[det.track_id] = (frame_idx, det.cx_norm, det.cy_norm)

        for zone in zones:
            hits = zone_lane_hits[zone.station_id]
            if hits:
                self._occupied_lane_fracs[(timestamp, zone.station_id)] += (
                    len(hits) / float(zone.num_lanes)
                )

    def to_dataframe(self) -> pd.DataFrame:
        """Export aggregated 30s virtual-loop measurements validated against Data Contract."""
        if not self._bucket_frames:
            raise ValueError("No video frames have been ingested yet")

        sorted_timestamps = sorted(self._bucket_frames)
        expected_frames_per_bucket = (self.sampling_interval_s * self.fps) / self.frame_stride

        # Drop trailing ultra-short partial bucket (<20% coverage) when full buckets exist
        if len(sorted_timestamps) > 1:
            last_ts = sorted_timestamps[-1]
            if self._bucket_frames[last_ts] < 0.2 * expected_frames_per_bucket:
                sorted_timestamps = sorted_timestamps[:-1]

        rows: list[dict[str, Any]] = []

        for timestamp in sorted_timestamps:
            n_frames = max(1, self._bucket_frames[timestamp])
            if n_frames >= 0.8 * expected_frames_per_bucket:
                effective_s = float(self.sampling_interval_s)
            else:
                min_f, max_f = self._bucket_frame_bounds[timestamp]
                span_s = (max_f - min_f + 1) / self.fps
                effective_s = float(min(self.sampling_interval_s, max(1.0 / self.fps, span_s)))
            scale_to_vph = 3600.0 / effective_s
            emg_flow = float(len(self._emergency_tracks.get(timestamp, set()))) * scale_to_vph

            emg_target_sid = (
                self.emergency_zone.station_id
                if self.emergency_zone is not None
                else self.upstream_zone.station_id
            )
            for zone in (self.upstream_zone, self.downstream_zone):
                sid = zone.station_id
                occ_frac = self._occupied_lane_fracs.get((timestamp, sid), 0.0)
                occ_pct = float(np.clip(100.0 * occ_frac / n_frames, 0.0, 100.0))
                flow_vph = float(len(self._station_tracks.get((timestamp, sid), set()))) * scale_to_vph

                speeds = self._station_speeds.get((timestamp, sid), [])
                if speeds:
                    mean_speed = float(np.clip(float(np.mean(speeds)), 0.0, MAX_SPEED_KMH))
                else:
                    mean_speed = self.free_flow_speed_kmh

                rows.append(
                    {
                        "scenario_id": self.scenario_id,
                        "timestamp": int(timestamp),
                        "station_id": sid,
                        "position_m": float(STATION_POSITIONS_M[sid]),
                        "flow_vph": flow_vph,
                        "speed_kmh": mean_speed,
                        "occupancy_pct": occ_pct,
                        "emergency_lane_flow_vph": emg_flow if sid == emg_target_sid else 0.0,
                        "is_noisy": 1,
                    }
                )

        df = (
            pd.DataFrame(rows, columns=SENSOR_COLUMNS)
            .sort_values(by=["scenario_id", "timestamp", "station_id"], kind="mergesort")
            .reset_index(drop=True)
        )
        validate_sensor_data(df)
        return df


def extract_virtual_loop_csv_from_video(
    video_path: str | Path,
    scenario_id: str,
    output_csv: str | Path | None = None,
    upstream_zone: VirtualLoopZone | None = None,
    downstream_zone: VirtualLoopZone | None = None,
    emergency_zone: VirtualLoopZone | None = None,
    model_weights: str = "yolov8n.pt",
    conf: float = 0.30,
    frame_stride: int = 2,
    free_flow_speed_kmh: float = 100.0,
) -> pd.DataFrame:
    """Run YOLOv8 + ByteTrack over a fixed CCTV clip and output Data-Contract CSV.

    Requires optional video dependencies (``pip install -r requirements-video.txt``).
    """
    try:
        import cv2  # type: ignore[import-not-found]
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Video extraction requires opencv-python and ultralytics. "
            "Install them via: pip install -r requirements-video.txt"
        ) from exc

    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"CCTV video not found: {vpath}")
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {vpath}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

    aggregator = VirtualLoopAggregator(
        scenario_id=scenario_id,
        upstream_zone=upstream_zone,
        downstream_zone=downstream_zone,
        emergency_zone=emergency_zone,
        fps=fps,
        frame_stride=frame_stride,
        frame_width=width,
        frame_height=height,
        free_flow_speed_kmh=free_flow_speed_kmh,
    )

    model = YOLO(model_weights)
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_stride == 0:
                results = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=conf,
                    classes=list(DEFAULT_VEHICLE_CLASSES),
                    verbose=False,
                )
                detections: list[FrameDetection] = []
                if results and results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
                    track_ids = results[0].boxes.id.int().cpu().tolist()
                    cls_ids = results[0].boxes.cls.int().cpu().tolist()
                    for (x1, y1, x2, y2), tid, cid in zip(boxes_xyxy, track_ids, cls_ids):
                        cx_norm = float(((x1 + x2) * 0.5) / max(1, width))
                        cy_norm = float(((y1 + y2) * 0.5) / max(1, height))
                        detections.append(
                            FrameDetection(
                                track_id=int(tid),
                                cx_norm=cx_norm,
                                cy_norm=cy_norm,
                                class_id=int(cid),
                            )
                        )
                aggregator.update_frame(frame_idx, detections)
            frame_idx += 1
    finally:
        cap.release()

    sensor_df = aggregator.to_dataframe()
    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sensor_df.to_csv(out_path, index=False)
    return sensor_df
