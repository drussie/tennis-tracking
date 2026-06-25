from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from modern_tennis_tracker.models import Detection


@dataclass(frozen=True)
class BallTrackConfig:
    max_gap_frames: int = 6
    max_gap_ms: int = 250
    min_points_per_segment: int = 3
    outlier_jump_px: float = 85.0
    interpolation_limit: int = 8


@dataclass(frozen=True)
class BallTrackPoint:
    frame_number: int
    timestamp_ms: int
    x: float | None
    y: float | None
    confidence: float | None
    status: str
    velocity_px_s: float | None = None

    @property
    def present(self) -> bool:
        return self.x is not None and self.y is not None

    def as_dict(self) -> dict[str, float | int | str | None]:
        return {
            "frame_number": self.frame_number,
            "timestamp_ms": self.timestamp_ms,
            "x": self.x,
            "y": self.y,
            "confidence": self.confidence,
            "status": self.status,
            "velocity_px_s": self.velocity_px_s,
        }


def select_best_ball_detection(detections: Iterable[Detection]) -> Detection | None:
    ball_detections = [detection for detection in detections if detection.label == "ball"]
    if not ball_detections:
        return None
    return max(
        ball_detections,
        key=lambda detection: (
            detection.confidence,
            -detection.area,
        ),
    )


def build_ball_track(
    ball_detections: list[Detection | None],
    fps: float,
    config: BallTrackConfig | None = None,
) -> list[BallTrackPoint]:
    if fps <= 0:
        raise ValueError("fps must be greater than zero")
    config = config or BallTrackConfig()
    rows: list[dict[str, float | int | str | None]] = []
    for frame_number, detection in enumerate(ball_detections):
        timestamp_ms = round(frame_number * 1000 / fps)
        if detection is None:
            rows.append(
                {
                    "frame_number": frame_number,
                    "timestamp_ms": timestamp_ms,
                    "x": None,
                    "y": None,
                    "confidence": None,
                    "status": "missing",
                }
            )
            continue
        center_x, center_y = detection.center
        rows.append(
            {
                "frame_number": frame_number,
                "timestamp_ms": timestamp_ms,
                "x": center_x,
                "y": center_y,
                "confidence": detection.confidence,
                "status": "raw",
            }
        )

    if not rows:
        return []
    _mark_outliers(rows, config.outlier_jump_px)
    _interpolate_short_gaps(rows, config.interpolation_limit)
    return _with_velocity(rows, fps)


def segment_ball_track(
    points: list[BallTrackPoint],
    config: BallTrackConfig | None = None,
) -> list[list[BallTrackPoint]]:
    config = config or BallTrackConfig()
    segments: list[list[BallTrackPoint]] = []
    current: list[BallTrackPoint] = []
    for point in points:
        if not point.present:
            if current:
                segments.append(current)
                current = []
            continue
        if not current:
            current = [point]
            continue
        previous = current[-1]
        frame_gap = point.frame_number - previous.frame_number
        time_gap = point.timestamp_ms - previous.timestamp_ms
        if frame_gap > config.max_gap_frames or time_gap > config.max_gap_ms:
            segments.append(current)
            current = [point]
        else:
            current.append(point)
    if current:
        segments.append(current)
    return [segment for segment in segments if len(segment) >= config.min_points_per_segment]


def ball_track_summary(points: list[BallTrackPoint], segments: list[list[BallTrackPoint]]) -> dict[str, int]:
    return {
        "frames": len(points),
        "raw_points": sum(1 for point in points if point.status == "raw"),
        "interpolated_points": sum(1 for point in points if point.status == "interpolated"),
        "outlier_points": sum(1 for point in points if point.status == "outlier"),
        "missing_points": sum(1 for point in points if point.status == "missing"),
        "segments": len(segments),
    }


def _mark_outliers(rows: list[dict[str, float | int | str | None]], outlier_jump_px: float) -> None:
    raw_indices = [
        index
        for index, row in enumerate(rows)
        if row["x"] is not None and row["y"] is not None
    ]
    if len(raw_indices) < 3:
        return

    for position in range(1, len(raw_indices) - 1):
        previous_index = raw_indices[position - 1]
        current_index = raw_indices[position]
        next_index = raw_indices[position + 1]

        previous_point = _point_at(rows, previous_index)
        current_point = _point_at(rows, current_index)
        next_point = _point_at(rows, next_index)
        jump_in = _distance(previous_point, current_point)
        jump_out = _distance(current_point, next_point)
        neighbor_distance = _distance(previous_point, next_point)

        if (
            jump_in > outlier_jump_px
            and jump_out > outlier_jump_px
            and neighbor_distance < max(outlier_jump_px, (jump_in + jump_out) * 0.35)
        ):
            rows[current_index]["x"] = None
            rows[current_index]["y"] = None
            rows[current_index]["confidence"] = None
            rows[current_index]["status"] = "outlier"


def _interpolate_short_gaps(rows: list[dict[str, float | int | str | None]], interpolation_limit: int) -> None:
    if interpolation_limit <= 0:
        return
    present_indices = [
        index
        for index, row in enumerate(rows)
        if row["x"] is not None and row["y"] is not None
    ]
    for left_index, right_index in zip(present_indices, present_indices[1:]):
        gap = right_index - left_index - 1
        if gap <= 0 or gap > interpolation_limit:
            continue
        left_x, left_y = _point_at(rows, left_index)
        right_x, right_y = _point_at(rows, right_index)
        for offset, row_index in enumerate(range(left_index + 1, right_index), start=1):
            ratio = offset / (gap + 1)
            rows[row_index]["x"] = left_x + (right_x - left_x) * ratio
            rows[row_index]["y"] = left_y + (right_y - left_y) * ratio
            if rows[row_index]["status"] != "outlier":
                rows[row_index]["status"] = "interpolated"


def _with_velocity(rows: list[dict[str, float | int | str | None]], fps: float) -> list[BallTrackPoint]:
    points: list[BallTrackPoint] = []
    previous_x: float | None = None
    previous_y: float | None = None
    previous_frame: int | None = None
    for row in rows:
        x = _optional_float(row["x"])
        y = _optional_float(row["y"])
        velocity = None
        frame_number = int(row["frame_number"])
        if x is not None and y is not None and previous_x is not None and previous_y is not None:
            frame_delta = frame_number - int(
                previous_frame if previous_frame is not None else frame_number
            )
            if frame_delta > 0:
                velocity = _distance((previous_x, previous_y), (x, y)) * fps / frame_delta
        if x is not None and y is not None:
            previous_x = x
            previous_y = y
            previous_frame = frame_number
        points.append(
            BallTrackPoint(
                frame_number=frame_number,
                timestamp_ms=int(row["timestamp_ms"]),
                x=x,
                y=y,
                confidence=_optional_float(row["confidence"]),
                status=str(row["status"]),
                velocity_px_s=velocity,
            )
        )
    return points


def _point_at(rows: list[dict[str, float | int | str | None]], index: int) -> tuple[float, float]:
    return float(rows[index]["x"] or 0), float(rows[index]["y"] or 0)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    parsed = float(value)
    if math.isnan(parsed):
        return None
    return parsed
