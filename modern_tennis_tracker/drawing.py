from __future__ import annotations

import math

import cv2
import numpy as np

from modern_tennis_tracker.ball_tracking import BallTrackPoint
from modern_tennis_tracker.court import CourtKeypoints
from modern_tennis_tracker.models import COCO17_EDGES, Detection, PoseObservation


PLAYER_COLOR = (80, 220, 80)
BALL_COLOR = (0, 255, 255)
POSE_COLOR = (255, 160, 0)
COURT_COLOR = (30, 30, 255)
TEXT_COLOR = (245, 245, 245)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    for detection in detections:
        color = BALL_COLOR if detection.label == "ball" else PLAYER_COLOR
        x1, y1, x2, y2 = [int(round(value)) for value in detection.xyxy]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.label} {detection.confidence:.2f}"
        if detection.track_id is not None:
            label = f"{label} #{detection.track_id}"
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return frame


def draw_pose(frame: np.ndarray, poses: list[PoseObservation], min_conf: float = 0.20) -> np.ndarray:
    for pose in poses:
        for start, end in COCO17_EDGES:
            p1 = pose.keypoints[start]
            p2 = pose.keypoints[end]
            if not _keypoint_present(p1, min_conf) or not _keypoint_present(p2, min_conf):
                continue
            cv2.line(
                frame,
                (int(p1["x"]), int(p1["y"])),
                (int(p2["x"]), int(p2["y"])),
                POSE_COLOR,
                2,
                cv2.LINE_AA,
            )
        for keypoint in pose.keypoints:
            if not _keypoint_present(keypoint, min_conf):
                continue
            cv2.circle(frame, (int(keypoint["x"]), int(keypoint["y"])), 3, POSE_COLOR, -1)
    return frame


def draw_court_keypoints(frame: np.ndarray, court: CourtKeypoints | None) -> np.ndarray:
    if court is None:
        return frame
    for index, (x, y) in enumerate(court.points):
        center = (int(round(x)), int(round(y)))
        cv2.circle(frame, center, 4, COURT_COLOR, -1)
        cv2.putText(
            frame,
            str(index),
            (center[0] + 4, center[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COURT_COLOR,
            1,
            cv2.LINE_AA,
        )
    return frame


def draw_ball_track(
    frame: np.ndarray,
    points: list[BallTrackPoint],
    frame_number: int,
    tail: int = 14,
) -> np.ndarray:
    visible = [
        point
        for point in points
        if point.present and frame_number - tail <= point.frame_number <= frame_number
    ]
    for previous, current in zip(visible, visible[1:]):
        if previous.x is None or previous.y is None or current.x is None or current.y is None:
            continue
        alpha = max(0.25, 1.0 - (frame_number - current.frame_number) / max(1, tail))
        color = tuple(int(channel * alpha) for channel in BALL_COLOR)
        cv2.line(
            frame,
            (int(previous.x), int(previous.y)),
            (int(current.x), int(current.y)),
            color,
            2,
            cv2.LINE_AA,
        )
    if visible:
        current = visible[-1]
        if current.x is not None and current.y is not None:
            cv2.circle(frame, (int(current.x), int(current.y)), 6, BALL_COLOR, -1)
    return frame


def draw_status_panel(
    frame: np.ndarray,
    frame_number: int,
    fps: float,
    player_count: int,
    pose_count: int,
    ball_point: BallTrackPoint | None,
) -> np.ndarray:
    width = 330
    height = 118
    x1 = 16
    y1 = 16
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x1 + width, y1 + height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.48, frame, 0.52, 0, frame)

    lines = [
        f"Frame {frame_number}  {fps:.1f} fps",
        f"Players {player_count}  Poses {pose_count}",
        _ball_panel_text(ball_point),
    ]
    for offset, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x1 + 12, y1 + 30 + offset * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )
    return frame


def _ball_panel_text(point: BallTrackPoint | None) -> str:
    if point is None or not point.present:
        return "Ball missing"
    speed = point.velocity_px_s
    if speed is None or math.isnan(speed):
        return f"Ball {point.status}"
    return f"Ball {point.status}  {speed:.0f} px/s"


def _keypoint_present(keypoint: dict[str, float | int | None], min_conf: float) -> bool:
    x = keypoint.get("x")
    y = keypoint.get("y")
    conf = keypoint.get("confidence")
    return x is not None and y is not None and (conf is None or float(conf) >= min_conf)
