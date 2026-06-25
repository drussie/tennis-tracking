from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    fps: float
    frame_count: int
    width: int
    height: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "fps": self.fps,
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
        }


def read_video_metadata(path: Path) -> VideoMetadata:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            raise RuntimeError(f"OpenCV returned invalid video metadata for: {path}")
        return VideoMetadata(fps=fps, frame_count=frame_count, width=width, height=height)
    finally:
        capture.release()


def iter_video_frames(path: Path, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    capture = cv2.VideoCapture(str(path))
    frame_number = 0
    try:
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {path}")
        while True:
            if max_frames is not None and frame_number >= max_frames:
                break
            ok, frame = capture.read()
            if not ok:
                break
            yield frame_number, frame
            frame_number += 1
    finally:
        capture.release()
