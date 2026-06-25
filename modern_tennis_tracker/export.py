from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from modern_tennis_tracker.ball_tracking import BallTrackPoint
from modern_tennis_tracker.models import Detection, PoseObservation


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_ball_track_csv(path: Path, points: list[BallTrackPoint]) -> None:
    _write_rows(path, [point.as_dict() for point in points])


def write_detections_csv(path: Path, detections_by_frame: list[list[Detection]]) -> None:
    rows = [
        detection.as_dict()
        for detections in detections_by_frame
        for detection in detections
    ]
    _write_rows(path, rows)


def write_pose_json(path: Path, poses_by_frame: list[list[PoseObservation]]) -> None:
    write_json(
        path,
        {
            "frames": [
                {
                    "frame_number": frame_number,
                    "poses": [pose.as_dict() for pose in poses],
                }
                for frame_number, poses in enumerate(poses_by_frame)
            ]
        },
    )


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
