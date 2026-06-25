from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


COCO17_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

COCO17_EDGES = [
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


@dataclass(frozen=True)
class Detection:
    frame_number: int
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]
    class_id: int | None = None
    class_name: str | None = None
    track_id: int | None = None
    source_index: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def as_dict(self) -> dict[str, float | int | str | None]:
        x1, y1, x2, y2 = self.xyxy
        cx, cy = self.center
        return {
            "frame_number": self.frame_number,
            "label": self.label,
            "confidence": self.confidence,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "center_x": cx,
            "center_y": cy,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "track_id": self.track_id,
            "source_index": self.source_index,
        }


@dataclass(frozen=True)
class PoseObservation:
    frame_number: int
    confidence: float | None
    bbox_xyxy: tuple[float, float, float, float] | None
    keypoints: list[dict[str, float | int | str | bool | None]]
    source_index: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame_number": self.frame_number,
            "confidence": self.confidence,
            "bbox_xyxy": list(self.bbox_xyxy) if self.bbox_xyxy else None,
            "keypoints": self.keypoints,
            "source_index": self.source_index,
        }


class UltralyticsDetector:
    def __init__(
        self,
        weights_path: Path,
        label: str,
        class_names: set[str],
        confidence: float,
        image_size: int,
        device: str | None = None,
        use_tracking: bool = False,
        max_det: int | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.label = label
        self.class_names = {_normalize_name(name) for name in class_names}
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self.use_tracking = use_tracking
        self.max_det = max_det
        self._model: Any | None = None

    def predict(self, frame: Any, frame_number: int) -> list[Detection]:
        model = self._load()
        kwargs: dict[str, Any] = {
            "conf": self.confidence,
            "imgsz": self.image_size,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        if self.max_det is not None:
            kwargs["max_det"] = self.max_det
        if self.use_tracking:
            results = model.track(frame, persist=True, **kwargs)
        else:
            results = model.predict(frame, **kwargs)
        result = results[0] if results else None
        return _detections_from_result(result, frame_number, self.label, self.class_names)

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights_path}")
        from ultralytics import YOLO

        self._model = YOLO(str(self.weights_path))
        return self._model


class UltralyticsPoseEstimator:
    def __init__(
        self,
        weights_path: Path,
        confidence: float,
        image_size: int,
        device: str | None = None,
        max_det: int | None = 4,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self.max_det = max_det
        self._model: Any | None = None

    def predict(self, frame: Any, frame_number: int) -> list[PoseObservation]:
        model = self._load()
        kwargs: dict[str, Any] = {
            "conf": self.confidence,
            "imgsz": self.image_size,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        if self.max_det is not None:
            kwargs["max_det"] = self.max_det
        results = model.predict(frame, **kwargs)
        result = results[0] if results else None
        return _poses_from_result(result, frame_number)

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"pose weights not found: {self.weights_path}")
        from ultralytics import YOLO

        self._model = YOLO(str(self.weights_path))
        return self._model


def _detections_from_result(
    result: Any,
    frame_number: int,
    label: str,
    class_names: set[str],
) -> list[Detection]:
    boxes = getattr(result, "boxes", None) if result is not None else None
    if boxes is None:
        return []
    names = getattr(result, "names", None) or {}
    xyxy_values = _to_list(getattr(boxes, "xyxy", []))
    conf_values = _to_list(getattr(boxes, "conf", []))
    cls_values = _to_list(getattr(boxes, "cls", []))
    id_values = _to_list(getattr(boxes, "id", []))
    detections: list[Detection] = []
    for index, xyxy in enumerate(xyxy_values):
        class_id = _optional_int(cls_values[index] if index < len(cls_values) else None)
        class_name = _class_name(names, class_id)
        if class_names and _normalize_name(class_name) not in class_names:
            continue
        if len(xyxy) != 4:
            continue
        confidence = _optional_float(conf_values[index] if index < len(conf_values) else None)
        if confidence is None:
            continue
        track_id = _optional_int(id_values[index] if index < len(id_values) else None)
        detections.append(
            Detection(
                frame_number=frame_number,
                label=label,
                confidence=confidence,
                xyxy=tuple(float(value) for value in xyxy),  # type: ignore[arg-type]
                class_id=class_id,
                class_name=class_name,
                track_id=track_id,
                source_index=index,
            )
        )
    return detections


def _poses_from_result(result: Any, frame_number: int) -> list[PoseObservation]:
    keypoints = getattr(result, "keypoints", None) if result is not None else None
    if keypoints is None:
        return []
    xy_values = _to_list(getattr(keypoints, "xy", []))
    conf_values = _to_list(getattr(keypoints, "conf", []))
    boxes = getattr(result, "boxes", None)
    bbox_values = _to_list(getattr(boxes, "xyxy", [])) if boxes is not None else []
    bbox_conf_values = _to_list(getattr(boxes, "conf", [])) if boxes is not None else []
    poses: list[PoseObservation] = []
    for pose_index, pose_xy in enumerate(xy_values):
        pose_conf = conf_values[pose_index] if pose_index < len(conf_values) else []
        pose_keypoints: list[dict[str, float | int | str | bool | None]] = []
        for keypoint_index, point in enumerate(pose_xy):
            confidence = _optional_float(
                pose_conf[keypoint_index] if keypoint_index < len(pose_conf) else None
            )
            x = _optional_float(point[0] if len(point) > 0 else None)
            y = _optional_float(point[1] if len(point) > 1 else None)
            pose_keypoints.append(
                {
                    "index": keypoint_index,
                    "name": COCO17_NAMES[keypoint_index]
                    if keypoint_index < len(COCO17_NAMES)
                    else f"keypoint_{keypoint_index}",
                    "x": x,
                    "y": y,
                    "confidence": confidence,
                    "present": x is not None and y is not None,
                }
            )
        bbox_xyxy = (
            tuple(float(value) for value in bbox_values[pose_index])
            if pose_index < len(bbox_values)
            else None
        )
        confidence = _optional_float(
            bbox_conf_values[pose_index] if pose_index < len(bbox_conf_values) else None
        )
        poses.append(
            PoseObservation(
                frame_number=frame_number,
                confidence=confidence or _mean_keypoint_confidence(pose_keypoints),
                bbox_xyxy=bbox_xyxy,  # type: ignore[arg-type]
                keypoints=pose_keypoints,
                source_index=pose_index,
            )
        )
    return poses


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value or [])


def _class_name(names: Any, class_id: int | None) -> str | None:
    if class_id is None:
        return None
    if isinstance(names, dict):
        return str(names.get(class_id) or names.get(str(class_id)) or class_id)
    if isinstance(names, list) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _normalize_name(name: str | None) -> str:
    if name is None:
        return ""
    return " ".join(name.strip().lower().replace("_", " ").replace("-", " ").split())


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _mean_keypoint_confidence(
    keypoints: list[dict[str, float | int | str | bool | None]]
) -> float | None:
    values = [
        float(keypoint["confidence"])
        for keypoint in keypoints
        if keypoint.get("confidence") is not None
    ]
    if not values:
        return None
    return sum(values) / len(values)
