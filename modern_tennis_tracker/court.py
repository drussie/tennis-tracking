from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class CourtKeypoints:
    points: list[tuple[float, float]]

    def as_dict(self) -> dict[str, list[dict[str, float | int]]]:
        return {
            "points": [
                {"index": index, "x": float(x), "y": float(y)}
                for index, (x, y) in enumerate(self.points)
            ]
        }


class CourtKeypointDetector:
    def __init__(self, model_path: Path, device: str | None = None) -> None:
        self.model_path = Path(model_path)
        self.device = device or "cpu"
        self._model: Any | None = None
        self._transform: Any | None = None

    def predict(self, frame: np.ndarray) -> CourtKeypoints:
        model, transform, torch = self._load()
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_tensor = transform(image_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = model(image_tensor)
        raw = outputs.squeeze().detach().cpu().numpy()
        height, width = frame.shape[:2]
        raw[::2] *= width / 224.0
        raw[1::2] *= height / 224.0
        points = [
            (float(raw[index]), float(raw[index + 1]))
            for index in range(0, len(raw), 2)
        ]
        return CourtKeypoints(points=points)

    def _load(self) -> tuple[Any, Any, Any]:
        if self._model is not None and self._transform is not None:
            import torch

            return self._model, self._transform, torch
        if not self.model_path.is_file():
            raise FileNotFoundError(f"court keypoint model not found: {self.model_path}")
        import torch
        import torchvision.transforms as transforms
        from torchvision import models

        model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 14 * 2)
        state = torch.load(self.model_path, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        self._model = model
        self._transform = transform
        return model, transform, torch
