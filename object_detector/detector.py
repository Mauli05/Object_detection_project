"""Core detection logic: wraps a YOLOv8 model and returns plain Python results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Union

import cv2
import numpy as np

ImageLike = Union[str, Path, np.ndarray]


@dataclass(frozen=True)
class Detection:
    """One detected object.

    Box coordinates are absolute pixels in (x1, y1, x2, y2) order,
    with (x1, y1) the top-left corner and (x2, y2) the bottom-right corner.
    """

    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def to_dict(self) -> dict:
        return asdict(self)


def load_image(source: ImageLike) -> np.ndarray:
    """Return a BGR image array from a path or pass an array through unchanged."""
    if isinstance(source, np.ndarray):
        return source
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


class ObjectDetector:
    """Thin wrapper around an Ultralytics YOLO model.

    Args:
        model_name: Weights file or model name understood by Ultralytics
            (e.g. ``"yolov8n.pt"``). Downloaded automatically on first use.
        confidence: Minimum confidence to keep a detection (0-1).
        device: Torch device string (``"cpu"``, ``"cuda:0"``) or ``None`` for auto.
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence: float = 0.25,
        device: str | None = None,
    ) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        # Imported lazily so that importing the package stays cheap and tests
        # that do not need a model can run without loading torch.
        from ultralytics import YOLO

        self.model_name = model_name
        self.confidence = confidence
        self.device = device
        self._model = YOLO(model_name)

    @property
    def class_names(self) -> dict[int, str]:
        return self._model.names

    def detect(self, source: ImageLike) -> List[Detection]:
        """Run detection on one image and return a list of Detection objects."""
        image = load_image(source)
        results = self._model.predict(
            image, conf=self.confidence, device=self.device, verbose=False
        )
        return list(_results_to_detections(results[0], self.class_names))

    def detect_many(self, sources: Sequence[ImageLike]) -> List[List[Detection]]:
        """Run detection on several images; returns one list per input."""
        return [self.detect(src) for src in sources]


def _results_to_detections(result, names: dict[int, str]) -> Iterable[Detection]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    detections = []
    for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, classes):
        detections.append(
            Detection(
                label=names.get(int(cls_id), str(cls_id)),
                confidence=round(float(conf), 4),
                x1=int(round(x1)),
                y1=int(round(y1)),
                x2=int(round(x2)),
                y2=int(round(y2)),
            )
        )
    # Highest confidence first makes the output easier to read.
    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


def draw_detections(
    image: np.ndarray,
    detections: Iterable[Detection],
    color: tuple[int, int, int] = (0, 200, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Return a copy of ``image`` with boxes and labels drawn on it."""
    canvas = image.copy()
    for det in detections:
        cv2.rectangle(canvas, (det.x1, det.y1), (det.x2, det.y2), color, thickness)
        text = f"{det.label} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(det.y1 - th - baseline - 4, 0)
        cv2.rectangle(canvas, (det.x1, top), (det.x1 + tw + 4, top + th + baseline + 4), color, -1)
        cv2.putText(
            canvas,
            text,
            (det.x1 + 2, top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas
