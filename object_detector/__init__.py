"""Small object detection package built on Ultralytics YOLOv8."""

from .detector import Detection, ObjectDetector, draw_detections

__all__ = ["Detection", "ObjectDetector", "draw_detections"]
__version__ = "0.1.0"
