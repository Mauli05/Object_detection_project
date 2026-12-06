"""Unit tests for object_detector.detector (no model download needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from object_detector.detector import (
    Detection,
    _results_to_detections,
    draw_detections,
    load_image,
)


class _FakeTensor:
    """Mimics the tiny part of a torch tensor the code relies on."""

    def __init__(self, array):
        self._array = np.asarray(array)

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _FakeBoxes:
    """Stand-in for ``ultralytics`` ``Boxes``: has xyxy / conf / cls and a length."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)

    def __len__(self):
        return len(self.xyxy.numpy())


def _fake_result(xyxy, conf, cls):
    return SimpleNamespace(boxes=_FakeBoxes(xyxy, conf, cls))


def test_detection_dataclass_properties():
    det = Detection(label="cat", confidence=0.9, x1=10, y1=20, x2=50, y2=80)
    assert det.width == 40
    assert det.height == 60
    assert det.to_dict() == {
        "label": "cat",
        "confidence": 0.9,
        "x1": 10,
        "y1": 20,
        "x2": 50,
        "y2": 80,
    }


def test_load_image_from_path_and_array(image_file, blank_image):
    from_path = load_image(image_file)
    assert from_path.shape == blank_image.shape
    assert load_image(blank_image) is blank_image


def test_load_image_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "nope.jpg")


def test_load_image_bad_file_raises(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"this is not an image")
    with pytest.raises(ValueError):
        load_image(bad)


def test_results_to_detections_converts_and_sorts():
    names = {0: "person", 16: "dog"}
    result = _fake_result(
        xyxy=[[10.4, 20.6, 100.2, 200.9], [5.0, 5.0, 50.0, 50.0]],
        conf=[0.42, 0.91],
        cls=[0, 16],
    )
    dets = list(_results_to_detections(result, names))
    assert [d.label for d in dets] == ["dog", "person"]  # sorted by confidence
    assert dets[1] == Detection("person", 0.42, 10, 21, 100, 201)


def test_results_to_detections_empty():
    result = _fake_result(xyxy=np.empty((0, 4)), conf=[], cls=[])
    assert list(_results_to_detections(result, {})) == []
    assert list(_results_to_detections(SimpleNamespace(boxes=None), {})) == []


def test_draw_detections_does_not_modify_input(blank_image):
    dets = [Detection("cat", 0.8, 20, 30, 120, 150)]
    out = draw_detections(blank_image, dets)
    assert out.shape == blank_image.shape
    assert out is not blank_image
    assert np.array_equal(blank_image, np.full_like(blank_image, 127))
    # Something was drawn.
    assert not np.array_equal(out, blank_image)


def test_object_detector_rejects_bad_confidence():
    from object_detector.detector import ObjectDetector

    with pytest.raises(ValueError):
        ObjectDetector(confidence=1.5)
