"""Tests for the command-line interface.

The CLI tests swap the real model for a fake so they run in milliseconds;
``test_end_to_end_real_model`` uses the real YOLOv8n weights and is marked
``slow`` (run with ``pytest -m slow`` or just ``pytest`` to include it).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from object_detector import cli
from object_detector.detector import Detection


class _FakeDetector:
    """Returns one fixed detection for every image."""

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs

    def detect(self, source):
        return [Detection("cup", 0.77, 10, 10, 60, 60)]


@pytest.fixture
def fake_detector(monkeypatch):
    monkeypatch.setattr(cli, "ObjectDetector", _FakeDetector)


def test_parser_defaults():
    args = cli.build_parser().parse_args(["img.jpg"])
    assert args.source == "img.jpg"
    assert args.output_dir == "outputs"
    assert args.model == "yolov8n.pt"
    assert args.confidence == 0.25
    assert args.no_save is False


def test_collect_images_single_file(image_file):
    assert cli.collect_images(image_file) == [image_file]


def test_collect_images_folder_filters_non_images(image_file):
    folder = image_file.parent
    (folder / "notes.txt").write_text("ignore me")
    assert cli.collect_images(folder) == [image_file]


def test_collect_images_empty_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        cli.collect_images(tmp_path)


def test_main_writes_outputs(fake_detector, image_file, tmp_path, capsys):
    out_dir = tmp_path / "out"
    code = cli.main([str(image_file), "-o", str(out_dir)])
    assert code == 0

    annotated = out_dir / "blank_detected.jpg"
    assert annotated.is_file()
    report = json.loads((out_dir / "detections.json").read_text())
    assert report[str(image_file)] == [
        {"label": "cup", "confidence": 0.77, "x1": 10, "y1": 10, "x2": 60, "y2": 60}
    ]
    captured = capsys.readouterr().out
    assert "1 object(s)" in captured
    assert "cup" in captured


def test_main_no_save(fake_detector, image_file, tmp_path, capsys):
    out_dir = tmp_path / "out"
    assert cli.main([str(image_file), "-o", str(out_dir), "--no-save"]) == 0
    assert not out_dir.exists()
    assert "cup" in capsys.readouterr().out


def test_main_missing_source_returns_1(fake_detector, tmp_path, capsys):
    assert cli.main([str(tmp_path / "missing.jpg"), "--no-save"]) == 1
    assert "error:" in capsys.readouterr().err


@pytest.mark.slow
def test_end_to_end_real_model(sample_image_path: Path, tmp_path: Path):
    """Real YOLOv8n run on the bundled sample photo (downloads weights once)."""
    out_dir = tmp_path / "out"
    code = cli.main([str(sample_image_path), "-o", str(out_dir), "--device", "cpu"])
    assert code == 0
    report = json.loads((out_dir / "detections.json").read_text())
    detections = report[str(sample_image_path)]
    assert detections, "expected at least one detection on the sample image"
    labels = {d["label"] for d in detections}
    assert labels & {"person", "bus", "car", "truck"}
    assert all(0.0 <= d["confidence"] <= 1.0 for d in detections)
    assert (out_dir / "bus_detected.jpg").is_file()
