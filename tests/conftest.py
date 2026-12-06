"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture
def blank_image() -> np.ndarray:
    """A 200x300 grey image with nothing in it."""
    return np.full((200, 300, 3), 127, dtype=np.uint8)


@pytest.fixture
def image_file(tmp_path: Path, blank_image: np.ndarray) -> Path:
    path = tmp_path / "blank.jpg"
    cv2.imwrite(str(path), blank_image)
    return path


@pytest.fixture
def sample_image_path() -> Path:
    """Real photo (people + bus) that ships inside the ultralytics package."""
    from ultralytics.utils import ASSETS

    path = Path(ASSETS) / "bus.jpg"
    if not path.is_file():
        pytest.skip("ultralytics sample asset bus.jpg not available")
    return path
