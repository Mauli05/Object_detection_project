# Object Detection Project

A small, tested object detection tool built on [Ultralytics YOLOv8](https://docs.ultralytics.com/).
Give it an image (or a folder of images) and it returns the objects it finds,
writes an annotated copy of each image, and saves the results as JSON.

Uses the pretrained `yolov8n` model, which knows the 80 COCO classes
(person, car, dog, cup, laptop, ...). Weights (~6 MB) are downloaded automatically on first run.

## Project layout

```
.
├── detect.py                 # entry point: python detect.py <image>
├── object_detector/
│   ├── __init__.py
│   ├── detector.py           # ObjectDetector class, Detection dataclass, drawing helper
│   └── cli.py                # argument parsing and output writing
├── tests/
│   ├── conftest.py
│   ├── test_detector.py      # unit tests (no model needed)
│   └── test_cli.py           # CLI tests + one real end-to-end run
├── requirements.txt
└── pyproject.toml
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

CPU-only machines can install a much smaller PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Usage

```bash
# one image
python detect.py path/to/photo.jpg

# every image in a folder, custom confidence and output folder
python detect.py path/to/folder -c 0.4 -o results

# just print, don't write files
python detect.py photo.jpg --no-save
```

Example output:

```
path/to/photo.jpg: 3 object(s)
  person       0.89  box=(48, 398, 245, 902)
  bus          0.87  box=(22, 231, 805, 756)
  person       0.85  box=(669, 392, 809, 877)
Annotated images and detections.json written to: outputs/
```

`outputs/` will contain `<name>_detected.<ext>` (image with boxes drawn) and
`detections.json`:

```json
{
  "path/to/photo.jpg": [
    {"label": "person", "confidence": 0.89, "x1": 48, "y1": 398, "x2": 245, "y2": 902}
  ]
}
```

Options:

| Flag | Default | Meaning |
|------|---------|---------|
| `-o, --output-dir` | `outputs` | Where annotated images and JSON go |
| `-m, --model` | `yolov8n.pt` | Any Ultralytics weights (`yolov8s.pt`, a custom `.pt`, ...) |
| `-c, --confidence` | `0.25` | Minimum confidence to keep a detection |
| `--device` | auto | `cpu`, `cuda:0`, ... |
| `--no-save` | off | Print results only |

## Use it from Python

```python
from object_detector import ObjectDetector, draw_detections
import cv2

detector = ObjectDetector(confidence=0.3)
detections = detector.detect("photo.jpg")
for d in detections:
    print(d.label, d.confidence, (d.x1, d.y1, d.x2, d.y2))

annotated = draw_detections(cv2.imread("photo.jpg"), detections)
cv2.imwrite("photo_detected.jpg", annotated)
```

## Running the tests

```bash
pytest                 # all tests, incl. one real model run (~10 s on CPU)
pytest -m "not slow"   # fast unit tests only, no model download
```
