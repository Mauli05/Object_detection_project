"""Command-line interface: ``python detect.py image.jpg``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from .detector import ObjectDetector, draw_detections, load_image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="detect",
        description="Detect objects in an image (or every image in a folder) with YOLOv8.",
    )
    parser.add_argument("source", help="Path to an image file or a folder of images")
    parser.add_argument(
        "-o",
        "--output-dir",
        default="outputs",
        help="Folder where annotated images and JSON results are written (default: outputs)",
    )
    parser.add_argument(
        "-m", "--model", default="yolov8n.pt", help="YOLO weights to use (default: yolov8n.pt)"
    )
    parser.add_argument(
        "-c",
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum confidence threshold between 0 and 1 (default: 0.25)",
    )
    parser.add_argument(
        "--device", default=None, help="Torch device, e.g. cpu or cuda:0 (default: auto)"
    )
    parser.add_argument(
        "--no-save", action="store_true", help="Only print results, do not write files"
    )
    return parser


def collect_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"No images found in folder: {source}")
        return files
    raise FileNotFoundError(f"Source does not exist: {source}")


def run(args: argparse.Namespace) -> dict:
    """Run detection for the parsed arguments and return the full result mapping."""
    images = collect_images(Path(args.source))
    detector = ObjectDetector(
        model_name=args.model, confidence=args.confidence, device=args.device
    )
    output_dir = Path(args.output_dir)
    if not args.no_save:
        output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, list[dict]] = {}
    for image_path in images:
        detections = detector.detect(image_path)
        report[str(image_path)] = [d.to_dict() for d in detections]
        if not args.no_save:
            annotated = draw_detections(load_image(image_path), detections)
            out_path = output_dir / f"{image_path.stem}_detected{image_path.suffix}"
            cv2.imwrite(str(out_path), annotated)

    if not args.no_save:
        (output_dir / "detections.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for image, detections in report.items():
        print(f"{image}: {len(detections)} object(s)")
        for det in detections:
            print(
                f"  {det['label']:<12} {det['confidence']:.2f}  "
                f"box=({det['x1']}, {det['y1']}, {det['x2']}, {det['y2']})"
            )
    if not args.no_save:
        print(f"Annotated images and detections.json written to: {args.output_dir}/")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
