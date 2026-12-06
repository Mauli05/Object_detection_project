#!/usr/bin/env python3
"""Entry point so the project can be run as ``python detect.py <image>``."""

import sys

from object_detector.cli import main

if __name__ == "__main__":
    sys.exit(main())
