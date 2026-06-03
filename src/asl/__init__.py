"""Shared utilities for the ASL detection project.

Kept dependency-light on purpose: importing this package must NOT require
torch/ultralytics, so that `--help` and unit tests work in any environment.
Heavy imports (ultralytics, cv2) live inside the scripts/functions that need them.
"""

from .config import REPO_ROOT, load_class_names, write_data_yaml
from .smoothing import PredictionSmoother
from .device import select_device

__all__ = [
    "REPO_ROOT",
    "load_class_names",
    "write_data_yaml",
    "PredictionSmoother",
    "select_device",
]
