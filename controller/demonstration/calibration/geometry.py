"""Validated observations for calibration using rectangular carton faces.

Each view has its own face-local frame: A=(0,0,0), B=(width,0,0),
C=(width,height,0), D=(0,height,0), in metres. A,B,C,D run clockwise
in the image. Positive Z points into the carton. A different physical face
may be selected in another view; its measured width/height must be supplied.
These per-view frames are NOT a recovered demonstration trajectory.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class View:
    name: str
    split: str
    image: Path
    object_points: np.ndarray
    image_points: np.ndarray
    check_object_points: np.ndarray
    check_image_points: np.ndarray


def rectangle(width: float, height: float) -> np.ndarray:
    if not np.all(np.isfinite([width, height])) or min(width, height) <= 0:
        raise ValueError("Face dimensions must be finite and positive.")
    return np.array([[0, 0, 0], [width, 0, 0], [width, height, 0],
                     [0, height, 0]], dtype=np.float32)
