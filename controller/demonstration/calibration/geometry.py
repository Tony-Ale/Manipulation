"""Validated observations for calibration using rectangular carton faces.

Each view has its own face-local frame: A=(0,0,0), B=(width,0,0),
C=(width,height,0), D=(0,height,0), in metres. A,B,C,D run clockwise
in the image. Positive Z points into the carton. A different physical face
may be selected in another view; its measured width/height must be supplied.
These per-view frames are NOT a recovered demonstration trajectory.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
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


def load_observations(path: Path) -> tuple[dict, list[View]]:
    """Reject malformed or ambiguous inputs instead of silently fitting them."""
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported annotation schema.")
    size = document["image_size"]
    if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("image_size must contain positive integer width and height.")
    names, views = set(), []
    for item in document["views"]:
        name = item["id"]
        if name in names:
            raise ValueError(f"Duplicate view: {name}")
        names.add(name)
        if item["split"] not in {"train", "validation"}:
            raise ValueError(f"Invalid split for {name}")
        points = np.asarray(item["corners_px"], dtype=np.float32)
        if (points.shape != (4, 2) or not np.all(np.isfinite(points))
                or np.any(points < 0) or np.any(points >= size)):
            raise ValueError(f"Invalid image coordinates in {name}")
        # A clockwise polygon in downward-positive image coordinates has positive area.
        if not cv2.isContourConvex(points) or cv2.contourArea(points, oriented=True) <= 100:
            raise ValueError(f"Corners must form a clockwise, nondegenerate rectangle in {name}")
        check = item.get("check_points", [])
        check_3d = np.asarray([p["xyz_m"] for p in check], dtype=np.float32).reshape(-1, 3)
        check_2d = np.asarray([p["uv_px"] for p in check], dtype=np.float32).reshape(-1, 2)
        if (not np.all(np.isfinite(check_3d)) or not np.all(np.isfinite(check_2d))
                or np.any(check_2d < 0) or np.any(check_2d >= size)):
            raise ValueError(f"Invalid independent check points in {name}")
        if check and np.any(check_3d[:, 2] <= 0):
            raise ValueError("Check points must lie behind the selected face, not duplicate fit points.")
        views.append(View(name, item["split"], (path.parent / item["image"]).resolve(),
                          rectangle(*item["face_size_m"]), points, check_3d, check_2d))
    if sum(v.split == "train" for v in views) < 6:
        raise ValueError("At least six training views are required.")
    if sum(v.split == "validation" for v in views) < 3:
        raise ValueError("At least three held-out views are required.")
    return document, views
