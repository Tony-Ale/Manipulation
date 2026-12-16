"""Camera parameters, projection and distortion checks for the fitted lens."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Camera:
    matrix: np.ndarray
    distortion: np.ndarray
    training_rms: float
    model: str


def project(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray,
            camera: Camera) -> np.ndarray:
    return cv2.projectPoints(points, rotation, translation, camera.matrix,
                             camera.distortion)[0].reshape(-1, 2)


def radial_is_monotonic(camera: Camera, size: tuple[int, int]) -> bool:
    """Check radial mapping and derivative across the full image's approximate FOV."""
    width, height = size
    matrix = camera.matrix
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]])
    normalized = (corners - matrix[:2, 2]) / np.diag(matrix)[:2]
    radius = np.linspace(0, np.max(np.linalg.norm(normalized, axis=1)), 500)
    k1, k2 = camera.distortion[:2]
    scale = 1 + k1 * radius ** 2 + k2 * radius ** 4
    derivative = 1 + 3 * k1 * radius ** 2 + 5 * k2 * radius ** 4
    return bool(np.min(scale) > 0 and np.min(derivative) > 0)
