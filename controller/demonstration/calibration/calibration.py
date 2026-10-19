"""Fit camera intrinsics and evaluate poses without leaking validation points.

The input contains measured rectangular faces, not detected chessboards or markers.
Distortion models are intentionally low-order: four corners per view do not justify
an unrestricted rational lens model. All residuals are in original image pixels.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import View


MODELS = ("pinhole", "radial1", "radial2")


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


def fit(views: list[View], size: tuple[int, int], model: str = "pinhole",
        focal_guess: float | None = None) -> Camera:
    """Estimate fx, fy, cx, cy and optionally k1/k2 from training views only."""
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")
    if len(views) < 3 or any(v.split != "train" for v in views):
        raise ValueError("fit() requires at least three training views; no held-out views.")
    width, height = size
    focal = focal_guess if focal_guess is not None else (width + height) / 2
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError("Initial focal length must be positive and finite.")
    matrix = np.array([[focal, 0., width / 2], [0., focal, height / 2], [0., 0., 1.]])
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST
             | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6)
    if model == "pinhole":
        flags |= cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2
    elif model == "radial1":
        flags |= cv2.CALIB_FIX_K2
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        [v.object_points for v in views], [v.image_points for v in views], size,
        matrix, np.zeros(5), flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-10))
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(distortion)):
        raise ValueError("Calibration produced non-finite parameters.")
    return Camera(matrix, distortion.ravel(), float(rms), model)


def pose(view: View, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Choose a positive-depth planar pose using ONLY the four face corners.

    IPPE exposes the two planar candidates. Refine each and select by face residual;
    the independent side-face check points must never select or refine this pose.
    """
    result = cv2.solvePnPGeneric(view.object_points, view.image_points, camera.matrix,
                                 camera.distortion, flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    for rotation, translation in zip(result[1], result[2]):
        rotation, translation = cv2.solvePnPRefineLM(
            view.object_points, view.image_points, camera.matrix, camera.distortion,
            rotation.copy(), translation.copy())
        rotation_matrix = cv2.Rodrigues(rotation)[0]
        depths = (view.object_points @ rotation_matrix.T + translation.ravel())[:, 2]
        if np.min(depths) <= 0:
            continue
        residual = project(view.object_points, rotation, translation, camera) - view.image_points
        candidates.append((float(np.sum(residual ** 2)), rotation, translation))
    if not candidates:
        raise ValueError(f"No positive-depth pose for {view.name}")
    _, rotation, translation = min(candidates, key=lambda item: item[0])
    return rotation, translation


def evaluate(view: View, camera: Camera) -> dict:
    rotation, translation = pose(view, camera)
    predicted = project(view.object_points, rotation, translation, camera)
    errors = np.linalg.norm(predicted - view.image_points, axis=1)
    check_predicted = np.empty((0, 2))
    check_errors = np.empty(0)
    if len(view.check_object_points):
        check_predicted = project(view.check_object_points, rotation, translation, camera)
        check_errors = np.linalg.norm(check_predicted - view.check_image_points, axis=1)
    return {"id": view.name, "split": view.split,
            "face_rms_px": float(np.sqrt(np.mean(errors ** 2))),
            "face_errors_px": errors.tolist(), "projected_face_px": predicted.tolist(),
            "independent_errors_px": check_errors.tolist(),
            "projected_checks_px": check_predicted.tolist(),
            "rvec": rotation.ravel().tolist(), "tvec_m": translation.ravel().tolist()}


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


def leave_one_out(views: list[View], size: tuple[int, int], model: str) -> dict:
    """Training-only sensitivity: drop each view, refit, predict its face/check points."""
    parameters, results, failures = [], [], []
    for index, held in enumerate(views):
        try:
            camera = fit(views[:index] + views[index+1:], size, model)
            if not radial_is_monotonic(camera, size):
                raise ValueError("Non-monotonic radial distortion")
            parameters.append([camera.matrix[0, 0], camera.matrix[1, 1],
                               camera.matrix[0, 2], camera.matrix[1, 2]])
            results.append(evaluate(held, camera))
        except (cv2.error, ValueError) as error:
            failures.append({"id": held.name, "error": str(error)})
    values = np.array(parameters)
    return {"parameters_fx_fy_cx_cy": parameters, "views": results, "failures": failures,
            "parameter_min": values.min(axis=0).tolist() if len(values) else None,
            "parameter_max": values.max(axis=0).tolist() if len(values) else None,
            "face_rms_px": float(np.sqrt(np.mean([v["face_rms_px"]**2 for v in results])))
            if results else None}
