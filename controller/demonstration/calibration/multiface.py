"""Joint camera/pose calibration from fixed, measured cuboid corners.

Unlike the original planar baseline, the fit includes non-coplanar observations.
Single-face training views can add coverage; held-out poses must be non-coplanar.
Camera parameters are shared across training frames; carton dimensions never vary.
Independent check points are excluded from both camera and pose optimisation.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from .calibration import Camera, project
from .geometry import View


def load_multiface(path: Path) -> tuple[dict, list[View]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 2:
        raise ValueError("Expected multi-face annotation schema 2.")
    size = document["image_size"]
    if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("Invalid image size.")
    dimensions = np.asarray(document["carton_dimensions_m"], dtype=float)
    if dimensions.shape != (3,) or not np.all(np.isfinite(dimensions)) or np.any(dimensions <= 0):
        raise ValueError("Invalid carton dimensions.")
    views, names = [], set()
    for item in document["views"]:
        if item["id"] in names or item["split"] not in {"train", "validation", "diagnostic"}:
            raise ValueError("Duplicate view or invalid split.")
        names.add(item["id"])
        extent = np.asarray(item["axis_dimensions_m"], dtype=float)
        if extent.shape != (3,) or not np.allclose(np.sort(extent), np.sort(dimensions), atol=1e-9):
            raise ValueError("Per-view axes must permute the measured carton dimensions.")
        groups = []
        keys = set()
        for field in ("fit_points", "check_points"):
            xyz = np.asarray([p["xyz_m"] for p in item[field]], dtype=float).reshape(-1, 3)
            uv = np.asarray([p["uv_px"] for p in item[field]], dtype=float).reshape(-1, 2)
            if (not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(uv))
                    or np.any(uv < 0) or np.any(uv >= size)):
                raise ValueError("Invalid corner coordinates.")
            if not np.all(np.isclose(xyz, 0, atol=1e-9) | np.isclose(xyz, extent, atol=1e-9)):
                raise ValueError("Every 3D point must be a measured cuboid corner.")
            for point in xyz:
                key = tuple(np.round(point, 9))
                if key in keys:
                    raise ValueError("Duplicate corner or leakage between fit and check points.")
                keys.add(key)
            groups.append((xyz, uv))
        xyz, uv = groups[0]
        rank = np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) if len(xyz) else 0
        if len(xyz) < 4 or rank < 2 or (item["split"] != "train" and rank < 3):
            raise ValueError("Need four fitted corners; held-out poses must be non-coplanar.")
        if item["split"] == "validation" and not len(groups[1][0]):
            raise ValueError("Validation needs a corner excluded from pose fitting.")
        views.append(View(item["id"], item["split"], (path.parent / item["image"]).resolve(),
                          xyz, uv, *groups[1]))
    if sum(v.split == "train" for v in views) < 6:
        raise ValueError("At least six multi-face training views are required.")
    if sum(v.split == "validation" for v in views) < 3:
        raise ValueError("At least three held-out frames are required.")
    return document, views


def positive_depth(view: View, rotation: np.ndarray, translation: np.ndarray) -> bool:
    depths = (view.object_points @ cv2.Rodrigues(rotation)[0].T + translation.ravel())[:, 2]
    return bool(np.all(depths > 1e-6))


def solve_pose(view: View, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Solve using fitted points only; checks cannot choose the pose candidate."""
    candidates = cv2.solvePnPGeneric(view.object_points, view.image_points, camera.matrix,
                                     camera.distortion, flags=cv2.SOLVEPNP_SQPNP)
    seeds = list(zip(candidates[1], candidates[2]))
    # Minimal non-coplanar configurations can lead SQPNP + LM into a poor local
    # solution. AP3P supplies alternative seeds; fitted residuals alone select
    # among them. Never use the reserved check corner to resolve ambiguity.
    if len(view.object_points) == 4 and np.linalg.matrix_rank(
            view.object_points - view.object_points.mean(axis=0)) == 3:
        try:
            alternatives = cv2.solvePnPGeneric(view.object_points, view.image_points, camera.matrix,
                                                camera.distortion, flags=cv2.SOLVEPNP_AP3P)
            seeds.extend(zip(alternatives[1], alternatives[2]))
        except cv2.error:
            pass  # Degenerate AP3P triplets must not discard valid SQPNP seeds.
    solutions = []
    for rotation, translation in seeds:
        if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
            continue
        try:
            rotation, translation = cv2.solvePnPRefineLM(
                view.object_points, view.image_points, camera.matrix, camera.distortion,
                rotation.copy(), translation.copy())
        except cv2.error:
            continue
        if positive_depth(view, rotation, translation):
            error = project(view.object_points, rotation, translation, camera) - view.image_points
            solutions.append((float(np.sum(error ** 2)), rotation.ravel(), translation.ravel()))
    if not solutions:
        raise ValueError(f"No positive-depth pose for {view.name}")
    _, rotation, translation = min(solutions, key=lambda entry: entry[0])
    return rotation, translation


def matrix_from(parameters: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = parameters[:4]
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])


def fit_joint(views: list[View], size: tuple[int, int], focal: float = 3000.,
              model: str = "pinhole", aspect: str = "free") -> tuple[Camera, dict]:
    """Robust bundle adjustment with analytic projection Jacobians.

    ``aspect='square'`` shares one focal parameter between fx and fy. This is an
    explicit hypothesis, not a default assumption about a phone's video pipeline.
    Optimised variables: three or four intrinsics, optionally k1, and six pose values
    per view. Broad numerical bounds stop
    invalid focal lengths; hitting a bound is reported as a failed diagnostic.
    """
    if model not in {"pinhole", "radial1"}:
        raise ValueError("Model must be pinhole or radial1.")
    if aspect not in {"free", "square"}:
        raise ValueError("Aspect must be free or square.")
    shared = 4 if model == "pinhole" else 5
    if len(views) < 3 or any(v.split != "train" for v in views):
        raise ValueError("Joint fitting accepts training views only (at least three).")
    if sum(np.linalg.matrix_rank(v.object_points - v.object_points.mean(axis=0)) == 3
           for v in views) < 3:
        raise ValueError("Joint fitting requires at least three non-coplanar training views.")
    width, height = size
    initial = [focal, focal, width / 2, height / 2]
    if model == "radial1":
        initial.append(0.)
    seed = Camera(matrix_from(np.asarray(initial)), np.zeros(5), 0., "pinhole")
    for view in views:
        rotation, translation = solve_pose(view, seed)
        initial.extend(rotation)
        initial.extend(translation)
    initial = np.asarray(initial)
    lower, upper = np.full(len(initial), -np.inf), np.full(len(initial), np.inf)
    lower[:4] = [width * .1, width * .1, 0, 0]
    upper[:4] = [width * 10, width * 10, width, height]
    if model == "radial1":
        lower[4], upper[4] = -1., 1.
    lower[shared+5::6] = 1e-5  # Per-view translation Z.
    rows = sum(2 * len(v.object_points) for v in views)

    def residual_and_jacobian(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        matrix = matrix_from(values)
        distortion = np.zeros(5)
        if model == "radial1":
            distortion[0] = values[4]
        residual = np.empty(rows)
        jacobian = np.zeros((rows, len(values)))
        start = 0
        for index, view in enumerate(views):
            offset = shared + 6 * index
            predicted, derivatives = cv2.projectPoints(
                view.object_points, values[offset:offset+3], values[offset+3:offset+6],
                matrix, distortion)
            stop = start + 2 * len(view.object_points)
            residual[start:stop] = (predicted.reshape(-1, 2) - view.image_points).ravel()
            jacobian[start:stop, :4] = derivatives[:, 6:10]
            if model == "radial1":
                jacobian[start:stop, 4] = derivatives[:, 10]
            jacobian[start:stop, offset:offset+6] = derivatives[:, :6]
            start = stop
        return residual, jacobian

    # Expand reduced variables into the original parameter layout. The chain
    # rule adds the fx and fy Jacobian columns when they share a focal parameter.
    expansion = np.eye(len(initial))
    if aspect == "square":
        expansion = np.delete(expansion, 1, axis=1)
        expansion[1, 0] = 1.
        initial = np.delete(initial, 1)
        lower, upper = np.delete(lower, 1), np.delete(upper, 1)
    solution = least_squares(lambda x: residual_and_jacobian(expansion @ x)[0], initial,
                             jac=lambda x: residual_and_jacobian(expansion @ x)[1] @ expansion,
                             bounds=(lower, upper), x_scale="jac", loss="soft_l1",
                             f_scale=5., max_nfev=1000, ftol=1e-10, xtol=1e-10, gtol=1e-8)
    if not solution.success or not np.all(np.isfinite(solution.x)):
        raise ValueError(f"Joint optimisation did not converge: {solution.message}")
    solution.x = expansion @ solution.x
    for index, view in enumerate(views):
        offset = shared + 6 * index
        if not positive_depth(view, solution.x[offset:offset+3], solution.x[offset+3:offset+6]):
            raise ValueError("Joint optimisation put a fitted corner behind the camera.")
    rms = float(np.sqrt(np.mean(np.sum(solution.fun.reshape(-1, 2) ** 2, axis=1))))
    distortion = np.zeros(5)
    if model == "radial1":
        distortion[0] = solution.x[4]
    camera = Camera(matrix_from(solution.x), distortion, rms,
                    "multiface_" + model + ("_square" if aspect == "square" else ""))
    return camera, {"robust_cost": float(solution.cost), "training_rms_px": rms,
                    "aspect": aspect,
                    "evaluations": solution.nfev, "bound_hit": bool(np.any(solution.active_mask)),
                    "poses": solution.x[shared:].reshape(-1, 6).tolist()}


def evaluate_multiface(view: View, camera: Camera) -> dict:
    rotation, translation = solve_pose(view, camera)
    fitted = project(view.object_points, rotation, translation, camera)
    checks = (project(view.check_object_points, rotation, translation, camera)
              if len(view.check_object_points) else np.empty((0, 2)))
    errors = np.linalg.norm(fitted - view.image_points, axis=1)
    return {"id": view.name, "split": view.split, "fit_rms_px": float(np.sqrt(np.mean(errors ** 2))),
            "fit_errors_px": errors.tolist(), "projected_fit_px": fitted.tolist(),
            "check_errors_px": np.linalg.norm(checks - view.check_image_points, axis=1).tolist(),
            "projected_checks_px": checks.tolist(), "rvec": rotation.tolist(), "tvec_m": translation.tolist()}
