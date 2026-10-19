"""Fixed-camera, rigid-object gap fitting with an explicit smoothness prior.

The camera and the two observed poses on each side of a gap stay fixed. Only
missing poses are optimized. The objective combines robust image reprojection
with integrated squared acceleration of the eight rigid carton corners. There
is no support plane, destination pose, grasp, or robot trajectory in this module.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from controller.demonstration.reconstruction.gap_study import predict
from controller.demonstration.reconstruction.pose import cuboid


def acceleration_residual(corners, times, diagonal, weight):
    """Nonuniform finite differences, weighted as a time integral.

    Dividing by the measured object diagonal makes translation/rotation coupling
    depend on object geometry rather than an arbitrary radians-to-metres factor.
    Weight has units s^3; it is a regularization hyperparameter, not a motion cap.
    """
    dt = np.diff(times)
    midpoint_dt = (dt[:-1] + dt[1:]) / 2
    velocity = np.diff(corners, axis=0) / dt[:, None, None]
    acceleration = np.diff(velocity, axis=0) / midpoint_dt[:, None, None]
    return (acceleration / diagonal
            * np.sqrt(weight * midpoint_dt / corners.shape[1])[:, None, None])


def robust_image_residual(error_px, scale_px):
    """Radial soft-L1: robustify each 2D corner, not the smoothness prior.

    Its squared norm equals 2*(sqrt(1+||error/scale||^2)-1). The algebraically
    equivalent form below is stable at zero. No observations are discarded.
    """
    scaled = error_px / scale_px
    norm_squared = np.sum(scaled * scaled, axis=1)
    return scaled * np.sqrt(2 / (np.sqrt(1 + norm_squared) + 1))[:, None]


def fit_gap(rows, observations, points, dimensions, camera, start, stop,
            fitting_frames, weight, settings, initialization="pchip_slerp"):
    """Fit [start, stop), reading image data ONLY from fitting_frames.

    Hidden-frame poses are never read. All initialization comes from the four
    outside anchors. This contract also permits validation on artificial gaps.
    The anchors are noisy estimates, not ground truth; uncertainty in them is
    not eliminated by optimizing the intervening frames.
    """
    anchors = [start - 2, start - 1, stop, stop + 1]
    if start >= stop or anchors[0] < 0 or anchors[-1] >= len(rows):
        raise ValueError("A gap needs two anchor frames on each side")
    for i in anchors:
        if not rows[i]["pose_valid_for_diagnostics"] or rows[i]["T_camera_carton"] is None:
            raise ValueError("Gap anchors must have valid raw diagnostic poses")
    fitting_frames = set(fitting_frames)
    if not fitting_frames.issubset(range(start, stop)):
        raise ValueError("Fitting frames must belong to the gap")
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("Regularization weight must be positive")
    indices = list(range(start - 2, stop + 2))
    times = np.array([rows[i]["timestamp_seconds"] for i in indices], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be finite and strictly increasing")
    dimensions = np.asarray(dimensions, dtype=float)
    if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError("Carton dimensions must be positive finite metres")
    diagonal = np.linalg.norm(dimensions)
    geometry = cuboid(dimensions)
    matrices = predict(rows, anchors, indices, initialization)
    count = stop - start
    # Dimensionless translation and rotation increments improve numerical scaling.
    base_rotation = matrices[2:-2, :3, :3].copy()
    base_position = matrices[2:-2, :3, 3].copy()
    observed_frames, observed_xyz, observed_uv = [], [], []
    for frame in sorted(fitting_frames):
        for point in observations[frame]["points"]:
            if point["valid"] and point["id"] in points:
                observed_frames.append(frame - start + 2)
                observed_xyz.append(points[point["id"]])
                observed_uv.append(point["uv_px"])
    observed_frames = np.asarray(observed_frames, dtype=int)
    observed_xyz = np.asarray(observed_xyz, dtype=float).reshape(-1, 3)
    observed_uv = np.asarray(observed_uv, dtype=float).reshape(-1, 2)
    if not np.isfinite(observed_uv).all() or not np.isfinite(observed_xyz).all():
        raise ValueError("Fitting observations must be finite")

    def decode(parameters):
        delta = parameters.reshape(count, 6)
        result = matrices.copy()
        result[2:-2, :3, :3] = Rotation.from_rotvec(delta[:, :3]).as_matrix() @ base_rotation
        result[2:-2, :3, 3] = base_position + diagonal * delta[:, 3:]
        return result

    def residual(parameters):
        poses = decode(parameters)
        corners = np.einsum("nij,kj->nki", poses[:, :3, :3], geometry) + poses[:, None, :3, 3]
        smooth = acceleration_residual(corners, times, diagonal, weight).ravel()
        if not len(observed_frames):
            return smooth
        camera_xyz = (np.einsum("nij,nj->ni", poses[observed_frames, :3, :3], observed_xyz)
                      + poses[observed_frames, :3, 3])
        uv = cv2.projectPoints(camera_xyz, np.zeros(3), np.zeros(3),
                               camera[0], camera[1])[0].reshape(-1, 2)
        image = robust_image_residual(uv - observed_uv, settings["robust_scale_px"])
        return np.r_[image.ravel(), smooth]

    # A pixel residual depends on one pose; acceleration on three consecutive
    # poses. Sparsity makes finite differencing affordable without a new framework.
    image_size = 2 * len(observed_frames)
    corner_size = len(geometry) * 3
    sparsity = lil_matrix((image_size + (len(indices) - 2) * corner_size, count * 6), dtype=int)
    for j, local_frame in enumerate(observed_frames):
        column = (local_frame - 2) * 6
        sparsity[j * 2:j * 2 + 2, column:column + 6] = 1
    for j in range(len(indices) - 2):
        for local_frame in range(j, j + 3):
            if 2 <= local_frame < count + 2:
                column = (local_frame - 2) * 6
                offset = image_size + j * corner_size
                sparsity[offset:offset + corner_size, column:column + 6] = 1
    result = least_squares(
        residual, np.zeros(count * 6), jac_sparsity=sparsity.tocsr(),
        method="trf", x_scale="jac", loss="linear",
        max_nfev=settings["max_nfev"], ftol=settings["ftol"],
        xtol=settings["xtol"], gtol=settings["gtol"],
    )
    fitted = decode(result.x)[2:-2]
    corners = np.einsum("nij,kj->nki", fitted[:, :3, :3], geometry) + fitted[:, None, :3, 3]
    positive_depth = bool(np.all(corners[:, :, 2] > 0))
    diagnostics = {
        "converged": bool(result.success), "positive_depth": positive_depth,
        "usable_solver_result": bool(result.success and positive_depth),
        "termination_status": int(result.status), "message": result.message,
        "function_evaluations": int(result.nfev), "cost": float(result.cost),
        "optimality": float(result.optimality), "fitted_corner_observations": len(observed_frames),
        "weight_s3": float(weight), "initialization": initialization,
        "fitting_frames": sorted(fitting_frames), "anchors": anchors,
    }
    return fitted, diagnostics
