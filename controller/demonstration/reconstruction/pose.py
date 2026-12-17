"""Small deterministic PnP solver with explicit ambiguity and outlier checks.

Transforms map object coordinates to camera coordinates: p_camera = R p_object+t.
Pixel residuals are in the original image, never the display crop.
"""

from dataclasses import asdict, dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Gates:
    inlier_px: float = 10.0
    rms_px: float = 10.0
    max_px: float = 20.0
    ambiguity_margin_px: float = 1.0
    ambiguity_angle_deg: float = 10.0
    ambiguity_translation_m: float = .02
    max_speed_m_s: float = 2.0
    max_angular_speed_deg_s: float = 720.0
    smoothing_window: int = 5

    def as_dict(self):
        return asdict(self)


def pose_segments(frames):
    """Number consecutive runs of observed poses, leaving gaps unassigned."""
    segments = []
    index = -1
    for frame in frames:
        if frame["T_camera_carton"] is None:
            segments.append(None)
            continue
        if not segments or segments[-1] is None:
            index += 1
        segments.append(index)
    return segments


def serial_pose(matrix):
    """Expand a transform for the task graph and calibration report."""
    if matrix is None:
        return None
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 4x4 pose matrix")
    return {"matrix": matrix.tolist(), "translation_m": matrix[:3, 3].tolist(),
            "quaternion_xyzw": Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()}


def transform(rvec, tvec):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.asarray(rvec, dtype=float))[0]
    result[:3, 3] = np.asarray(tvec).ravel()
    return result


def inverse(matrix):
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result


def apply(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def project(matrix, xyz, camera):
    rotation = cv2.Rodrigues(matrix[:3, :3])[0]
    return cv2.projectPoints(np.asarray(xyz, dtype=float), rotation, matrix[:3, 3],
                             camera[0], camera[1])[0].reshape(-1, 2)


def rotation_distance(first, second):
    relative = first[:3, :3] @ second[:3, :3].T
    return float(np.degrees(Rotation.from_matrix(relative).magnitude()))


def cuboid(dimensions):
    x, y, z = dimensions
    return np.array([[0,0,0], [x,0,0], [x,y,0], [0,y,0],
                     [0,0,z], [x,0,z], [x,y,z], [0,y,z]], dtype=float)


EDGES = ((0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4),
         (0,4), (1,5), (2,6), (3,7))


def _seeds(xyz, uv, camera, robust):
    methods = [cv2.SOLVEPNP_SQPNP]
    rank = np.linalg.matrix_rank(xyz - xyz.mean(axis=0))
    if rank == 2:
        methods.append(cv2.SOLVEPNP_IPPE)
    elif len(xyz) == 4:
        methods.append(cv2.SOLVEPNP_AP3P)
    for method in methods:
        try:
            result = cv2.solvePnPGeneric(xyz, uv, *camera, flags=method)
            yield from zip(result[1], result[2])
        except cv2.error:
            continue  # A degenerate minimal solver need not invalidate other seeds.
    if robust and len(xyz) > 4:
        # At most 15 subsets for our six corners: deterministic minimal-set
        # consensus, without a random RANSAC seed or unbounded sampling budget.
        for subset in combinations(range(len(xyz)), 4):
            indices = list(subset)
            yield from _seeds(xyz[indices], uv[indices], camera, False)


def solve(xyz, uv, camera, gates=Gates(), robust=True):
    """Return a best hypothesis and diagnostics; an invalid pose stays invalid."""
    xyz = np.ascontiguousarray(xyz, dtype=float).reshape(-1, 3)
    uv = np.ascontiguousarray(uv, dtype=float).reshape(-1, 2)
    if len(xyz) != len(uv) or not np.isfinite(xyz).all() or not np.isfinite(uv).all():
        raise ValueError("Invalid PnP correspondences")
    rank = int(np.linalg.matrix_rank(xyz - xyz.mean(axis=0))) if len(xyz) else 0
    empty = {"valid": False, "reason": "insufficient_points", "matrix": None,
             "rms_px": None, "max_px": None, "inliers": [], "geometry_rank": rank,
             "candidate_count": 0, "ambiguous": False}
    if len(xyz) < 4:
        return empty
    if rank < 2:
        return {**empty, "reason": "degenerate_geometry"}
    candidates = []
    for rvec, tvec in _seeds(xyz, uv, camera, robust):
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            continue
        initial = transform(rvec, tvec)
        errors = np.linalg.norm(project(initial, xyz, camera)-uv, axis=1)
        inliers = np.flatnonzero(errors <= gates.inlier_px)
        # Keep an all-point candidate even when initialisation is imperfect.
        fit_indices = inliers if len(inliers) >= 4 else np.arange(len(xyz))
        try:
            rvec, tvec = cv2.solvePnPRefineLM(xyz[fit_indices], uv[fit_indices], *camera,
                                            rvec.copy(), tvec.copy())
        except cv2.error:
            continue
        matrix = transform(rvec, tvec)
        if not np.isfinite(matrix).all() or np.any(apply(matrix, xyz)[:,2] <= 0):
            continue
        errors = np.linalg.norm(project(matrix, xyz, camera)-uv, axis=1)
        inliers = np.flatnonzero(errors <= gates.inlier_px)
        scored = errors[inliers] if len(inliers) >= 4 else errors
        score = float(np.sqrt(np.mean(scored**2)))
        if any(rotation_distance(matrix, other[2]) < .01
               and np.linalg.norm(matrix[:3,3]-other[2][:3,3]) < 1e-5 for other in candidates):
            continue
        candidates.append((len(inliers), score, matrix, errors, inliers))
    if not candidates:
        return {**empty, "reason": "no_positive_depth_solution"}
    candidates.sort(key=lambda value: (-value[0], value[1]))
    count, rms, best, errors, inliers = candidates[0]
    ambiguous = any(other[0] == count and other[1] <= rms + gates.ambiguity_margin_px
                    and (rotation_distance(best, other[2]) > gates.ambiguity_angle_deg
                         or np.linalg.norm(best[:3,3]-other[2][:3,3]) > gates.ambiguity_translation_m)
                    for other in candidates[1:])
    maximum = float(errors[inliers].max()) if len(inliers) else float(errors.max())
    good = count >= 4 and rms <= gates.rms_px and maximum <= gates.max_px and not ambiguous
    reason = "provisional_pose" if good else ("ambiguous_pose" if ambiguous else "reprojection_rejected")
    return {"valid": bool(good), "reason": reason, "matrix": best, "rms_px": rms,
            "max_px": maximum, "all_point_errors_px": errors.tolist(),
            "inliers": inliers.tolist(), "geometry_rank": rank,
            "candidate_count": len(candidates), "ambiguous": ambiguous}


def screen_motion(results, times, centre, gates):
    """Reject implausible adjacent steps; never compare across an observation gap."""
    previous = None
    for index, result in enumerate(results):
        if not result["valid"]:
            previous = None
            continue
        if previous is not None:
            dt = times[index]-times[previous]
            first, second = results[previous]["matrix"], result["matrix"]
            speed = float(np.linalg.norm(apply(second, centre)-apply(first, centre))/dt)
            angular = rotation_distance(first, second)/dt
            result.update(speed_m_s=speed, angular_speed_deg_s=angular)
            if speed > gates.max_speed_m_s or angular > gates.max_angular_speed_deg_s:
                result.update(valid=False, reason="temporal_jump")
                previous = None
                continue
        previous = index


def smooth(results, xyz_rows, uv_rows, camera, gates):
    """Average only within contiguous valid segments; retain raw poses separately."""
    output = [None] * len(results)
    half = gates.smoothing_window // 2
    for index, item in enumerate(results):
        if not item["valid"]:
            continue
        left = right = index
        while left > max(0,index-half) and results[left-1]["valid"]:
            left -= 1
        while right < min(len(results)-1,index+half) and results[right+1]["valid"]:
            right += 1
        matrices = np.array([entry["matrix"] for entry in results[left:right+1]])
        candidate = np.eye(4)
        candidate[:3,:3] = Rotation.from_matrix(matrices[:,:3,:3]).mean().as_matrix()
        candidate[:3,3] = matrices[:,:3,3].mean(axis=0)
        ids = item["inliers"]
        errors = np.linalg.norm(project(candidate, xyz_rows[index][ids], camera)-uv_rows[index][ids], axis=1)
        good = (np.sqrt(np.mean(errors**2)) <= gates.rms_px and errors.max() <= gates.max_px
                and np.all(apply(candidate, xyz_rows[index])[:,2] > 0))
        output[index] = candidate if good else item["matrix"].copy()
    return output
