"""ORION Algorithms 3 and 4, with explicit handling of degenerate translation."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def check_transform(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
        raise ValueError("Expected a finite right-handed rigid transform")
    return matrix


def align_directions(source, target):
    """Shortest rotation, including a deterministic axis for antiparallel vectors."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if min(np.linalg.norm(source), np.linalg.norm(target)) < 1e-9:
        raise ValueError("Cannot align a zero direction")
    source, target = source/np.linalg.norm(source), target/np.linalg.norm(target)
    cross, cosine = np.cross(source, target), np.clip(source @ target, -1., 1.)
    sine = np.linalg.norm(cross)
    if sine < 1e-9:
        if cosine > 0:
            return np.eye(3)
        axis = np.cross(source, np.eye(3)[np.argmin(np.abs(source))])
        return Rotation.from_rotvec(np.pi*axis/np.linalg.norm(axis)).as_matrix()
    return Rotation.from_rotvec(np.arctan2(sine, cosine)*cross/sine).as_matrix()


def interpolate(first, last, fraction):
    """Linear translation and shortest-arc rotation; this is generated motion."""
    first, last = check_transform(first), check_transform(last)
    if not 0 <= fraction <= 1:
        raise ValueError("Interpolation fraction must be in [0, 1]")
    result = np.eye(4)
    result[:3, 3] = (1-fraction)*first[:3, 3]+fraction*last[:3, 3]
    result[:3, :3] = Slerp([0, 1], Rotation.from_matrix(np.stack([first[:3, :3], last[:3, :3]])))(fraction).as_matrix()
    return result


def warp(poses, times, start, goal):
    """Warp one pose segment, matching both boundary transforms exactly.

    Normal translation follows Algorithm 3. Rotation multiplication order follows
    Algorithm 4 exactly: relative_rotation @ interpolated_boundary_rotation.
    Actual sample times determine SLERP progress. For a numerically zero endpoint displacement,
    use endpoint-corrected residuals instead of dividing by an almost-zero chord.
    This fallback is an explicitly reported extension, not Algorithm 3 itself.
    """
    poses = np.array([check_transform(pose) for pose in poses])
    start, goal = check_transform(start), check_transform(goal)
    times = np.asarray(times, float)
    if (len(poses) < 2 or times.shape != (len(poses),) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Warp needs increasing times and at least two poses")
    progress = (times-times[0])/(times[-1]-times[0])
    positions = poses[:, :3, 3]
    old_direction, new_direction = positions[-1]-positions[0], goal[:3, 3]-start[:3, 3]
    old_length, new_length = np.linalg.norm(old_direction), np.linalg.norm(new_direction)
    result = np.tile(np.eye(4), (len(poses), 1, 1))
    if min(old_length, new_length) <= np.finfo(float).eps:
        alignment = start[:3, :3] @ poses[0, :3, :3].T
        residual = positions - positions[0] - progress[:, None]*old_direction
        result[:, :3, 3] = start[:3, 3] + progress[:, None]*new_direction + residual @ alignment.T
        mode, scale = "endpoint_corrected_residual_fallback", None
    else:
        alignment = align_directions(old_direction, new_direction)
        scale = float(new_length/old_length)
        result[:, :3, 3] = scale*(positions-positions[0]) @ alignment.T + start[:3, 3]
        mode = "orion_algorithm_3"
    aligned = alignment @ poses[:, :3, :3]
    relative = aligned @ aligned[0].T
    boundaries = Rotation.from_matrix(np.stack([start[:3, :3], relative[-1].T @ goal[:3, :3]]))
    result[:, :3, :3] = relative @ Slerp([0, 1], boundaries)(progress).as_matrix()
    # Guard round-off at the public interface, without altering interior samples.
    result[0], result[-1] = start, goal
    return result, {"translation_method": mode, "translation_scale": scale,
                    "rotation_method": "orion_algorithm_4_time_parameterized",
                    "source_chord_m": float(old_length), "target_chord_m": float(new_length)}
