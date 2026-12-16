"""Sample a variable opening that fits the nominal carry without an extra turn."""
import numpy as np
from scipy.spatial.transform import Rotation
from types import SimpleNamespace

from controller.baseline import adapt_object_path, object_path_endpoints, transfer_carrying_motion
from controller.warp import PoseTrajectory
from environment.cases import invalid_layout
from environment.model import resolve_scene


def descent_span(environment, case, geometry, demo):
    scene = resolve_scene(environment, geometry, case)
    container, obj = np.eye(4), np.eye(4)
    container[:3, 3] = [*scene["container_xy"], scene["table_height"]]
    obj[:3, :3] = Rotation.from_euler("z", case["object_yaw_deg"], degrees=True).as_matrix()
    obj[:3, 3] = [*case["object_xy"], scene["table_height"] + geometry.size[2] / 2]
    ends = object_path_endpoints(demo, (obj, container), SimpleNamespace(parameters=scene))
    motion, _ = adapt_object_path(demo, ends)
    times, poses, _ = transfer_carrying_motion(demo, motion, obj)
    path = PoseTrajectory(times, poses)
    release = demo.events["release"]["start_seconds"]
    times = np.r_[times[times < release], release]
    matrices = np.stack([path.sample(t) for t in times])
    vertices = geometry.vertices
    projected = vertices @ matrices[:, :3, :3].transpose(0, 2, 1)
    bottom = projected[:, :, 2].min(axis=1) + matrices[:, 2, 3]
    rim = container[2, 3] + scene["container_size"][2] + scene["wall_thickness"]
    radius = np.linalg.norm(vertices, axis=1).max()
    angles = Rotation.from_rotvec(path.rotvecs[:len(times)-1]).magnitude()
    # During SLERP every point is within radius * half-angle of the nearer endpoint.
    # Translation is linear, so this also bounds a possible between-knot rim crossing.
    zmin = np.minimum(matrices[:-1, 2, 3], matrices[1:, 2, 3])
    low = np.minimum(projected[:-1, :, 2].min(1), projected[1:, :, 2].min(1))
    apex = int(bottom.argmax())
    crossing = np.flatnonzero((zmin + low - radius * angles / 2 <= rim)[apex:])
    first = apex + crossing[0] if len(crossing) else len(times)-1
    spans = np.ptp(projected[:, :, :2], axis=1)
    if first == len(times)-1:
        return spans[-1]
    return (np.maximum(spans[:-1], spans[1:]) + radius * angles[:, None])[first:].max(0)


def fit_opening(environment, case, geometry, demo, fraction):
    """Keep the sampled layout and draw within its feasible opening range."""
    variation = environment["scene_variation"]
    span = descent_span(environment, case, geometry, demo)
    if variation.get("fit_all_yaws", False):
        span = np.maximum(span, geometry.footprint_diameter)
    lower = span + 2 * variation["minimum_opening_clearance"]
    maximum = np.asarray(environment["scene"]["container_size"][:2])
    depth = case["container_size"][2]

    def fits(scale):
        case["container_size"] = [*(lower + scale * (maximum - lower)).tolist(), depth]
        return invalid_layout(environment["scene"], case, environment["sampling"]["minimum_clearance"]) is None

    if np.any(lower > maximum) or not fits(0):
        return False
    upper = 1.
    if not fits(upper):
        low, high = 0., 1.
        for _ in range(32):
            middle = (low + high) / 2
            if fits(middle):
                low = middle
            else:
                high = middle
        upper = low
    return fits(fraction * upper)
