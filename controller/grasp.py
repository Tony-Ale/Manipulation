"""ORION RGB geometry grasp heuristic, adapted to the native articulated G1 hand."""

import mujoco
import numpy as np
from itertools import permutations, product
from scipy.spatial.transform import Rotation

from environment.model import HAND_NAMES
from .ik import InverseKinematics

def cube_rotations():
    """The 24 proper axis assignments of a cuboid; no preferred task yaw."""
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            rotation = np.eye(3)[:, order] @ np.diag(signs)
            if np.linalg.det(rotation) > 0:
                yield rotation


def hand_vertices(model, data, site, names=None):
    """Collision-mesh vertices expressed in the existing wrist/tool site frame."""
    result = {}
    origin, rotation = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        if not name.startswith(("right_hand_", "right_wrist_yaw_link")) or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if names is not None and name not in names:
            continue
        mesh = model.geom_dataid[geom]
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        offset, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = (model.mesh_vert[offset:offset + count] @ data.geom_xmat[geom].reshape(3, 3).T
                 + data.geom_xpos[geom])
        result[name] = (world - origin) @ rotation
    if not result:
        raise ValueError("Native hand collision meshes are unavailable")
    return result


def opposition_frame(vertices):
    """Locate facing support planes of thumb and index/middle distal meshes."""
    thumb = np.vstack([v for name, v in vertices.items() if "thumb_2_link" in name])
    fingers = np.vstack([v for name, v in vertices.items() if "index_1_link" in name or "middle_1_link" in name])
    axis = fingers.mean(axis=0) - thumb.mean(axis=0)
    axis /= np.linalg.norm(axis)
    thumb_point = thumb[np.argmax(thumb @ axis)]
    finger_point = fingers[np.argmin(fingers @ axis)]
    centre = (thumb_point + finger_point) / 2
    palm = np.vstack([v for name, v in vertices.items() if "palm" in name]).mean(axis=0)
    forward = centre - palm
    forward -= axis * (forward @ axis)
    forward /= np.linalg.norm(forward)
    return centre, np.column_stack([axis, np.cross(forward, axis), forward]), float((finger_point - thumb_point) @ axis)

def native_hand_targets(scene):
    """Map open/close to native ranges, not tuned grasp angles.
    ORION supplies binary grip status; a multi-finger G1 needs this anatomical
    mapping. Thumb abduction stays at the asset's standing-keyframe value.
    """
    ranges = np.array([scene.model.joint(name).range for name in HAND_NAMES])
    opening = np.clip(np.zeros(len(HAND_NAMES)), ranges[:, 0], ranges[:, 1])
    closing = opening.copy()
    opening[0] = closing[0] = scene.home[HAND_NAMES[0]]
    opening[1] = ranges[1, 1]
    closing[1:3] = ranges[1:3, 0]
    closing[3:] = ranges[3:, 1]
    return opening, closing


def sample_hand_geometry(scene, settings):
    """Sample native collision meshes along grip closure; no success-based tuning."""
    data = mujoco.MjData(scene.model)
    data.qpos[:] = scene.data.qpos
    opening, closing = native_hand_targets(scene)
    shapes = []
    for fraction in np.linspace(0., 1., settings["closure_samples"]):
        data.qpos[scene.hand_q] = opening + fraction * (closing - opening)
        mujoco.mj_forward(scene.model, data)
        vertices = hand_vertices(scene.model, data, scene.model.site("grasp").id)
        centre, rotation, span = opposition_frame(vertices)
        shapes.append((fraction, centre, rotation, span, np.vstack(list(vertices.values()))))
    return shapes, opening, closing


def generate_grasp_candidates(scene, shapes, settings):
    """ORION Appendix A.2 uses mesh geometry. Here measured cuboid faces and
    native hand meshes determine opposition, orientation and reaching clearance.
    """
    object_pose = scene.pose("carton")
    half = np.asarray(scene.parameters["carton_size"]) / 2
    angles = np.linspace(-np.pi / 2, np.pi / 2, settings["roll_samples"] + 2)[1:-1]
    for assignment in cube_rotations():
        if (-object_pose[:3, :3] @ assignment[:, 2])[2] <= 0:
            continue
        width = float(np.abs(assignment[:, 0]) @ (2 * half))
        fitting = [shape for shape in shapes if shape[3] <= width]
        if shapes[0][3] < width or not fitting:
            continue
        _, centre, pinch, _, _ = fitting[0]
        sweep = np.vstack([shape[4] for shape in shapes])
        for angle in angles:
            pose = np.eye(4)
            pose[:3, :3] = object_pose[:3, :3] @ assignment @ Rotation.from_rotvec([angle, 0., 0.]).as_matrix() @ pinch.T
            pose[:3, 3] = object_pose[:3, 3] - pose[:3, :3] @ centre
            world_sweep = sweep @ pose[:3, :3].T + pose[:3, 3]
            shift = max(0., scene.parameters["table_height"] - float(world_sweep[:, 2].min()))
            if shift > float(np.abs(object_pose[2, :3]) @ half):
                continue
            pose[2, 3] += shift
            hand = shapes[0][4] @ pose[:3, :3].T + pose[:3, 3]
            clearance = max(0., object_pose[2, 3] + float(np.abs(object_pose[2, :3]) @ half) - hand[:, 2].min())
            for geom in range(scene.model.ngeom):
                if not scene.model.geom(geom).name.startswith("container_"):
                    continue
                position, extent = scene.data.geom_xpos[geom], scene.model.geom_size[geom]
                if np.all(hand[:, :2].max(0) >= position[:2] - extent[:2]) and np.all(hand[:, :2].min(0) <= position[:2] + extent[:2]):
                    clearance = max(clearance, position[2] + extent[2] - hand[:, 2].min())
            pregrasp = pose.copy()
            pregrasp[2, 3] += clearance
            yield {"pose": pose, "pregrasp": pregrasp, "width": width}


def select_grasp(scene, candidates, settings):
    """Select by IK pose fit and joint travel, not by trial task successes.
    This G1 selection rule is an explicit adaptation of ORION's geometry heuristic.
    """
    solver = InverseKinematics(scene, settings)
    best, diagnostics = None, []
    for candidate in candidates:
        q, error = solver.fit(scene.data.qpos.copy(), candidate["pose"])
        travel = float(np.linalg.norm(q[scene.arm_q] - scene.data.qpos[scene.arm_q]))
        score = (not error["converged"], error["position"] / settings["position_tolerance"]
                 + error["angle"] / settings["orientation_tolerance"], travel)
        diagnostics.append({**error, "joint_travel": travel, "width": candidate["width"]})
        if best is None or score < best[0]:
            best = score, candidate
    if best is None:
        raise ValueError("No cuboid face pair fits the sampled native hand geometry")
    return best[1], diagnostics


def plan_grasp(scene, config):
    """Geometry -> candidates -> native-limit IK -> object-to-hand transform."""
    shapes, opening, closing = sample_hand_geometry(scene, config["grasp"])
    candidates = generate_grasp_candidates(scene, shapes, config["grasp"])
    grasp, diagnostics = select_grasp(scene, candidates, config["ik"])
    return {**grasp, "object_to_hand": np.linalg.inv(scene.pose("carton")) @ grasp["pose"],
            "opening": opening, "closing": closing, "diagnostics": diagnostics}
