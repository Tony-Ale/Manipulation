"""Robot-specific reaching: joint-space RRT-Connect, not a new carrying motion."""

import mink
import mujoco
import numpy as np

from environment.model import ARM_NAMES, HAND_NAMES, native_position_bounds
from .ik import InverseKinematics, planning_settings
from .collisions import collision_limit, robot_collision_groups, penetrations


class ApproachRejected(ValueError):
    """The seeded planner rejected this reach from this starting state."""


def approach_key(scene, grasp):
    """Exact inputs to a reach within one plan (fixed model and settings)."""
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(scene.model, spec))
    mujoco.mj_getState(scene.model, scene.data, state, spec)
    goal = grasp["joints"].copy()
    goal[scene.hand_q] = grasp["opening"]
    return state.tobytes(), grasp["pregrasp"].tobytes(), goal.tobytes()


def task_collision_geometries(model):
    """Share native moving-arm and task-obstacle geometry between approach/release."""
    obstacles = {g for g in range(model.ngeom)
                 if model.geom(g).name in ("table", "ground") or model.geom_bodyid[g] == model.body("object").id
                 or model.geom(g).name.startswith("container_")}
    root = model.joint(ARM_NAMES[0]).bodyid[0]
    bodies = {root}
    for body in range(root + 1, model.nbody):
        if model.body_parentid[body] in bodies:
            bodies.add(body)
    moving = {g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies}
    return moving, obstacles


class ReachGeometry:
    """Check arm/hand configurations against native robot and task geometry.

    Checks use zero penetration and native robot collision masks/exclusions.
    """

    def __init__(self, scene, resolution, *, check_object=True):
        self.scene, self.resolution = scene, resolution
        self.data = mujoco.MjData(scene.model)
        self.data.qpos[:] = scene.data.qpos
        self.bounds = np.array(native_position_bounds(scene.model, ARM_NAMES+HAND_NAMES)).T
        self.moving, self.obstacles = task_collision_geometries(scene.model)
        if not check_object:
            # Disable proposal rejection for object contact, not physical contact
            # itself. Native robot, table and container checks remain unchanged.
            self.obstacles.difference_update(scene.object_geoms)
        self.pairs = set(collision_limit(scene.model, [*robot_collision_groups(scene.model),
            (sorted(self.moving), sorted(self.obstacles))]).geom_id_pairs)

    def valid(self, q):
        if not np.isfinite(q).all() or np.any(q < self.bounds[:, 0]) or np.any(q > self.bounds[:, 1]):
            return False
        self.data.qpos[self.scene.joint_q] = q
        # Collision queries need the position stage, not a forward force solve.
        mujoco.mj_fwdPosition(self.scene.model, self.data)
        return not penetrations(self.scene.model, self.data, self.pairs)

    def segment(self, start, goal, *, start_valid=False, goal_valid=False):
        """Discrete swept-path check; resolution is explicit, not a continuous guarantee."""
        count = max(1, int(np.ceil(np.max(np.abs(goal - start)) / self.resolution)))
        fractions = np.linspace(0., 1., count + 1)
        if start_valid:
            fractions = fractions[1:]
        if goal_valid and np.array_equal(start + (goal - start), goal):
            fractions = fractions[:-1]
        return all(self.valid(start + u * (goal - start)) for u in fractions)


def connect_path(start, goal, geometry, settings):
    """Bidirectional RRT-Connect (Kuffner/LaValle); native ranges bound the search."""
    if not geometry.valid(start) or not geometry.valid(goal):
        raise ApproachRejected("Reaching endpoint intersects task geometry or exceeds native limits")
    if geometry.segment(start, goal, start_valid=True, goal_valid=True):
        return np.array([start, goal])
    trees = [([start.copy()], [-1]), ([goal.copy()], [-1])]
    rng = np.random.default_rng(settings["seed"])

    def extend(tree, target):
        nodes, parents = tree
        index = int(np.argmin(np.linalg.norm(np.asarray(nodes) - target, axis=1)))
        delta = target - nodes[index]
        distance = np.linalg.norm(delta)
        next_q = nodes[index] + delta * min(1., settings["extension_rad"] / max(distance, np.finfo(float).eps))
        if not geometry.segment(nodes[index], next_q, start_valid=True):
            return None, False
        parents.append(index)
        nodes.append(next_q)
        return len(nodes) - 1, distance <= settings["extension_rad"]

    def branch(tree, index):
        path = []
        while index != -1:
            path.append(tree[0][index])
            index = tree[1][index]
        return path[::-1]

    for iteration in range(settings["iterations"]):
        first = iteration % 2
        a, b = trees[first], trees[1 - first]
        index, _ = extend(a, rng.uniform(geometry.bounds[:, 0], geometry.bounds[:, 1]))
        if index is None:
            continue
        while True:
            other, reached = extend(b, a[0][index])
            if other is None:
                break
            if reached:
                path = branch(a, index) + branch(b, other)[-2::-1]
                path = path if first == 0 else path[::-1]
                # Deterministic shortcutting removes unnecessary random-tree detours.
                short, i = [path[0]], 0
                while i < len(path) - 1:
                    j = len(path) - 1
                    while j > i + 1 and not geometry.segment(path[i], path[j], start_valid=True, goal_valid=True):
                        j -= 1
                    short.append(path[j])
                    i = j
                return np.asarray(short)
    raise ApproachRejected("Reaching search exhausted its configured iteration budget")


class ReachPath:
    """A planned joint curve and isolated forward-kinematics state."""

    def __init__(self, scene, joints, progress):
        self.model, self.joint_q = scene.model, scene.joint_q
        self.data = mujoco.MjData(scene.model)
        self.data.qpos[:] = scene.data.qpos
        self.joints, self.progress = joints, progress
        self.site = scene.model.site("grasp").id

    def sample(self, fraction):
        self.data.qpos[self.joint_q] = sample_reaching(self.joints, self.progress, fraction)
        mujoco.mj_kinematics(self.model, self.data)
        pose = np.eye(4)
        pose[:3, 3] = self.data.site_xpos[self.site]
        pose[:3, :3] = self.data.site_xmat[self.site].reshape(3, 3)
        return self.data.qpos.copy(), pose


def plan_reaching(scene, pregrasp, opening, config, *, goal):
    """ORION Appendix B leaves reaching robot-specific; use native-limit IK and RRT.

    This plans only the approach. It neither modifies the demonstration nor tests
    task success to select paths. Failed numerical planning is reported explicitly.
    """
    solver = InverseKinematics(scene, planning_settings(config))
    resolution = config["reaching"]["collision_resolution_rad"]
    geometry = ReachGeometry(scene, resolution)
    solver.limits.append(collision_limit(scene.model, [([a], [b]) for a, b in geometry.pairs],
                                         resolution=config['ik']['position_tolerance'], recover_penetration=True))
    fixed = np.setdiff1d(np.arange(scene.model.nv), scene.joint_v)
    constraints = [mink.DofFreezingTask(scene.model, fixed.tolist())]
    q = scene.data.qpos.copy()
    q[scene.joint_q] = np.clip(q[scene.joint_q], geometry.bounds[:, 0], geometry.bounds[:, 1])
    solver.configuration.update(q)
    path = [q[scene.joint_q].copy()]
    # The native standing keyframe has a small compliant thumb/palm contact.
    # Resolve it through the same zero-penetration IK before RRT, rather than
    # exempting that pair or opening the hand into the hip at the standing pose.
    for _ in range(config['ik']['iterations']):
        if geometry.valid(q[scene.joint_q]):
            break
        q = solver.step(scene.pose('grasp'), constraints=constraints)
        q[scene.joint_q] = np.clip(q[scene.joint_q], geometry.bounds[:, 0], geometry.bounds[:, 1])
        solver.configuration.update(q)
        path.append(q[scene.joint_q].copy())
    if not geometry.valid(q[scene.joint_q]):
        raise ApproachRejected('Native startup contacts could not be cleared')
    fixed_hand = np.setdiff1d(np.arange(scene.model.nv), scene.joint_v[:7])
    approach_constraints = [mink.DofFreezingTask(scene.model, fixed_hand.tolist())]
    # The grasp solution is the closest seed for the pregrasp. Keep the open-hand
    # configuration at both ends of the final approach.
    grasp_q = goal.copy()
    grasp_q[scene.hand_q] = opening
    pregrasp_q, error = solver.fit(grasp_q, pregrasp, constraints=approach_constraints)
    if not error['converged']:
        seed = q.copy()
        seed[scene.hand_q] = opening
        pregrasp_q, error = solver.fit(seed, pregrasp, constraints=approach_constraints)
    if not error['converged']:
        raise ApproachRejected(f"Approach IK did not converge: {error}")

    via, end = pregrasp_q[scene.joint_q], grasp_q[scene.joint_q]
    reach = connect_path(q[scene.joint_q], via, geometry, config['reaching'])
    # Free-space motion avoids the object. Only the final approach may touch
    # it without geometric grasp approval when planning checks are off.
    if not config.get('planning_checks', True) and not (geometry.valid(via) and geometry.valid(end)):
        geometry = ReachGeometry(scene, resolution, check_object=False)
    approach = connect_path(via, end, geometry, config['reaching'])
    path = np.vstack([np.asarray(path), reach[1:], approach[1:]])
    progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if progress[-1] == 0:
        progress = np.linspace(0., 1., len(path))
    else:
        progress /= progress[-1]
    return ReachPath(scene, path, progress)


def sample_reaching(path, progress, fraction):
    """Continuous joint interpolation by path length; zero endpoint speed."""
    fraction = np.clip(fraction, 0., 1.)
    fraction = fraction * fraction * (3. - 2. * fraction)
    return np.array([np.interp(fraction, progress, path[:, j]) for j in range(path.shape[1])])
