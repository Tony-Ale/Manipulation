"""Robot-specific reaching: joint-space RRT-Connect, not a new carrying motion."""

import mink
import mujoco
import numpy as np

from environment.model import ARM_NAMES, HAND_NAMES, native_position_bounds
from .ik import InverseKinematics, planning_settings
from .collisions import collision_limit, robot_collision_groups, penetrations


def task_collision_geometries(model):
    """Share native moving-arm and task-obstacle geometry between approach/release."""
    obstacles = {g for g in range(model.ngeom)
                 if model.geom(g).name in ("table", "ground") or model.geom_bodyid[g] == model.body("carton").id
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

    def segment(self, start, goal):
        """Discrete swept-path check; resolution is explicit, not a continuous guarantee."""
        count = max(1, int(np.ceil(np.max(np.abs(goal - start)) / self.resolution)))
        return all(self.valid(start + u * (goal - start)) for u in np.linspace(0., 1., count + 1))


def connect_path(start, goal, geometry, settings):
    """Bidirectional RRT-Connect (Kuffner/LaValle); native ranges bound the search."""
    if not geometry.valid(start) or not geometry.valid(goal):
        raise ValueError("Reaching endpoint intersects task geometry or exceeds native limits")
    if geometry.segment(start, goal):
        return np.array([start, goal])
    trees = [([start.copy()], [-1]), ([goal.copy()], [-1])]
    rng = np.random.default_rng(settings["seed"])

    def extend(tree, target):
        nodes, parents = tree
        index = int(np.argmin(np.linalg.norm(np.asarray(nodes) - target, axis=1)))
        delta = target - nodes[index]
        distance = np.linalg.norm(delta)
        next_q = nodes[index] + delta * min(1., settings["extension_rad"] / max(distance, np.finfo(float).eps))
        if not geometry.segment(nodes[index], next_q):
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
                    while j > i + 1 and not geometry.segment(path[i], path[j]):
                        j -= 1
                    short.append(path[j])
                    i = j
                return np.asarray(short)
    raise ValueError("Reaching search exhausted its configured iteration budget")


class ReachPath:
    """A planned joint curve and isolated forward-kinematics state."""

    def __init__(self, scene, joints, progress, recovery_steps):
        self.model, self.joint_q = scene.model, scene.joint_q
        self.data = mujoco.MjData(scene.model)
        self.data.qpos[:] = scene.data.qpos
        self.joints, self.progress = joints, progress
        self.recovery_steps = recovery_steps
        self.site = scene.model.site("grasp").id

    def sample(self, fraction):
        self.data.qpos[self.joint_q] = sample_reaching(self.joints, self.progress, fraction)
        mujoco.mj_fwdPosition(self.model, self.data)
        pose = np.eye(4)
        pose[:3, 3] = self.data.site_xpos[self.site]
        pose[:3, :3] = self.data.site_xmat[self.site].reshape(3, 3)
        return self.data.qpos.copy(), pose


def plan_reaching(scene, target, opening, config, *, goal, via=None):
    """ORION Appendix B leaves reaching robot-specific; use native-limit IK and RRT.

    This plans only the approach. It neither modifies the demonstration nor tests
    task success to select paths. Failed numerical planning is reported explicitly.
    """
    solver = InverseKinematics(scene, planning_settings(config))
    geometry = ReachGeometry(scene, config["reaching"]["collision_resolution_rad"])
    contact_geometry = (geometry if config.get('planning_checks', True) else
        ReachGeometry(scene, config["reaching"]["collision_resolution_rad"], check_object=False))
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
        raise ValueError('Native startup contacts could not be cleared')
    recovery_steps = len(path)-1
    path = np.array(path)
    fixed_hand = np.setdiff1d(np.arange(scene.model.nv), scene.joint_v[:7])
    approach_constraints = [mink.DofFreezingTask(scene.model, fixed_hand.tolist())]
    # Preserve the geometry-derived pregrasp when approaching a low grasp pose;
    # shortcutting across it would remove the intended open-hand approach.
    poses = (target,) if via is None else (via, target)
    for index, pose in enumerate(poses):
        if index == len(poses)-1:
            # Preserve the exact arm configuration accepted by the closure probe.
            next_q = goal.copy()
            next_q[scene.hand_q] = opening
        else:
            # The accepted grasp is next to its pregrasp. Seed from that known
            # arm solution rather than solving across the workspace from standing.
            seed = goal.copy()
            seed[scene.hand_q] = opening
            next_q, error = solver.fit(seed, pose, constraints=approach_constraints)
            if not error['converged']:
                seed = q.copy()
                seed[scene.hand_q] = opening
                next_q, error = solver.fit(seed, pose, constraints=approach_constraints)
            if not error["converged"]:
                raise ValueError(f"Approach IK did not converge: {error}")
        # Free-space motion still avoids the object. Only the final approach
        # may touch it without geometric grasp approval when checks are off.
        path_geometry = contact_geometry if index == len(poses)-1 else geometry
        # When both endpoints are clear, route the final free-space segment
        # around the object too. Intended-contact endpoints retain their handling.
        if path_geometry is not geometry and geometry.valid(q[scene.joint_q]) and geometry.valid(next_q[scene.joint_q]):
            path_geometry = geometry
        segment = connect_path(q[scene.joint_q], next_q[scene.joint_q], path_geometry, config["reaching"])
        path = np.vstack([path, segment[1:]])
        q = next_q
    progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if progress[-1] == 0:
        progress = np.linspace(0., 1., len(path))
    else:
        progress /= progress[-1]
    return ReachPath(scene, path, progress, recovery_steps)


def sample_reaching(path, progress, fraction):
    """Continuous joint interpolation by path length; zero endpoint speed."""
    fraction = np.clip(fraction, 0., 1.)
    fraction = fraction * fraction * (3. - 2. * fraction)
    return np.array([np.interp(fraction, progress, path[:, j]) for j in range(path.shape[1])])
