"""Robot-specific reaching: joint-space RRT-Connect, not a new carrying motion."""

import mujoco
import numpy as np

from environment.model import ARM_NAMES
from .ik import InverseKinematics


class ReachGeometry:
    """Check commanded open-hand configurations against actual task collision geoms.

    Checks use zero penetration, with no invented safety margin. Native robot
    self-contact rules remain in physics; this planner checks task obstacles.
    """

    def __init__(self, scene, opening, resolution):
        self.scene, self.resolution = scene, resolution
        self.data = mujoco.MjData(scene.model)
        self.data.qpos[:] = scene.data.qpos
        self.data.qpos[scene.hand_q] = opening
        self.bounds = np.array([scene.model.joint(n).range for n in ARM_NAMES])
        self.obstacles = {g for g in range(scene.model.ngeom)
                          if scene.model.geom(g).name in ("table", "ground", "carton_geom")
                          or scene.model.geom(g).name.startswith("container_")}
        root = scene.model.joint(ARM_NAMES[0]).bodyid[0]
        bodies = {root}
        for body in range(root + 1, scene.model.nbody):
            if scene.model.body_parentid[body] in bodies:
                bodies.add(body)
        self.moving = {g for g in range(scene.model.ngeom) if scene.model.geom_bodyid[g] in bodies}

    def valid(self, q):
        if not np.isfinite(q).all() or np.any(q < self.bounds[:, 0]) or np.any(q > self.bounds[:, 1]):
            return False
        self.data.qpos[self.scene.arm_q] = q
        mujoco.mj_forward(self.scene.model, self.data)
        return not any(c.dist < 0 and ((c.geom1 in self.moving and c.geom2 in self.obstacles)
                                      or (c.geom2 in self.moving and c.geom1 in self.obstacles))
                       for c in self.data.contact)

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

    def __init__(self, scene, joints, progress):
        self.model, self.arm_q = scene.model, scene.arm_q
        self.data = mujoco.MjData(scene.model)
        self.data.qpos[:] = scene.data.qpos
        self.joints, self.progress = joints, progress
        self.site = scene.model.site("grasp").id

    def sample(self, fraction):
        self.data.qpos[self.arm_q] = sample_reaching(self.joints, self.progress, fraction)
        mujoco.mj_forward(self.model, self.data)
        pose = np.eye(4)
        pose[:3, 3] = self.data.site_xpos[self.site]
        pose[:3, :3] = self.data.site_xmat[self.site].reshape(3, 3)
        return self.data.qpos.copy(), pose


def plan_reaching(scene, target, opening, config):
    """ORION Appendix B leaves reaching robot-specific; use native-limit IK and RRT.

    This plans only the approach. It neither modifies the demonstration nor tests
    task success to select paths. Failed numerical planning is reported explicitly.
    """
    solver = InverseKinematics(scene, config["ik"])
    q, error = solver.fit(scene.data.qpos.copy(), target)
    if not error["converged"]:
        raise ValueError(f"Pregrasp IK did not converge: {error}")
    geometry = ReachGeometry(scene, opening, config["reaching"]["collision_resolution_rad"])
    path = connect_path(scene.data.qpos[scene.arm_q], q[scene.arm_q], geometry, config["reaching"])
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
