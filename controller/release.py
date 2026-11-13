"""Geometry-derived G1 withdrawal, not an ORION manipulation waypoint.

ORION Appendix B does not require a return home or specify dexterous release.
Here native geometry defines an above-obstacle target; differential IK coordinates
opening and withdrawal. Local, linearized collision constraints are not a global
path certificate, nor a guarantee for PPO's subsequent residual command.
"""

import mink
import mujoco
import numpy as np

from .grasp import hand_vertices
from .ik import InverseKinematics
from .reaching import task_collision_geometries
from .warp import PoseTrajectory
from .collisions import collision_limit, robot_collision_groups


def clearance_pose(scene, opening, resolution):
    """Project the sampled native opening sweep above rim and actual carton top.

    This G1-specific endpoint uses the container's open-face normal, no fixed lift
    offset. Sampling sets an endpoint only; actual-state IK handles local contacts.
    """
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Opening resolution must be positive and finite")
    container, carton, start = scene.pose("container"), scene.pose("carton"), scene.pose("grasp")
    normal = container[:3, 2]
    rim = (container[:3, 3] @ normal + scene.parameters["wall_thickness"]
           + scene.parameters["container_size"][2])
    carton_top = np.max((scene.geometry.vertices @ carton[:3, :3].T + carton[:3, 3]) @ normal)
    data = mujoco.MjData(scene.model)
    data.qpos[:] = scene.data.qpos
    fingers = data.qpos[scene.hand_q].copy()
    count = max(1, int(np.ceil(np.max(np.abs(opening - fingers)) / resolution)))
    lowest = np.inf
    site = scene.model.site("grasp").id
    for fraction in np.linspace(0., 1., count + 1):
        data.qpos[scene.hand_q] = fingers + fraction * (opening - fingers)
        mujoco.mj_kinematics(scene.model, data)
        vertices = hand_vertices(scene.model, data, site, include_primitives=True)
        world = np.vstack(list(vertices.values())) @ start[:3, :3].T + start[:3, 3]
        lowest = min(lowest, float(np.min(world @ normal)))
    goal = start.copy()
    goal[:3, 3] += normal * max(0., max(rim, carton_top) - lowest)
    return goal


class ReleaseMotion:
    """Continuous command start -> geometric clearance -> measured-state IK.

    Joins the applied arm target and measured fingers at demonstrated release.
    ORION's pre-release carrying motion remains intact; no object pose, success
    condition or actuator gain is changed.
    """

    def __init__(self, scene, grasp, ik_settings, resolution):
        self.scene = scene
        self.opening = grasp["opening"].copy()
        self.initial_q = scene.data.qpos.copy()
        # Join the previous applied arm target, not a jump back to lagging
        # measured joints. Collision IK below still starts from measured state.
        self.initial_q[scene.arm_q] = scene.data.ctrl[scene.arm_u]
        commanded = mujoco.MjData(scene.model)
        commanded.qpos[:] = self.initial_q
        mujoco.mj_kinematics(scene.model, commanded)
        self.start = np.eye(4)
        self.start[:3, 3] = commanded.site_xpos[scene.grasp_site]
        self.start[:3, :3] = commanded.site_xmat[scene.grasp_site].reshape(3, 3)
        self.goal = clearance_pose(scene, self.opening, resolution)
        self.trajectory = PoseTrajectory([0., 1.], [self.start, self.goal])
        self.ik = InverseKinematics(scene, ik_settings)
        # Mink task costs are squared. Apply the configured QP regularization
        # weight to command continuity, rather than a weak home-posture bias.
        self.ik.posture.set_cost(np.sqrt(ik_settings['damping']))
        moving, obstacles = task_collision_geometries(scene.model)
        self.ik.limits.append(collision_limit(scene.model,
            [*robot_collision_groups(scene.model), (sorted(moving), sorted(obstacles))],
            resolution=ik_settings['position_tolerance']))
        # The object is an observed obstacle, not an IK-controlled body. Its live
        # free joint remains fully dynamic; only the isolated IK copy is fixed.
        _, free_dofs = mink.get_freejoint_dims(scene.model)
        self.constraints = [mink.DofFreezingTask(scene.model, free_dofs)]

    @staticmethod
    def progress(fraction):
        """Use the same smooth progress for wrist and finger interpolation."""
        if not np.isfinite(fraction):
            raise ValueError("Release progress must be finite")
        u = float(np.clip(fraction, 0., 1.))
        return u * u * (3. - 2. * u)

    def posture(self, fraction):
        """Sample fingers without calculating a discarded Cartesian pose."""
        progress = self.progress(fraction)
        posture = self.initial_q.copy()
        posture[self.scene.hand_q] += progress * (self.opening - posture[self.scene.hand_q])
        return posture

    def sample(self, fraction):
        """Synchronize opening and Cartesian withdrawal with zero endpoint speed."""
        return self.trajectory.sample(self.progress(fraction)), self.posture(fraction)

    def step(self, fraction):
        """Use measured state, including compliant contacts; never move live state."""
        target, posture = self.sample(fraction)
        return self.solve(target, posture), target

    def solve(self, target, posture):
        """Coordinate a wrist target and finger posture in the same collision QP.

        This G1 adaptation can also evaluate opening before withdrawal without
        replacing the demonstration's wrist target or overriding solved fingers.
        """
        self.ik.configuration.update(self.scene.data.qpos.copy())
        reference = posture.copy()
        reference[self.scene.arm_q] = self.scene.data.ctrl[self.scene.arm_u]
        self.ik.posture.set_target(reference)
        q = self.ik.step(target, constraints=self.constraints)
        return q


class ReleaseSequence:
    """Opening and withdrawal with a physically selected phase relationship.

    Retain the demonstrated placement and duration. A model rollout chooses
    simultaneous or delayed withdrawal, without object-category rules. Native
    collision IK coordinates actual finger/wrist state throughout both motions.
    """

    def __init__(self, scene, grasp, settings, resolution, duration, delay_fraction, elapsed):
        self.scene, self.duration = scene, duration
        self.delay = float(delay_fraction)*duration
        self.started = float(scene.data.time)-elapsed
        self.phase = 'opening'
        self.motion = ReleaseMotion(scene, grasp, settings, resolution)

    def step(self):
        """Use physical elapsed time even when the demonstration clock reaches its end."""
        elapsed = float(self.scene.data.time)-self.started
        target, posture = self.sample(elapsed)
        return self.motion.solve(target, posture), target

    def sample(self, elapsed):
        """Share the exact requested release targets between planning and runtime."""
        self.phase = 'opening' if elapsed < self.delay else 'withdrawal'
        target = self.motion.trajectory.sample(self.motion.progress((elapsed-self.delay)/self.duration))
        return target, self.motion.posture(elapsed/self.duration)

