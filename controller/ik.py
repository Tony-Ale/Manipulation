"""Mink IK with native joint limits and unmodified MuJoCo position actuators."""

import mink
import numpy as np
from scipy.spatial.transform import Rotation


class InverseKinematics:
    def __init__(self, scene, settings):
        self.model, self.settings = scene.model, settings
        self.dt = scene.config["controller_timestep"]
        self.configuration = mink.Configuration(scene.model, q=scene.data.qpos.copy())
        self.frame = mink.FrameTask("grasp", "site", position_cost=settings["position_cost"],
                                    orientation_cost=settings["orientation_cost"], lm_damping=settings["damping"])
        self.posture = mink.PostureTask(scene.model, cost=settings["posture_cost"])
        self.posture.set_target(scene.data.qpos.copy())
        self.limits = [mink.ConfigurationLimit(scene.model)]

    def step(self, target):
        """ORION Appendix B: IK then joint interpolation. Mink replaces the paper's
        robot-specific IK; the 0.5-rad setting is waypoint spacing, not a speed limit.
        """
        self.frame.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(target[:3, :3]), target[:3, 3]))
        velocity = mink.solve_ik(self.configuration, [self.frame, self.posture], self.dt,
                                solver=self.settings["solver"], limits=self.limits, safety_break=False)
        increment = float(np.max(np.abs(velocity)) * self.dt)
        velocity *= min(1., self.settings["joint_waypoint_step_rad"] / max(increment, np.finfo(float).eps))
        self.configuration.integrate_inplace(velocity, self.dt)
        return self.configuration.q.copy()

    def fit(self, seed, target):
        """Numerical pose fitting for grasp selection; residuals are not task guards."""
        self.configuration.update(seed)
        self.posture.set_target(seed)
        for _ in range(self.settings["iterations"]):
            q = self.step(target)
            data = self.configuration.data
            site = self.model.site("grasp").id
            position = float(np.linalg.norm(target[:3, 3] - data.site_xpos[site]))
            angle = float(Rotation.from_matrix(target[:3, :3].T @ data.site_xmat[site].reshape(3, 3)).magnitude())
            if position <= self.settings["position_tolerance"] and angle <= self.settings["orientation_tolerance"]:
                break
        return q, {"position": position, "angle": angle,
                   "converged": position <= self.settings["position_tolerance"] and angle <= self.settings["orientation_tolerance"]}
