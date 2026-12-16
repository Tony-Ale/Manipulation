"""Projected placement and in-hand pose feedback for analytical-grasp PPO."""
from copy import deepcopy
from math import acos, radians

import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation

from controller.planned_tilt import PlannedTiltTask
from environment.scene import object_bounds
from .placement_offset import PlacementOffsetEnv, footprint


class ProjectedPlacementEnv(PlacementOffsetEnv):
    def reset(self, **kwargs):
        self.object_task = None
        self.descent_start = None
        self.entry_targets = None
        observation, info = super().reset(**kwargs)
        if not self.plan_available or self.grip_only:
            return observation, info
        plan = self.controller.plan
        hand_path = plan.hand_trajectory.original
        object_path = plan.object_trajectory.original
        lift, release = self.offset.lift, self.offset.release
        self.descent_start, entry = descent_and_entry_times(self.scene, self.container, object_path, lift, release)
        fraction = (entry - lift) / (release - lift)
        gain = fraction * fraction * (3. - 2. * fraction)
        self.entry_targets = ((hand_path.sample(entry), object_path.sample(entry), max(gain, 0.1)),
                              (hand_path.sample(release), object_path.sample(release), 1.))
        return self._projected_observation(observation, info), info

    def _prepare_command(self):
        if self.object_task is None and self.offset is not None and self.source_time >= self.offset.lift:
            ik = self.controller.ik
            self.object_task = PlannedTiltTask(self.scene.pose("grasp"), self.scene.pose("object"), ik.settings)
            ik.frame = self.object_task
            ik._last_target = None
        super()._prepare_command()

    def _projected_observation(self, observation, info):
        if self.entry_targets is None or not self.policy_outputs or not self.offset_active:
            return observation
        relative = None
        if not info["metrics"]["released"]:
            wrist, obj = self.scene.pose("grasp"), self.scene.pose("object")
            relative = np.linalg.solve(wrist, obj)
        limits = []
        for wrist, nominal_object, gain in self.entry_targets:
            pose = nominal_object if relative is None else wrist @ relative
            sides, _ = footprint(self.scene, object_bounds(self.scene, self.container, pose))
            limits.append(sides / gain)
        # Each signed margin bounds the total shift in that direction. The
        # intersection across entry and release is the restrictive pair.
        observation["state"][205:209] = np.minimum(*limits)
        return observation

    def step(self, action):
        before = self.source_time
        observation, reward, done, truncated, info = super().step(action)
        if self.compute_reward and self.descent_start is not None:
            seconds = min(self.source_time, self.offset.release) - max(before, self.descent_start)
            if seconds > 0.:
                sides, height = footprint(self.scene, self._bounds)
                object_height = self.scene.parameters["object_size"][2]
                fraction = seconds / (self.offset.release - self.descent_start)
                cost = rim_cost(sides, height, object_height, self.half_aperture, fraction)
                reward += cost
                info["reward_terms"]["dense_progress"] += cost
                info["placement_rim_cost"] = cost
        return self._projected_observation(observation, info), reward, done, truncated, info


def descent_and_entry_times(scene, container, object_path, lift, release):
    rim_height = scene.parameters["container_size"][2] + scene.parameters["wall_thickness"]

    def bottom(time):
        lower, _ = object_bounds(scene, container, object_path.sample(time))
        return lower[2] - rim_height

    # Find the first downward crossing after the nominal carry apex.
    times = np.r_[lift, object_path.times[(object_path.times > lift) &
                                         (object_path.times < release)], release]
    height = np.array([bottom(t) for t in times])
    apex = int(height.argmax())
    crossings = np.flatnonzero(height[apex:] <= 0.)
    entry = release
    if height[apex] > 0 and len(crossings):
        after = apex + crossings[0]
        left, right = times[after - 1], times[after]
        for _ in range(10):
            middle = (left + right) / 2.
            if bottom(middle) > 0.:
                left = middle
            else:
                right = middle
        entry = right
    return float(times[apex]), float(entry)


def rim_cost(sides, height, object_height, half_aperture, fraction):
    """Charge actual aperture overhang as the object approaches rim height."""
    proximity = np.clip(1. - max(height, 0.) / object_height, 0., 1.)
    overhang = np.maximum(-sides, 0.) / np.repeat(half_aperture, 2)
    return -0.75 * fraction * proximity * float(overhang.sum())


class SeatedGripEnv(ProjectedPlacementEnv):
    def reset(self, **kwargs):
        self.lift_rotation = None
        self.pose_penalty = 0.
        self.lift_origin = None
        self.upright_degrees = self.environment_config["evaluation"]["upright_degrees"]
        self.rotation_tolerance = radians(self.upright_degrees)
        return super().reset(**kwargs)

    def _measure(self, state):
        metrics = super()._measure(state)
        if self.offset is None or not self.offset.lift <= self.source_time < self.offset.release:
            return metrics
        if not self.compute_reward and self.lift_rotation is not None:
            return metrics

        object_pose = state["object"]
        if self.lift_origin is None:
            self.lift_origin = object_pose[2, 3]
        contacts = state["relations"]
        relative = None
        if contacts["grasp"] and not contacts["floor"]:
            relative = state["grasp"][:3, :3].T @ object_pose[:3, :3]
            if self.lift_rotation is None and not contacts["container"] and object_pose[2, 3] - self.lift_origin >= .010:
                self.lift_rotation = relative
        if not self.compute_reward:
            return metrics

        penalty = 1.
        if relative is not None and self.lift_rotation is not None:
            cosine = (float(np.sum(relative * self.lift_rotation)) - 1.) / 2.
            angle = acos(min(1., max(-1., cosine)))
            penalty = min(1., max(0., (angle - self.rotation_tolerance) / radians(45.)))

        # Stable support inside the container ends the need to hold the object.
        if metrics["supported"] and metrics["inside"] and metrics["tilt_degrees"] <= self.upright_degrees:
            penalty = 0.
        # Limit the total possible charge over the carry to the existing slip budget.
        tick = (self.executed_control_steps - 1) % self.control_steps_per_action
        duration = self.offset.release - self.offset.lift
        self.pose_penalty -= (self.rl_config["reward"]["contact_loss_weight"] / 3.
                              * penalty * self.dt / duration * self.control_gamma**tick)
        return metrics

    def step(self, action):
        self.pose_penalty = 0.
        observation, reward, done, truncated, info = super().step(action)
        if self.compute_reward:
            info["reward_terms"]["dense_progress"] += self.pose_penalty
            reward += self.pose_penalty
        return observation, reward, done, truncated, info


class SeatedFeedbackEnv(SeatedGripEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_space = deepcopy(self.observation_space)
        self.observation_space.spaces["held_pose_delta"] = spaces.Box(-np.inf, np.inf, (6,), np.float32)

    def reset(self, **kwargs):
        self.grip_translation = None
        observation, info = super().reset(**kwargs)
        observation["held_pose_delta"] = np.zeros(6, np.float32)
        return observation, info

    def _measure(self, state):
        previous = self.lift_rotation
        metrics = super()._measure(state)
        if not self.grip_only and previous is None and self.lift_rotation is not None:
            wrist, obj = state["grasp"], state["object"]
            self.grip_translation = wrist[:3, :3].T @ (obj[:3, 3] - wrist[:3, 3])
        return metrics

    def step(self, action):
        observation, reward, done, truncated, info = super().step(action)
        delta = np.zeros(6, np.float32)
        if self.grip_translation is not None and self.source_time < self.offset.release and self.policy_outputs:
            wrist, obj = self.scene.pose("grasp"), self.scene.pose("object")
            grasp_frame = wrist[:3, :3].T
            translation = grasp_frame @ (obj[:3, 3] - wrist[:3, 3]) - self.grip_translation
            rotation = Rotation.from_matrix(grasp_frame @ obj[:3, :3] @ self.lift_rotation.T).as_rotvec()
            delta[:3] = np.arcsinh(translation / np.linalg.norm(self.scene.geometry.size))
            delta[3:] = np.arcsinh(rotation / self.rotation_tolerance)
        observation["held_pose_delta"] = delta
        return observation, reward, done, truncated, info
