"""Placement observations and physical shaping for the protected-force controller."""
from copy import deepcopy

from gymnasium import spaces
import numpy as np

from controller.ik import InfeasibleIK, WaypointInfeasibleIK
from .env import ResidualEnv
from .reward import grasp_terms, placement_terms


PLACEMENT_FEATURES = ("inside", "supported")


def append_placement_observation(observation, metrics):
    """Append actual containment and positive container-floor support only.

    Scene.metrics['supported'] already excludes table, wall, underside and
    zero-force contacts. Reuse its result; never infer support from proximity.
    """
    features = np.asarray([metrics[name] for name in PLACEMENT_FEATURES], dtype=np.float32)
    return {**observation, "state": np.concatenate((observation["state"], features))}


def placement_observation_space(original):
    """Append two placement flags after the existing state measurements."""
    result = deepcopy(original)
    state = original["state"]
    result.spaces["state"] = spaces.Box(np.r_[state.low, 0., 0.].astype(np.float32),
                                        np.r_[state.high, 1., 1.].astype(np.float32), dtype=np.float32)
    return result


def physical_placement_progress(scene, metrics, bounds, *, carrying, release_started,
                                stable_seconds=0.):
    """Cheap physical geometry, reusing the caller's existing task metrics.

    The caller supplies the controller's existing carrying phase, starting at
    its demonstrated lift_off event. Release or actual contained floor support
    also enables placement. Aperture overlap is diagnostic only: approaching
    from outside must not retain a recurring planned-transport hover incentive.
    Ball bounds are analytic so arbitrary sphere rotation has no influence.
    """
    lower, upper = bounds
    half_aperture = np.asarray(scene.parameters["container_size"][:2]) / 2.
    overlap = bool(np.all(lower[:2] <= half_aperture)
                   and np.all(upper[:2] >= -half_aperture))
    placement = placement_terms(metrics, scene.config["evaluation"], stable_seconds)
    active = bool(release_started or placement["supported_inside"] or carrying)

    # A zero footprint excess means the entire object fits within the aperture.
    # Characteristic scales come from this object's physical dimensions.
    clearance = half_aperture - np.maximum(-lower[:2], upper[:2])
    excess = np.maximum(-clearance, 0.)
    size = np.asarray(scene.parameters["object_size"], dtype=float)
    containment = 1. / (1. + np.linalg.norm(excess) / np.linalg.norm(size[:2]))
    # environment.model places the exposed container-floor top at wall_thickness
    # in the container frame, including floors extended into the solid table.
    floor_gap = float(lower[2] - scene.parameters["wall_thickness"])
    descent = 1. / (1. + abs(floor_gap) / size[2])
    geometry = containment * descent * placement["upright"]
    return dict(**placement, active=active, aperture_overlap=overlap,
                containment=float(containment), floor_gap=floor_gap,
                descent=float(descent), geometry=float(geometry))


def physical_placement_potential(progress, settings):
    """Make physical improvement visible above the bounded acquisition stages.

    The stage floor is grasp_weight, ensuring a well-held object cannot mask
    geometric placement progress in the maximum over stages. Actual contained
    support unlocks the higher release/settling/stability part of the potential.
    Uprightness applies to both geometric approach and supported completion.
    """
    grasp = settings["grasp_weight"]
    transport = settings["transport_weight"]
    placement = settings["placement_weight"]
    approach = grasp + (transport - grasp) * progress["geometry"]
    supported = (float(progress["supported_inside"]) * progress["upright"]
                 * (transport + (placement - transport) * progress["completion"]))
    return float(max(approach, supported))


class PlacementEnv(ResidualEnv):
    """Add containment and floor support to the state and reward physical placement."""

    def _prepare_command(self):
        try:
            super()._prepare_command()
        except WaypointInfeasibleIK as error:
            raise InfeasibleIK(f'WaypointInfeasibleIK: {error}') from error

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_space = placement_observation_space(self.observation_space)

    def _reward_progress(self, state, info, *, grip=None, desired_object=None):
        lift_off = self.controller.plan.demonstration.events["lift_off"]["start_seconds"]
        progress = physical_placement_progress(
            self.scene, info["metrics"], self._bounds, carrying=self.source_time >= lift_off,
            release_started=self.controller.release is not None,
            stable_seconds=self.stable_seconds)
        info["physical_placement"] = progress
        if not progress["active"]:
            current, _ = super()._reward_progress(state, info, grip=grip, desired_object=desired_object,
                                                  placement=progress)
            return current, current / self.rl_config["episode"]["episode_length"]
        # During carry, use progress towards physical placement. Following the
        # demonstration no longer provides a recurring reward for hovering.
        settings = self.rl_config["reward"]
        current = physical_placement_potential(progress, settings)
        if grip is None:
            grip = grasp_terms(self.grasp_feedback, self.environment_config["evaluation"])
        info["stage_scores"] = {"reach": settings["reach_weight"] * grip["reach"],
                                "grasp": settings["grasp_weight"] * grip["grasp"],
                                "transport": 0., "placement": current}
        return current, 0.

    def _append_observation(self, observation, metrics):
        # Production observe already returns the enlarged space's zero array in
        # its disabled-output mode. Avoid adding the two features a second time.
        if not self.policy_outputs:
            return observation
        return append_placement_observation(observation, metrics)

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        self.container = self.scene.pose("container")
        return self._append_observation(observation, info["metrics"]), info

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        if self.compute_reward and terminated:
            terms = info["reward_terms"]
            if not self.executed_control_steps:
                terms["dense_progress"] = 0.
            elif not info['completed'] and info['plan_available']:
                cost = -self.rl_config['reward']['success'] * self.control_gamma ** (self.executed_control_steps - 1)
                terms["execution_failure"] = cost
                reward += cost
        return (self._append_observation(observation, info["metrics"]),
                float(reward), terminated, truncated, info)
