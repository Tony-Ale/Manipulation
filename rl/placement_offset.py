"""PPO shifts the planned carry target along the container's horizontal axes."""
from copy import deepcopy
import math

from gymnasium import spaces
import numpy as np

from environment.scene import object_bounds
from .placement_env import PlacementEnv


def footprint(scene, bounds):
    """Physical signed X-low, X-high, Y-low, Y-high clearances and bottom-above-rim, in metres."""
    lower, upper = bounds
    x, y, height = scene.parameters['container_size']
    sides = np.array((x / 2 + lower[0], x / 2 - upper[0],
                      y / 2 + lower[1], y / 2 - upper[1]))
    return sides, float(lower[2] - height - scene.parameters['wall_thickness'])


class CarryOffset:
    """A bounded absolute destination; turnover between decisions is continuous."""
    def __init__(self, lift, release, policy_dt):
        self.lift, self.release = lift, release
        # Filter changes over four decisions to avoid injecting jitter into IK.
        self.response_seconds = 4 * policy_dt
        self.start = self.goal = np.zeros(2)
        self.since = None

    def destination(self, time):
        """Filtered absolute destination at this command time, before the lift ramp."""
        if self.since is None or self.start is self.goal:
            return self.goal
        fraction = -math.expm1(-max(0., min(time, self.release)-self.since) / self.response_seconds)
        return self.start + fraction * (self.goal - self.start)

    def request(self, goal, time):
        if self.since is None:
            self.start = self.goal = goal.copy()
        elif np.array_equal(self.goal, goal):
            return
        else:
            self.start = self.destination(time)
            self.goal = goal.copy()
        self.since = time

    def at(self, time):
        if time <= self.lift:
            return np.zeros(2)
        time = min(time, self.release)
        u = (time - self.lift) / (self.release - self.lift)
        return self.destination(time) * (u*u*(3.-2.*u))


class ShiftedTrajectory:
    def __init__(self, original, offset, container):
        self.original, self.offset = original, offset
        self.xy_axes = container[:3, :2]

    def sample(self, time):
        pose = self.original.sample(time)
        if time > self.offset.lift and self.offset.since is not None:
            pose[:3, 3] += self.xy_axes @ self.offset.at(time)
        return pose


class PlacementOffsetEnv(PlacementEnv):
    """Keep native actions at 0:14, and accept normalized container X/Y at 14:16."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_space = spaces.Box(-1., 1., (16,), dtype=np.float32)
        enlarged = deepcopy(self.observation_space)
        state = enlarged['state']
        if state.shape != (205,):
            raise ValueError('Expected the placement reference state layout (205 fields)')
        enlarged.spaces['state'] = spaces.Box(
            np.r_[state.low, np.full(11, -np.inf), 0].astype(np.float32),
            np.r_[state.high, np.full(11, np.inf), 1].astype(np.float32), dtype=np.float32)
        self.observation_space = enlarged

    @property
    def offset_active(self):
        if not self.plan_available or self._done:
            return False
        # The first command of a decision is cached; new action coordinates
        # affect the next native IK target that falls inside this decision.
        return (self.command_time + self.dt < self.offset.release and
                self.command_time + (self.control_steps_per_action-1)*self.dt > self.offset.lift)

    def reset(self, *, grip_only=False, **kwargs):
        self.grip_only = grip_only
        self.offset = None
        obs, info = super().reset(**kwargs)
        size = np.asarray(self.scene.parameters['container_size'])
        self.half_aperture = size[:2] / 2
        self.planned_clearances = np.zeros(4)
        if self.plan_available:
            plan = self.controller.plan
            events = plan.demonstration.events
            lift, release = (events[name]['start_seconds'] for name in ('lift_off', 'release'))
            self.offset = CarryOffset(lift, release, self.policy_dt)
            if not self.grip_only:
                planned_bounds = object_bounds(self.scene, self.container, plan.object_trajectory.sample(release))
                self.planned_clearances, _ = footprint(self.scene, planned_bounds)
            plan.hand_trajectory = ShiftedTrajectory(plan.hand_trajectory, self.offset, self.container)
            plan.object_trajectory = ShiftedTrajectory(plan.object_trajectory, self.offset, self.container)
        return self._offset_observation(obs, info), info

    def _offset_observation(self, obs, info):
        if self.grip_only:
            # Keep the observation shape while collecting just the native grip inputs.
            state = np.zeros(self.observation_space['state'].shape, dtype=np.float32)
            state[:len(obs['state'])] = obs['state']
            obs['state'] = state
            return obs
        sides, bottom_above_rim = footprint(self.scene, self._bounds)
        applied = self.offset.at(self.source_time) if self.plan_available else np.zeros(2)
        destination = self.offset.destination(self.command_time) if self.plan_available else np.zeros(2)
        active = self.offset_active
        info['placement_offset'] = dict(active=active, applied_xy_m=applied.tolist(),
             side_clearances_m=sides.tolist(), bottom_above_rim_m=bottom_above_rim)
        if self.policy_outputs:
            obs['state'] = np.r_[obs['state'], self.planned_clearances, sides,
                                 bottom_above_rim, destination, active].astype(np.float32)
        return obs

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (16,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError('Expected sixteen normalized native and placement actions')
        if self.offset_active:
            self.offset.request(action[14:] * self.half_aperture, self.command_time)
        obs, reward, terminated, truncated, info = super().step(action[:14])
        obs = self._offset_observation(obs, info)
        return obs, reward, terminated, truncated, info
