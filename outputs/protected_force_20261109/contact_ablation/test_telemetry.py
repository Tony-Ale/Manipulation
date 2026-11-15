"""Passive measurement, missingness, phase boundaries, and wrapper contracts."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from outputs.protected_force_20261109.contact_ablation.telemetry import (
    EpisodeMeasurements, EpisodeTelemetry,
)


def sample(tracker, time, tilt=0., loads=None, velocity=None, **phase):
    tracker.observe(dict(simulation_seconds=time, metrics=dict(tilt_degrees=tilt)),
        dict(inner_load=loads, relative_velocity=velocity), **phase)


def test_phase_peaks_pickup_interval_and_opening_exclusion():
    tracker = EpisodeTelemetry(.05)
    sample(tracker, .05, 8., before_closure=True, picked=False, opening=False)
    sample(tracker, .10, 12., before_closure=False, picked=False, opening=False)
    sample(tracker, .15, 30., [1, 1, 1], [3, 4, 0, 0, 0, 2],
        before_closure=False, picked=True, opening=False)
    sample(tracker, .20, 40., [0, 0, 0], [100]*6,
        before_closure=False, picked=True, opening=True)
    result = tracker.summary()
    assert result['pre_closure_tilt'] == dict(samples=1, peak_degrees=8.)
    assert result['pre_pickup_tilt'] == dict(samples=2, peak_degrees=12.)
    assert result['first_pickup_seconds'] == .15
    assert result['first_pickup_observation_interval_seconds'] == [.10, .15]
    assert result['first_opening_seconds'] == .20
    assert result['holding_samples'] == result['contact_samples'] == 1
    assert result['all_three_inner_pads_loaded_fraction'] == 1.
    assert result['peak_relative_linear_speed_m_s'] == 5.
    assert result['peak_relative_angular_speed_rad_s'] == 2.


def test_missing_measurements_unknown_while_real_zero_loads_count_as_contact_loss():
    tracker = EpisodeTelemetry(.05)
    for index, loads in enumerate(([1, 1, 1], [1, 0, 1], None, [0, 0, 0])):
        sample(tracker, (index+1)*.05, loads=loads, picked=True, opening=False)
    result = tracker.summary()
    assert result['holding_samples'] == 4
    assert result['contact_samples'] == 3
    assert result['inner_pad_loaded_fraction'] == [2/3, 1/3, 2/3]
    assert result['all_three_inner_pads_loaded_fraction'] == 1/3
    assert result['all_three_to_fewer_loaded_transitions'] == 1
    assert result['relative_motion_samples'] == 0
    assert result['mean_relative_linear_speed_m_s'] is None


@pytest.mark.parametrize('loads,velocity', [([1, np.nan, 1], [0]*5), ([-1, 1, 1], [0, 0, 0, 0, 0, np.inf])])
def test_invalid_inputs_do_not_silently_become_zero_measurements(loads, velocity):
    tracker = EpisodeTelemetry()
    sample(tracker, .05, float('nan'), loads, velocity, picked=True, opening=False)
    result = tracker.summary()
    assert result['contact_samples'] == result['relative_motion_samples'] == 0
    assert result['inner_pad_loaded_fraction'] is None
    assert result['peak_relative_angular_speed_rad_s'] is None


def test_never_picked_differs_from_missing_pickup_state():
    unknown, never = EpisodeTelemetry(), EpisodeTelemetry()
    sample(unknown, .05)
    sample(never, .05, picked=False)
    assert unknown.summary()['physical_pickup_observed'] is None
    assert never.summary()['physical_pickup_observed'] is False
    assert never.summary()['contact_samples'] == 0
    assert never.summary()['all_three_inner_pads_loaded_fraction'] is None


class FakeParent:
    def reset(self, **kwargs):
        self.resets = getattr(self, 'resets', 0)+1
        self.steps = 0
        self.policy_dt = .05
        self.plan_available = True
        self.source_time = 0.
        self.holding_failure = SimpleNamespace(picked=False)
        self.controller = SimpleNamespace(release=None, plan=SimpleNamespace(
            demonstration=SimpleNamespace(events={'grasp': {'start_seconds': 1.}})))
        self.grasp_feedback = dict(inner_load=np.zeros(3), relative_velocity=np.zeros(6), pads_valid=False)
        self.observation = {'state': np.zeros(3)}
        return self.observation, {'reset': True}

    def step(self, action):
        self.steps += 1
        self.action = action
        return self.observation, .23, self.steps == 2, False, self.info


class FakeEnv(EpisodeMeasurements, FakeParent):
    pass


def test_mixin_preserves_parent_outputs_and_adds_only_terminal_metadata():
    env = FakeEnv()
    env.reset(seed=123)
    action = np.array([.1])
    env.info = dict(simulation_seconds=.05, metrics={'tilt_degrees': 8.}, reward_terms={'shaping': .23})
    original = deepcopy(env.info)
    observation, reward, done, truncated, info = env.step(action)
    assert observation is env.observation and info is env.info
    assert (reward, done, truncated) == (.23, False, False)
    env.holding_failure.picked = True
    observation, reward, done, truncated, info = env.step(action)
    assert env.steps == 2 and env.action is action
    assert observation is env.observation and (reward, done, truncated) == (.23, True, False)
    assert env.info == original
    assert set(info) == set(original) | {'ablation_metrics'}
    # pads_valid=False means absent contacts, not an absent sensor sample.
    assert info['ablation_metrics']['contact_samples'] == 1
    assert info['ablation_metrics']['all_three_inner_pads_loaded_fraction'] == 0.
    env.reset()
    assert env._ablation_telemetry.summary()['endpoint_count'] == 0


def test_unplanned_episode_does_not_treat_blank_feedback_as_measured_zero():
    env = FakeEnv()
    env.reset()
    env.plan_available = False
    env.info = dict(simulation_seconds=.05, metrics={'tilt_degrees': 8.})
    env.step(np.zeros(1))
    *_, info = env.step(np.zeros(1))
    result = info['ablation_metrics']
    assert result['pre_closure_tilt']['peak_degrees'] is None
    assert result['pre_pickup_tilt']['peak_degrees'] is None
    assert result['physical_pickup_observed'] is None
    assert result['contact_samples'] == 0
