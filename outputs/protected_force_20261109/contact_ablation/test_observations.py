"""Contracts for measured inputs with unchanged physics and task reward."""

from types import SimpleNamespace

from gymnasium import spaces
import numpy as np
import pytest

from outputs.protected_force_20261109.contact_ablation import observations
from outputs.protected_force_20261109.contact_mechanics import metrics
from outputs.protected_force_20261109.contact_mechanics.test_metrics import ring_contacts


@pytest.mark.parametrize('contacts', [[], ring_contacts(), ring_contacts(load=80., tangential=.4)])
def test_patch_only_path_matches_metric_without_computing_score(monkeypatch, contacts):
    expected = metrics.contact_metrics(contacts, centre=np.zeros(3),
        length_scale=.1, force_scale=1.)['features']

    def forbidden(*args, **kwargs):
        raise AssertionError('Observation-only extraction must not calculate mechanical scores')

    monkeypatch.setattr(metrics, '_hull_margin', forbidden)
    monkeypatch.setattr(metrics, '_tangent_reserve', forbidden)
    monkeypatch.setattr(np.linalg, 'pinv', forbidden)
    monkeypatch.setattr(np.linalg, 'svd', forbidden)
    before = np.random.get_state()
    actual = metrics.contact_patch_features(contacts, centre=np.zeros(3))
    after = np.random.get_state()
    np.testing.assert_array_equal(actual, expected)
    assert np.isfinite(actual).all()
    assert actual.shape == (metrics.PATCH_DIM,)
    for left, right in zip(before, after):
        np.testing.assert_array_equal(left, right)


def test_live_input_reader_needs_no_mass_gravity_length_or_score(monkeypatch):
    rows = ring_contacts(tangential=.4)
    scene = SimpleNamespace(data=SimpleNamespace(xipos=np.zeros((1, 3)),
        xmat=np.eye(3).reshape(1, 9)), body_ids={'carton': 0})
    calls = []

    def accepted(actual_scene, grasp, spatial):
        assert actual_scene is scene and grasp == 'grasp' and spatial == .01
        calls.append(1)
        return rows, len(rows)

    monkeypatch.setattr(metrics, '_accepted_rows', accepted)
    actual = metrics.measure_patch_features(scene, 'grasp', .01)
    expected = metrics.contact_patch_features(rows, centre=np.zeros(3))
    np.testing.assert_array_equal(actual, expected)
    assert calls == [1]


@pytest.mark.parametrize('plan_available', [False, True])
def test_environment_changes_only_returned_observation(monkeypatch, plan_available):
    original_space = spaces.Dict({
        'state': spaces.Box(-np.inf, np.inf, (203,), dtype=np.float32),
        'geometry': spaces.Box(-np.inf, np.inf, (8, 3), dtype=np.float32)})
    original = dict(state=np.arange(203, dtype=np.float32), geometry=np.ones((8, 3), dtype=np.float32))
    original_copy = {key: value.copy() for key, value in original.items()}
    info = dict(reward_terms=dict(success=0., slip=-.2),
                grasp_hold=dict(terms=dict(approach_disturbance=-.3)))
    action = np.linspace(-.2, .2, 14)
    calls = []

    def initialize(self):
        self.observation_space = original_space
        self.plan_available = plan_available
        self.scene = 'scene'
        self.controller = SimpleNamespace(plan=SimpleNamespace(grasp='grasp'))
        self.controller_config = {'ik': {'position_tolerance': .01}}

    def reset(self, **kwargs):
        assert kwargs == {'seed': 43}
        return original, info

    def step(self, actual_action):
        assert actual_action is action
        return original, -1.25, True, False, info

    def measured(scene, grasp, spatial):
        assert scene == 'scene' and grasp == 'grasp' and spatial == .01
        calls.append(1)
        return np.arange(metrics.PATCH_DIM, dtype=float)

    monkeypatch.setattr(observations.TrainingEnv, '__init__', initialize)
    monkeypatch.setattr(observations.TrainingEnv, 'reset', reset)
    monkeypatch.setattr(observations.TrainingEnv, 'step', step)
    monkeypatch.setattr(observations, 'measure_patch_features', measured)
    env = observations.ContactInputEnv()
    initial, reset_info = env.reset(seed=43)
    final, reward, terminated, truncated, step_info = env.step(action)
    assert reward == -1.25 and terminated is True and truncated is False
    assert reset_info is step_info is info
    assert calls == ([1, 1] if plan_available else [])
    expected = np.arange(metrics.PATCH_DIM, dtype=np.float32) if plan_available else np.zeros(metrics.PATCH_DIM, np.float32)
    for result in (initial, final):
        assert result is not original
        assert env.observation_space.contains(result)
        np.testing.assert_array_equal(result['contact_patch'], expected)
        for key, value in original_copy.items():
            np.testing.assert_array_equal(result[key], value)
            np.testing.assert_array_equal(original[key], value)
    assert 'contact_patch' not in original
    assert 'contact_patch' not in original_space.spaces
    assert 'approach_disturbance' not in info['reward_terms']
    assert env.observation_space['state'] is original_space['state']
