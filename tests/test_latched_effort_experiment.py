"""Decision equivalence and native damping; neither establishes grasp success."""
import numpy as np
import pytest

from environment.config import load_yaml
from environment.scene import Scene
from rl.actions import NativeResidual, PhaseResidual
from outputs.upright_uncertainty_fresh_20261104.latched_effort import LatchedEffortResidual


@pytest.fixture(scope='module')
def scene():
    return Scene(load_yaml('configs/environment.yaml'))


def test_decision_commands_match_even_at_force_and_target_saturation(scene):
    old = PhaseResidual(scene, lambda: True)
    new = LatchedEffortResidual(scene, lambda: True)
    rng = np.random.default_rng(42)
    for velocity in (0., -.3, .3):
        scene.data.qvel[old.qvel] = velocity
        for fraction in (0., .5, 1.):
            baseline = scene.data.ctrl.copy()
            baseline[old.actuators[7:]] = old.lower[7:]+fraction*(old.upper[7:]-old.lower[7:])
            for action in (np.zeros(14), rng.uniform(-1., 1., 14)):
                new.begin_action()
                np.testing.assert_array_equal(new.apply(baseline, action), old.apply(baseline, action))


def test_native_velocity_damping_survives_the_held_increment(scene):
    adapter = LatchedEffortResidual(scene, lambda: True)
    scene.data.qpos[adapter.qpos] = (adapter.lower[7:]+adapter.upper[7:])/2
    scene.data.qvel[adapter.qvel] = 0.
    baseline = scene.data.ctrl.copy()
    baseline[adapter.actuators[7:]] = scene.data.qpos[adapter.qpos]
    action = np.r_[np.zeros(7), np.full(7, .5)]
    adapter.begin_action(); adapter.apply(baseline, action)
    forces = []
    for velocity in (-.001, .001):
        scene.data.qvel[adapter.qvel] = velocity
        forces.append(adapter.effort(adapter.apply(baseline, action)))
    np.testing.assert_allclose((forces[1]-forces[0])/.002, adapter.bias[:, 2], atol=1e-10)
    assert not adapter.requires_feedback(action)


def test_precontact_and_zero_action_keep_native_position_control(scene):
    adapter = LatchedEffortResidual(scene, lambda: False)
    baseline = scene.data.ctrl.copy()
    action = np.linspace(-.2, .2, 14)
    np.testing.assert_array_equal(adapter.apply(baseline, action), NativeResidual.apply(adapter, baseline, action))
    adapter.acquired = lambda: True
    adapter.begin_action()
    for _ in range(2):
        np.testing.assert_array_equal(adapter.apply(baseline, np.zeros(14)), NativeResidual.apply(adapter, baseline, np.zeros(14)))
