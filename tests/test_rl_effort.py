"""Native actuator contracts; no learned policy or altered robot dynamics."""
import mujoco
import numpy as np
import pytest
from copy import copy

from environment.config import load_yaml
from environment.scene import Scene
from rl.actions import NativeResidual
from rl.actions import FingerEffortResidual
from rl.env import ResidualEnv
from types import SimpleNamespace


@pytest.fixture(scope="module")
def scene():
    return Scene(load_yaml("configs/environment.yaml"))


def test_zero_and_arm_commands_are_unchanged(scene):
    adapter, original = FingerEffortResidual(scene), NativeResidual(scene)
    base = scene.data.ctrl.copy()
    action = np.zeros(14)
    np.testing.assert_array_equal(adapter.apply(base, action), original.apply(base, action))
    action[:7] = np.linspace(-1, 1, 7)
    np.testing.assert_array_equal(adapter.apply(base, action), original.apply(base, action))


def test_position_to_effort_handoff_is_latched_for_the_whole_action(scene):
    from rl.actions import PhaseResidual
    state = {'acquired': False}
    adapter = PhaseResidual(scene, acquired=lambda:state['acquired'])
    base = scene.data.ctrl.copy()
    action = np.zeros(14)
    action[7:] = .02
    expected = NativeResidual(scene).apply(base, action)
    np.testing.assert_array_equal(adapter.apply(base, action), expected)
    state['acquired'] = True
    np.testing.assert_array_equal(adapter.apply(base, action), expected)
    assert not adapter.requires_feedback(action)
    adapter.begin_action()
    np.testing.assert_array_equal(adapter.apply(base, action), FingerEffortResidual(scene).apply(base, action))
    assert adapter.requires_feedback(action)
    np.testing.assert_array_equal(adapter.apply(base, np.zeros(14)), NativeResidual(scene).apply(base,np.zeros(14)))


@pytest.mark.parametrize("magnitude", [-1., -.01, .01, 1.])
def test_native_effort_inversion_and_limits(scene, magnitude):
    adapter = FingerEffortResidual(scene)
    base = scene.data.ctrl.copy()
    action = np.zeros(14)
    action[7:] = magnitude
    result = adapter.apply(base, action)
    assert np.all(result[adapter.actuators] >= adapter.lower)
    assert np.all(result[adapter.actuators] <= adapter.upper)
    baseline = NativeResidual(scene).apply(base, np.zeros(14))
    lo, hi = baseline.copy(), baseline.copy()
    lo[scene.hand_u], hi[scene.hand_u] = adapter.lower[7:], adapter.upper[7:]
    nominal = adapter.effort(baseline)
    desired = nominal + magnitude * (adapter.effort(hi) - nominal if magnitude >= 0
                                     else nominal - adapter.effort(lo))
    np.testing.assert_allclose(adapter.effort(result), desired, atol=1e-12, rtol=0)
    # Independent native dynamics evaluation, not just the adapter's own formula.
    data = mujoco.MjData(scene.model)
    mujoco.mj_copyData(data, scene.model, scene.data)
    data.ctrl[:] = result
    mujoco.mj_forward(scene.model, data)
    np.testing.assert_allclose(data.qfrc_actuator[adapter.qvel], desired, atol=1e-12, rtol=0)


def test_saturated_finger_can_be_unloaded_without_increasing_native_cap(scene):
    adapter = FingerEffortResidual(scene)
    base = scene.data.ctrl.copy()
    base[scene.hand_u] = adapter.upper[7:]
    action = np.zeros(14)
    action[7:] = -.01
    result = adapter.apply(base, action)
    expected = adapter.effort(base)
    assert np.any(adapter.effort(result) < expected)
    assert np.all(adapter.effort(result) >= adapter.force_lower)
    assert np.all(adapter.effort(result) <= adapter.force_upper)


def test_inactive_fingers_and_saturated_direction_keep_original_targets(scene):
    adapter = FingerEffortResidual(scene)
    base = scene.data.ctrl.copy()
    base[scene.hand_u] = adapter.upper[7:]
    action = np.zeros(14)
    action[8] = -.01
    result = adapter.apply(base, action)
    keep = np.arange(14) != 8
    np.testing.assert_array_equal(result[keep], base[keep])
    # At the highest achievable effort, an increasing action must not recenter.
    action[8] = .01
    np.testing.assert_array_equal(adapter.apply(base, action), base)


@pytest.mark.parametrize("action", [np.zeros(13), np.full(14, np.nan), np.full(14, 2.)])
def test_bad_actions_reuse_existing_validation(scene, action):
    with pytest.raises(ValueError):
        FingerEffortResidual(scene).apply(scene.data.ctrl, action)


@pytest.mark.parametrize('acquisition', [False, True])
def test_effort_refresh_uses_current_nominal_feedback_at_physics_rate(scene, acquisition):
    branch = copy(scene)
    branch.data = mujoco.MjData(scene.model)
    mujoco.mj_copyData(branch.data, scene.model, scene.data)
    env = object.__new__(ResidualEnv)
    env.scene, env.residual = branch, FingerEffortResidual(branch)
    env.nominal_command = branch.data.ctrl.copy()
    env.previous_action = np.zeros(14)
    env.previous_action[7:] = -.01
    calls = []
    def nominal(command):
        calls.append(branch.data.time)
        return command
    env.controller = SimpleNamespace(feedback_required=lambda: acquisition, feedback=nominal)
    original = branch.step
    observations = []
    def step(command, *, feedback):
        def checked():
            result = feedback()
            observations.append((branch.data.time, env.residual.effort(result)))
            return result
        original(command, feedback=checked)
    branch.step = step
    env._advance(env.residual.apply(env.nominal_command, env.previous_action))
    assert len(observations) >= round(branch.config['controller_timestep']/branch.model.opt.timestep)
    assert bool(calls) == acquisition
    np.testing.assert_allclose(branch.data.qfrc_actuator[env.residual.qvel],
                               env.residual.effort(branch.data.ctrl), atol=1e-10, rtol=0)
    assert ResidualEnv.residual_type is FingerEffortResidual


