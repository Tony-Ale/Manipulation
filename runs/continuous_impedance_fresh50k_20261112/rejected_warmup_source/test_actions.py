"""Native dynamics checks for the isolated 17-action impedance interface."""
from copy import copy

import mujoco
import numpy as np
import pytest

from environment.config import load_yaml
from environment.scene import Scene
from rl.actions import NativeResidual
from rl.env import ResidualEnv
from types import SimpleNamespace

from outputs.protected_force_20261109.continuous_impedance.actions import (
    ContinuousImpedanceResidual, FINGER_JOINTS,
)


@pytest.fixture(scope='module')
def template():
    settings = load_yaml('configs/environment.yaml')
    settings['viewer']['mode'] = 'off'
    return Scene(settings)


@pytest.fixture
def scene(template):
    scene = copy(template)
    scene.data = mujoco.MjData(template.model)
    mujoco.mj_copyData(scene.data, scene.model, template.data)
    adapter = ContinuousImpedanceResidual(scene)
    scene.data.qpos[adapter.qpos] = .5*(adapter.lower[7:]+adapter.upper[7:])
    scene.data.qvel[:] = 0.
    mujoco.mj_forward(scene.model, scene.data)
    return scene


def native_effort(scene, adapter, command):
    data = mujoco.MjData(scene.model)
    mujoco.mj_copyData(data, scene.model, scene.data)
    data.ctrl[:] = command
    mujoco.mj_forward(scene.model, data)
    return data.qfrc_actuator[adapter.qvel].copy()


def test_independent_finger_scales_and_native_arm_mapping(scene):
    adapter = ContinuousImpedanceResidual(scene)
    action = np.r_[np.linspace(-1., 1., 14), [-1., 0., 1.]]
    np.testing.assert_allclose(adapter.stiffness_scales(action), [.25, .5, 1.])
    command = adapter.apply(scene.data.ctrl, action)
    expected = NativeResidual(scene).apply(scene.data.ctrl, action[:14])
    np.testing.assert_array_equal(command[adapter.actuators[:7]], expected[adapter.actuators[:7]])


def test_actual_native_effort_matches_bias_stiffness_and_fixed_damping(scene):
    adapter = ContinuousImpedanceResidual(scene)
    target = scene.data.qpos[adapter.qpos].copy()+.0002
    adapter.equilibrium = lambda: target
    scene.data.qvel[adapter.qvel] = np.linspace(-.01, .01, 7)
    mujoco.mj_forward(scene.model, scene.data)
    action = np.r_[np.zeros(14), [-1., 0., 1.]]
    expected = (scene.data.qfrc_bias[adapter.qvel]
                + (-adapter.bias[:, 1])*np.array([.25, .5, 1.])[FINGER_JOINTS]*.0002
                + adapter.bias[:, 2]*scene.data.qvel[adapter.qvel])
    assert np.any(np.abs(scene.data.qfrc_bias[adapter.qvel]) > 1e-5)
    np.testing.assert_allclose(native_effort(scene, adapter, adapter.apply(scene.data.ctrl, action)),
                               expected, atol=1e-11, rtol=0.)


def test_restoring_slope_changes_independently_of_native_velocity_damping(scene):
    adapter = ContinuousImpedanceResidual(scene)
    target = scene.data.qpos[adapter.qpos].copy()
    adapter.equilibrium = lambda: target
    base = scene.data.ctrl.copy()
    action = np.r_[np.zeros(14), [-1., 0., 1.]]

    def compensated():
        command = adapter.apply(base, action)
        return native_effort(scene, adapter, command)-scene.data.qfrc_bias[adapter.qvel]

    initial = compensated()
    displacement = .0001
    scene.data.qpos[adapter.qpos] += displacement
    mujoco.mj_forward(scene.model, scene.data)
    moved = compensated()
    np.testing.assert_allclose((moved-initial)/displacement,
        adapter.bias[:, 1]*np.array([.25, .5, 1.])[FINGER_JOINTS], atol=1e-7, rtol=0.)
    speed = .001
    scene.data.qvel[adapter.qvel] += speed
    mujoco.mj_forward(scene.model, scene.data)
    moving = compensated()
    np.testing.assert_allclose((moving-moved)/speed, adapter.bias[:, 2], atol=1e-8, rtol=0.)


def test_extreme_actions_preserve_native_limits_and_model(scene):
    adapter = ContinuousImpedanceResidual(scene)
    model_fields = ('body_mass', 'dof_frictionloss', 'actuator_gainprm', 'actuator_biasprm',
                    'jnt_range', 'actuator_ctrlrange', 'actuator_forcerange', 'jnt_actfrcrange')
    original = {name: getattr(scene.model, name).copy() for name in model_fields}
    for sign in (-1., 1.):
        action = np.full(17, sign)
        command = adapter.apply(scene.data.ctrl, action)
        assert np.all(command[adapter.actuators] >= adapter.lower)
        assert np.all(command[adapter.actuators] <= adapter.upper)
        force = native_effort(scene, adapter, command)
        assert np.all(force >= adapter.force_lower-1e-12)
        assert np.all(force <= adapter.force_upper+1e-12)
    for name, value in original.items():
        np.testing.assert_array_equal(getattr(scene.model, name), value)


def test_equilibrium_provider_overrides_gravity_shifted_hand_commands(scene):
    target = scene.data.qpos[scene.hand_q].copy()
    adapter = ContinuousImpedanceResidual(scene, equilibrium=lambda: target)
    baseline = scene.data.ctrl.copy()
    baseline[scene.hand_u] = adapter.upper[7:]
    action = np.zeros(17)
    np.testing.assert_array_equal(adapter.equilibrium_targets(baseline, action), target)
    np.testing.assert_allclose(native_effort(scene, adapter, adapter.apply(baseline, action)),
                               scene.data.qfrc_bias[adapter.qvel], atol=1e-11, rtol=0.)


def test_held_action_refreshes_every_physics_step(scene):
    target = scene.data.qpos[scene.hand_q].copy()+.0005
    adapter = ContinuousImpedanceResidual(scene, equilibrium=lambda: target)
    env = object.__new__(ResidualEnv)
    env.scene, env.residual = scene, adapter
    env.nominal_command = scene.data.ctrl.copy()
    env.previous_action = np.zeros(17)
    env.controller = SimpleNamespace(feedback_required=lambda: False)
    original = adapter.apply
    calls = []

    def record(base, action):
        command = original(base, action)
        calls.append((scene.data.time, command[scene.hand_u].copy()))
        return command

    adapter.apply = record
    env._advance(original(env.nominal_command, env.previous_action))
    # Scene also refreshes once at the endpoint before its final mj_forward.
    assert len(calls) == 1+round(scene.config['controller_timestep']/scene.model.opt.timestep)
    assert len({time for time, _ in calls}) == len(calls)
    assert not np.array_equal(calls[0][1], calls[-1][1])


@pytest.mark.parametrize('action', [np.zeros(14), np.full(17, np.nan), np.full(17, 1.01)])
def test_invalid_action_is_rejected(scene, action):
    with pytest.raises(ValueError, match='17 finite'):
        ContinuousImpedanceResidual(scene).apply(scene.data.ctrl, action)
