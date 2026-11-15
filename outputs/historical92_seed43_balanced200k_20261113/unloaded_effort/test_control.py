"""Focused native mechanics checks; no policy training or physical rollouts."""

from copy import copy
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

import controller.acquisition as acquisition
from controller.acquisition import GraspAcquisition, servo_parameters
from environment.config import load_yaml
from environment.scene import Scene
from rl.actions import FingerEffortResidual, NativeResidual, PhaseResidual

from outputs.historical92_seed43_balanced200k_20261113.unloaded_effort import control


@pytest.fixture(scope='module')
def source_scene():
    return Scene(load_yaml('configs/environment.yaml'))


@pytest.fixture
def scene(source_scene):
    # Share the immutable native model, but never state between test cases.
    branch = copy(source_scene)
    branch.data = mujoco.MjData(source_scene.model)
    mujoco.mj_copyData(branch.data, branch.model, source_scene.data)
    lower, upper, *_ = servo_parameters(branch)
    branch.data.qpos[branch.hand_q] = (lower+upper)/2
    branch.data.qvel[:] = 0.
    mujoco.mj_forward(branch.model, branch.data)
    return branch


@pytest.fixture
def hold(scene):
    # Exercise the real pressure method without planning an entire episode.
    value = GraspAcquisition.__new__(GraspAcquisition)
    value.scene = scene
    value.learned_force = True
    value.servo = servo_parameters(scene)
    value.preload_effort = np.zeros(7)
    value.pressure_reference = scene.data.qpos[scene.hand_q].copy()
    value.pressure_reference[1:] -= .002
    value.height_tolerance = .001
    value.pads = SimpleNamespace(support_contacts=lambda data, contacts, *a, **k: contacts)
    return value


def contacts_for(scene, loads):
    """Synthetic normal loads at real finger bodies, using native Jacobians."""
    rows = []
    for finger, (name, link, load) in enumerate(zip(
            ('thumb', 'index', 'middle'), (2, 1, 1), loads)):
        geom = next(i for i, name_at_i in enumerate(scene.geom_names)
                    if name_at_i.startswith(f'right_hand_{name}_{link}_link'))
        body = scene.model.geom_bodyid[geom]
        rows.append(dict(finger=finger, geom=geom,
            point=scene.data.xpos[body]+np.array([.01, .02, .01]),
            frame=np.eye(3), friction=np.ones(2), normal_force=load))
    return rows


def nominal(scene, hand):
    command = scene.data.ctrl.copy()
    command[scene.hand_u] = hand
    return command


def native_force(scene, command):
    """Evaluate MuJoCo independently of the adapter's predicted effort."""
    data = mujoco.MjData(scene.model)
    mujoco.mj_copyData(data, scene.model, scene.data)
    data.ctrl[:] = command
    mujoco.mj_forward(scene.model, data)
    return data.qfrc_actuator[scene.joint_v[7:]].copy()


def test_no_contact_restoration_no_longer_overrides_small_learned_effort(hold):
    scene = hold.scene
    adapter = FingerEffortResidual(scene)
    before = nominal(scene, control.ORIGINAL_PRESSURE_COMMAND(hold, 1., contacts=[]))
    after = nominal(scene, control.pressure_command(hold, 1., contacts=[]))
    action = np.zeros(14)
    action[10] = .05  # Small positive effort on the index proximal joint.
    gravity = scene.data.qfrc_bias[scene.joint_v[7:]]
    old_force = native_force(scene, adapter.apply(before, action))
    new_force = native_force(scene, adapter.apply(after, action))
    assert old_force[3]-gravity[3] < 0.
    assert new_force[3]-gravity[3] > 0.
    np.testing.assert_allclose(native_force(scene, after)[1:], gravity[1:], atol=1e-10)
    assert after[scene.hand_u[0]] == before[scene.hand_u[0]]


def test_zero_action_keeps_native_velocity_damping(hold):
    scene = hold.scene
    scene.data.qvel[scene.joint_v[7:]] = .01
    mujoco.mj_forward(scene.model, scene.data)
    baseline = nominal(scene, control.pressure_command(hold, 1., contacts=[]))
    result = FingerEffortResidual(scene).apply(baseline, np.zeros(14))
    np.testing.assert_array_equal(result, baseline)
    gravity = scene.data.qfrc_bias[scene.joint_v[7:]]
    damping = hold.servo[3][:, 2]*scene.data.qvel[scene.joint_v[7:]]
    np.testing.assert_allclose(native_force(scene, result)[1:],
                               (gravity+damping)[1:], atol=1e-10)


@pytest.mark.parametrize('ramp', [0., .3, 1.])
def test_all_loaded_contacts_preserve_exact_command(hold, ramp):
    contacts = contacts_for(hold.scene, [1., 2., 3.])
    preload = np.linspace(-.1, .1, 7)
    expected = control.ORIGINAL_PRESSURE_COMMAND(
        hold, ramp, preload_effort=preload, contacts=contacts)
    actual = control.pressure_command(hold, ramp, preload_effort=preload, contacts=contacts)
    np.testing.assert_array_equal(actual, expected)


def test_mixed_contact_uses_masked_reference_and_retains_geometric_normals(hold):
    contacts = contacts_for(hold.scene, [0., 2., 3.])
    # Thumb abduction shares the projected normal with thumb flexion. Retaining
    # its zero-load geometric contact is part of the original probe's behavior.
    hold.pressure_reference[0] -= .003
    reference = hold.pressure_reference
    expected_reference = reference.copy()
    expected_reference[1:3] = hold.scene.data.qpos[hold.scene.hand_q[1:3]]
    hold.pressure_reference = expected_reference
    expected = control.ORIGINAL_PRESSURE_COMMAND(hold, .4, contacts=contacts)
    without_geometry = control.ORIGINAL_PRESSURE_COMMAND(hold, .4, contacts=contacts[1:])
    hold.pressure_reference = reference
    baseline = control.ORIGINAL_PRESSURE_COMMAND(hold, .4, contacts=contacts)
    actual = control.pressure_command(hold, .4, contacts=contacts)
    np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(actual, without_geometry)
    np.testing.assert_array_equal(actual[3:], baseline[3:])
    assert hold.pressure_reference is reference


def test_contact_loss_and_reacquisition_restore_original_reference(hold):
    reference = hold.pressure_reference
    saved = reference.copy()
    loaded = contacts_for(hold.scene, [1., 1., 1.])
    original_loaded = control.ORIGINAL_PRESSURE_COMMAND(hold, 1., contacts=loaded)
    original_unloaded = control.ORIGINAL_PRESSURE_COMMAND(hold, 1., contacts=[])
    np.testing.assert_array_equal(control.pressure_command(hold, 1., contacts=loaded), original_loaded)
    assert not np.array_equal(control.pressure_command(hold, 1., contacts=[]), original_unloaded)
    np.testing.assert_array_equal(control.pressure_command(hold, 1., contacts=loaded), original_loaded)
    assert hold.pressure_reference is reference
    np.testing.assert_array_equal(reference, saved)


def test_original_reference_is_restored_when_pressure_call_raises(hold, monkeypatch):
    reference = hold.pressure_reference
    saved = reference.copy()
    def fail(self, *args, **kwargs):
        assert self.pressure_reference is not reference
        raise RuntimeError('deliberate pressure failure')
    monkeypatch.setattr(control, 'ORIGINAL_PRESSURE_COMMAND', fail)
    with pytest.raises(RuntimeError, match='deliberate pressure failure'):
        control.pressure_command(hold, 1., contacts=[])
    assert hold.pressure_reference is reference
    np.testing.assert_array_equal(reference, saved)


def test_analytical_mode_uses_original_path_without_experimental_sampling(hold, monkeypatch):
    hold.learned_force = False
    contacts = contacts_for(hold.scene, [0., 1., 1.])
    monkeypatch.setattr(acquisition, 'contact_state', lambda scene: contacts)
    monkeypatch.setattr(control, 'contact_state', lambda scene: pytest.fail('Experiment sampled analytical contacts'))
    expected = control.ORIGINAL_PRESSURE_COMMAND(hold, .5)
    np.testing.assert_array_equal(control.pressure_command(hold, .5), expected)


def test_implicit_contacts_use_current_filtered_inner_pad_measurements(hold, monkeypatch):
    raw = contacts_for(hold.scene, [1., 0., 1.])
    support = raw[1:]  # A loaded but unqualified thumb contact cannot retain restoration.
    reads, filters = [], []
    def read(scene):
        reads.append(scene)
        return raw
    def filter_contacts(data, contacts, tolerance, *, loaded_only):
        filters.append((data, contacts, tolerance, loaded_only))
        return support
    monkeypatch.setattr(control, 'contact_state', read)
    hold.pads.support_contacts = filter_contacts
    expected = control.pressure_command(hold, 1., contacts=support)
    np.testing.assert_array_equal(control.pressure_command(hold, 1.), expected)
    assert reads == [hold.scene]
    assert len(filters) == 1
    assert filters[0][1] is raw and filters[0][3] is False


@pytest.mark.parametrize('velocity', [-.3, .3])
@pytest.mark.parametrize('action_value', [-1., 1.])
def test_native_targets_and_forces_remain_bounded(hold, velocity, action_value):
    scene = hold.scene
    adapter = FingerEffortResidual(scene)
    scene.data.qpos[scene.hand_q] = adapter.lower[7:] if action_value < 0 else adapter.upper[7:]
    scene.data.qvel[scene.joint_v[7:]] = velocity
    mujoco.mj_forward(scene.model, scene.data)
    baseline = nominal(scene, control.pressure_command(hold, 1., contacts=[]))
    result = adapter.apply(baseline, np.r_[np.zeros(7), np.full(7, action_value)])
    assert np.all(result[adapter.actuators] >= adapter.lower)
    assert np.all(result[adapter.actuators] <= adapter.upper)
    force = native_force(scene, result)
    assert np.all(force >= adapter.force_lower-1e-10)
    assert np.all(force <= adapter.force_upper+1e-10)
    np.testing.assert_allclose(force, adapter.effort(result), atol=1e-10)


def test_pressure_correction_precedes_next_latched_effort_action(hold):
    scene = hold.scene
    hold.started = None
    residual = PhaseResidual(scene, acquired=lambda: hold.started is not None)
    hold.started = scene.data.time
    before = nominal(scene, control.ORIGINAL_PRESSURE_COMMAND(hold, 1., contacts=[]))
    with patch.object(GraspAcquisition, 'pressure_command', control.pressure_command):
        after = nominal(scene, hold.pressure_command(1., contacts=[]))
    assert GraspAcquisition.pressure_command is control.ORIGINAL_PRESSURE_COMMAND
    assert not residual.effort_active
    assert not np.array_equal(before, after)
    action = np.r_[np.zeros(7), np.full(7, .01)]
    np.testing.assert_array_equal(residual.apply(after, action), NativeResidual(scene).apply(after, action))
    residual.begin_action()
    assert residual.effort_active
    np.testing.assert_array_equal(residual.apply(after, action), FingerEffortResidual(scene).apply(after, action))
