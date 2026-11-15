"""Contracts for the isolated unsupported-finger command correction."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from controller import acquisition
from controller.acquisition import GraspAcquisition, servo_parameters
from outputs.merged_best_100k_corrections import fingers


@pytest.fixture
def hold(monkeypatch):
    controller = GraspAcquisition.__new__(GraspAcquisition)
    q = np.linspace(.1, .4, 7)
    data = SimpleNamespace(qpos=q.copy(), qvel=np.linspace(-.1, .1, 7),
                           qfrc_bias=np.linspace(.01, .07, 7))
    controller.scene = SimpleNamespace(data=data, hand_q=np.arange(7), joint_v=np.arange(-7, 7),
                                      model=SimpleNamespace(dof_frictionloss=np.full(7, .03)))
    controller.servo = (np.full(7, -2.), np.full(7, 2.), np.full(7, 10.),
                        np.column_stack((np.zeros(7), np.full(7, -10.), np.full(7, -.2))))
    controller.pressure_reference = q-np.linspace(.02, .08, 7)
    controller.preload_effort = np.linspace(-.1, .1, 7)
    controller.height_tolerance = .001
    controller.learned_force = True
    controller.ready, controller.started = True, 4.5
    controller.pads = SimpleNamespace(support_contacts=lambda *args, **kwargs: [])
    monkeypatch.setattr(acquisition, 'contact_maps', lambda scene, contacts, **kw:
                        np.repeat(np.column_stack([c['direction'] for c in contacts]), 4, axis=1))
    return controller


def contacts(loads):
    # Include cross-coupling deliberately. Output-row masking must preserve
    # opposition/loaded outputs even when a zero-load thumb enters the projector.
    directions = ([1., 1., .5, 0., 0., 0., 0.],
                  [0., 0., 0., 1., .4, 0., 0.],
                  [0., 0., 0., 0., 0., 1., .3])
    return [dict(finger=i, normal_force=load, direction=np.array(directions[i]))
            for i, load in enumerate(loads)]


def test_all_loaded_calls_original_once_with_exact_output(hold, monkeypatch):
    rows = contacts([1., 2., 3.])
    expected = fingers.ORIGINAL_PRESSURE_COMMAND(hold, .4, contacts=rows)
    calls = []
    original = fingers.ORIGINAL_PRESSURE_COMMAND
    def recorded(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(fingers, 'ORIGINAL_PRESSURE_COMMAND', recorded)
    np.testing.assert_array_equal(fingers.pressure_command(hold, .4, contacts=rows), expected)
    assert calls == [1]


def test_unloaded_flexion_has_no_restoration_and_opposition_is_preserved(hold):
    reference = hold.pressure_reference.copy()
    q = hold.scene.data.qpos.copy()
    baseline = fingers.ORIGINAL_PRESSURE_COMMAND(hold, 1., contacts=[])
    result = fingers.pressure_command(hold, 1., contacts=[])
    lower, upper, gain, bias = hold.servo
    gravity = hold.scene.data.qfrc_bias
    friction = hold.scene.model.dof_frictionloss*np.sign(hold.preload_effort)
    expected = np.clip((gravity+hold.preload_effort+friction-bias[:, 0]-bias[:, 1]*q)/gain, lower, upper)
    np.testing.assert_array_equal(result[1:], expected[1:])
    assert result[0] == baseline[0]
    np.testing.assert_array_equal(hold.pressure_reference, reference)
    np.testing.assert_array_equal(hold.scene.data.qpos, q)
    assert hold.started == 4.5 and hold.ready


@pytest.mark.parametrize('loads', ([0., 2., 3.], [1., 0., 3.], [1., 2., 0.]))
def test_loaded_outputs_and_thumb_opposition_stay_exact_with_projector_coupling(hold, loads):
    rows = contacts(loads)
    old = fingers.ORIGINAL_PRESSURE_COMMAND(hold, .6, contacts=rows)
    new = fingers.pressure_command(hold, .6, contacts=rows)
    preserved = [0]
    for i, (_, joints) in enumerate(acquisition.FINGERS):
        if loads[i] > 0.:
            preserved.extend(range(joints.start, joints.stop))
    np.testing.assert_array_equal(new[preserved], old[preserved])
    assert np.any(new != old)


def test_supplied_contacts_are_reused_and_contact_map_is_computed_once(hold, monkeypatch):
    calls = []
    original = acquisition.contact_maps
    def recorded(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(acquisition, 'contact_maps', recorded)
    monkeypatch.setattr(acquisition, 'contact_state', lambda *args: pytest.fail('contacts re-read'))
    fingers.pressure_command(hold, 1., contacts=contacts([0., 1., 1.]))
    assert calls == [1]


def test_missing_contacts_use_existing_inner_pad_classifier_once(hold, monkeypatch):
    calls = []
    raw = object()
    monkeypatch.setattr(acquisition, 'contact_state', lambda scene: raw)
    def support(data, rows, tolerance, *, loaded_only):
        calls.append((rows, tolerance, loaded_only))
        return contacts([0., 1., 1.])
    hold.pads.support_contacts = support
    result = fingers.pressure_command(hold, .3)
    expected = fingers.pressure_command(hold, .3, contacts=contacts([0., 1., 1.]))
    np.testing.assert_array_equal(result, expected)
    assert calls == [(raw, .001, False)]


def test_native_target_clipping_and_preload_override_are_preserved(hold):
    preload = np.array([1e3, -1e3, 1e3, -1e3, 1e3, -1e3, 1e3])
    result = fingers.pressure_command(hold, 1., contacts=[], preload_effort=preload)
    np.testing.assert_array_equal(result, np.sign(preload)*2.)


def test_analytical_force_controller_is_unchanged(hold):
    hold.learned_force = False
    expected = fingers.ORIGINAL_PRESSURE_COMMAND(hold, .3, contacts=[])
    np.testing.assert_array_equal(fingers.pressure_command(hold, .3, contacts=[]), expected)


def test_context_is_scoped_and_restores_after_exception():
    original = GraspAcquisition.pressure_command
    with pytest.raises(RuntimeError):
        with fingers.unsupported_finger_control():
            assert GraspAcquisition.pressure_command is fingers.pressure_command
            raise RuntimeError('episode failed')
    assert GraspAcquisition.pressure_command is original


def test_native_servo_effort_loses_only_unsupported_posture_term():
    from environment.config import load_yaml
    from environment.model import HAND_NAMES, native_position_bounds
    from environment.scene import Scene
    scene = Scene(load_yaml('configs/environment.yaml'))
    low, high = native_position_bounds(scene.model, HAND_NAMES)
    scene.data.qpos[scene.hand_q] = (low+high)/2
    scene.data.qvel[scene.joint_v[7:]] = .02
    mujoco.mj_forward(scene.model, scene.data)
    hold = GraspAcquisition.__new__(GraspAcquisition)
    hold.scene, hold.servo = scene, servo_parameters(scene)
    hold.learned_force = True
    hold.pressure_reference = scene.data.qpos[scene.hand_q]-.001
    hold.preload_effort = np.zeros(7)
    original_model = {name: getattr(scene.model, name).copy() for name in
                      ('dof_damping', 'jnt_range', 'actuator_forcerange', 'actuator_gainprm', 'actuator_biasprm')}
    before = fingers.ORIGINAL_PRESSURE_COMMAND(hold, 1., contacts=[])
    after = fingers.pressure_command(hold, 1., contacts=[])
    _, _, gain, bias, *_ = hold.servo
    q, velocity = scene.data.qpos[scene.hand_q], scene.data.qvel[scene.joint_v[7:]]
    offset = bias[:, 0]+bias[:, 1]*q+bias[:, 2]*velocity
    expected = scene.data.qfrc_bias[scene.joint_v[7:]]+bias[:, 2]*velocity
    np.testing.assert_allclose((gain*after+offset)[1:], expected[1:], atol=1e-12)
    assert after[0] == before[0]
    scene.data.ctrl[scene.hand_u] = after
    mujoco.mj_forward(scene.model, scene.data)
    np.testing.assert_allclose(scene.data.actuator_force[scene.hand_u][1:], expected[1:], atol=1e-10)
    for name, values in original_model.items():
        np.testing.assert_array_equal(getattr(scene.model, name), values)
