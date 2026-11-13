"""Contact mechanics, native servo mapping and grasp-before-lift contracts."""

from types import SimpleNamespace
import mujoco
import numpy as np
import pytest

from controller.acquisition import GraspAcquisition, allocate_forces, contact_maps, effort_bounds
from controller.pipeline import Controller
from environment.config import load_yaml
from environment.scene import Scene


@pytest.fixture
def scene(monkeypatch):
    # These mechanics tests use synthetic contacts, not real pad orientations.
    from controller.finger_pads import FingerPads
    monkeypatch.setattr(FingerPads, 'contacts_valid', lambda *args, **kwargs: True)
    monkeypatch.setattr(FingerPads, 'support_contacts', lambda self, data, contacts, *args, **kwargs: contacts)
    scene = Scene(load_yaml('configs/environment.yaml'))
    from environment.model import HAND_NAMES, native_position_bounds
    low, high = native_position_bounds(scene.model, HAND_NAMES)
    scene.data.qpos[scene.hand_q] = (low+high)/2
    scene.data.qvel[:] = 0.
    mujoco.mj_forward(scene.model, scene.data)
    return scene


def opposed_contacts(scene):
    centre = scene.data.xipos[scene.body_ids['carton']]
    geoms = [next(g for g, name in enumerate(scene.geom_names) if name.startswith('right_hand_'+finger+'_'))
             for finger in ('thumb', 'index')]
    return [dict(finger=i, geom=geom, point=centre+np.array([side*.04, 0., 0.]),
                 frame=np.array([[-side, 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
                 friction=np.ones(2)) for i, (side, geom) in enumerate(zip((-1., 1.), geoms))]


def test_effort_only_map_matches_full_map_without_wrench_work(scene, monkeypatch):
    contacts = opposed_contacts(scene)
    expected = contact_maps(scene, contacts)[1]
    monkeypatch.setattr(np, 'cross', lambda *a, **kw: pytest.fail('Unused COM wrench computed'))
    np.testing.assert_array_equal(contact_maps(scene, contacts, effort_only=True), expected)
    assert contact_maps(scene, [], effort_only=True).shape == (7, 0)


def test_contact_metadata_reuse_still_reads_current_force_and_position(scene, monkeypatch):
    from controller.acquisition import contact_state
    obj = next(iter(scene.object_geoms))
    finger = next(i for i, name in enumerate(scene.geom_names) if name.startswith('right_hand_thumb_'))
    position = scene.data.xpos[scene.body_ids['carton']].copy()
    contact = SimpleNamespace(geom1=obj, geom2=finger, efc_address=0,
        pos=position.copy(), frame=np.eye(3).ravel(), friction=np.ones(5))
    class Contacts(list):
        def __getattr__(self, name):
            return np.array([getattr(c, name) for c in list.__iter__(self)])

        def __iter__(self):
            pytest.fail('Contact filtering must use native columns before reading individual contacts')

    scene.data = SimpleNamespace(contact=Contacts([contact]), force=2.,
        xpos=scene.data.xpos.copy(), xmat=scene.data.xmat.copy())
    def read_force(model, data, index, wrench):
        wrench[:] = [data.force, 0, 0, 0, 0, 0]
    monkeypatch.setattr(mujoco, 'mj_contactForce', read_force)
    first = contact_state(scene)[0]
    scene.data.force = 3.
    contact.pos[2] += .001
    second = contact_state(scene)[0]
    assert first['finger'] == second['finger'] == 0
    assert first['normal_force'] == 2. and second['normal_force'] == 3.
    np.testing.assert_array_equal(first['point'], position)
    np.testing.assert_array_equal(second['point'], contact.pos)
    pose = scene.pose('carton')
    np.testing.assert_array_equal(second['local_point'], (contact.pos-pose[:3, 3]) @ pose[:3, :3])


def test_ramp_reuses_current_contacts_and_skips_discarded_closure(scene, monkeypatch):
    import controller.acquisition as module
    from controller.grasp import native_hand_targets
    opening, closing = native_hand_targets(scene)
    plan = SimpleNamespace(grasp=dict(opening=opening, closing=closing,
        contact_quality=dict(contact_fractions=[None]*7)),
        demonstration=SimpleNamespace(events=dict(grasp=dict(start_seconds=1., end_seconds=2.))))
    config = load_yaml('configs/controller.yaml')
    config['acquisition']['verification'] = False
    hold = GraspAcquisition(scene, plan, config, learned_force=True)
    hold.started = 1.
    hold.pressure_reference = scene.data.qpos[scene.hand_q].copy()
    hold.preload_effort = np.zeros(7)
    scene.data.time = 1.5
    contacts = [dict(c, normal_force=1.) for c in opposed_contacts(scene)]
    calls = []
    def read_contacts(scene):
        calls.append(1)
        return contacts
    monkeypatch.setattr(module, 'contact_state', read_contacts)
    expected = hold.pressure_command(.5)
    calls.clear()
    monkeypatch.setattr(module, 'closure_position', lambda *a: pytest.fail('Discarded closure computed'))
    monkeypatch.setattr(module, 'effort_bounds', lambda *a: pytest.fail('Discarded closure bounds computed'))
    np.testing.assert_array_equal(hold.step(1.5), expected)
    assert len(calls) == 1
    assert hold.contact_times == {0: 1.5, 1: 1.5}
    # The next call reads new forces even if simulation time did not advance.
    contacts[0]['normal_force'] = 2.
    hold.step(1.5)
    assert len(calls) == 2


def test_friction_allocation_balances_weight_and_com_moment(scene):
    contacts = opposed_contacts(scene)
    settings = load_yaml('configs/controller.yaml')['acquisition']
    load = np.array([0., 0., 1., 0., 0., 0.])
    result = allocate_forces(scene, contacts, load, settings)
    assert result is not None
    np.testing.assert_allclose(result['forces'].sum(0), load[:3], atol=1e-7)
    torque = sum(np.cross(c['point']-scene.data.xipos[scene.body_ids['carton']], f)
                 for c, f in zip(contacts, result['forces']))
    np.testing.assert_allclose(torque, 0., atol=1e-7)
    assert result['normal'].sum() == pytest.approx(1.)
    assert allocate_forces(scene, contacts, load, settings, caps=[.1, .1]) is None
    assert allocate_forces(scene, [], load, settings) is None


def test_native_position_servo_conversion_matches_actual_actuator_force(scene):
    *_, gravity, gain, offset, lower, upper = effort_bounds(scene)
    target_effort = np.full(7, .1)
    command = (target_effort-offset)/gain
    assert np.all((command >= lower) & (command <= upper))
    scene.data.ctrl[scene.hand_u] = command
    mujoco.mj_forward(scene.model, scene.data)
    np.testing.assert_allclose(scene.data.actuator_force[scene.hand_u], target_effort, atol=1e-8)


def test_support_contacts_have_no_finger_actuation_authority(scene):
    contact = opposed_contacts(scene)[0]
    contact['finger'] = None
    _, effort, _, _ = contact_maps(scene, [contact])
    np.testing.assert_array_equal(effort, np.zeros((7, 4)))


@pytest.mark.parametrize("verify", [True, False])
def test_source_clock_waits_for_acquisition_and_then_resumes(monkeypatch, verify):
    import controller.pipeline as module
    events = dict(grasp=dict(start_seconds=1., end_seconds=2.),
                  lift_off=dict(start_seconds=3.), release=dict(start_seconds=5., end_seconds=6.))
    pose = np.eye(4)
    controller = Controller.__new__(Controller)
    controller.plan = SimpleNamespace(demonstration=SimpleNamespace(events=events, times=np.array([0., 7.])),
        acquisition_pose=pose, object_trajectory=SimpleNamespace(sample=lambda t: pose),
        grasp=dict(opening=np.zeros(7), closing=np.ones(7)))
    controller.scene = SimpleNamespace(data=SimpleNamespace(ctrl=np.zeros(14), qpos=np.zeros(14)),
        arm_u=np.arange(7), hand_u=np.arange(7, 14), arm_q=np.arange(7), hand_q=np.arange(7, 14))
    controller.ik = SimpleNamespace(step=lambda target, **kwargs: np.zeros(14),
                                    configuration=SimpleNamespace(update=lambda q: None))
    controller.arm_constraints = []
    controller.acquisition = SimpleNamespace(verify=verify, ready=False, initial_pose=pose, step=lambda t: np.zeros(7))
    controller.delay = 0.
    monkeypatch.setattr(module, 'sample_hand_target', lambda *args: pose)
    monkeypatch.setattr(module, 'joint_command', lambda scene, q: q.copy())
    controller.command(3.1)
    if not verify:
        assert controller.source_time == 3.1 and controller.delay == 0.
        return
    assert controller.source_time == 3.
    controller.command(4.)
    assert controller.source_time == 3.
    controller.acquisition.ready = True
    controller.command(4.1)
    assert controller.source_time == pytest.approx(3.1)


def test_touch_precedes_effort_ramp_and_verified_hold(scene, monkeypatch):
    import controller.acquisition as module
    from controller.grasp import native_hand_targets
    opening, closing = native_hand_targets(scene)
    plan = SimpleNamespace(grasp=dict(opening=opening, closing=closing,
        contact_quality=dict(contact_fractions=[None, .5, .5, .5, .5, None, None])),
        demonstration=SimpleNamespace(events=dict(grasp=dict(start_seconds=1., end_seconds=2.))))
    config = load_yaml('configs/controller.yaml')
    acquisition = GraspAcquisition(scene, plan, config)
    contacts = opposed_contacts(scene)
    third = dict(contacts[1], finger=2, point=scene.data.xipos[scene.body_ids['carton']]+[0., .04, 0.])
    contacts.append(third)
    for contact in contacts:
        contact['normal_force'] = 1.
    active = contacts[:1]
    monkeypatch.setattr(module, 'contact_state', lambda scene: active)
    monkeypatch.setattr(module, 'allocate_forces', lambda *args, **kwargs: {'residual': 0., 'normal_effort': np.full(7, .1), 'margin': 1.})
    scene.data.time = 1.
    acquisition.step(2.)
    assert acquisition.started is None and not acquisition.ready
    active = contacts
    scene.data.time = 2.
    command = acquisition.step(2.)
    assert acquisition.started == 2. and not acquisition.ready
    assert not np.array_equal(command, closing)
    for time in np.arange(2.1, 4.1, .1):
        scene.data.time = time
        command = acquisition.step(time)
    assert not np.array_equal(command, closing)
    np.testing.assert_allclose(command, acquisition.pressure_command(1.))
    assert acquisition.ready and acquisition.phase == 'holding'


@pytest.mark.parametrize('learned_force', [False, True])
def test_unloaded_third_finger_never_authorizes_lift(scene, monkeypatch, learned_force):
    import controller.acquisition as module
    from controller.grasp import native_hand_targets
    opening, closing = native_hand_targets(scene)
    plan = SimpleNamespace(grasp=dict(opening=opening, closing=closing,
        contact_quality=dict(contact_fractions=[None, .5, .5, .5, .5, None, None])),
        demonstration=SimpleNamespace(events=dict(grasp=dict(start_seconds=1., end_seconds=2.))))
    config = load_yaml('configs/controller.yaml')
    config['acquisition']['verification'] = True
    acquisition = GraspAcquisition(scene, plan, config, learned_force=learned_force)
    contacts = opposed_contacts(scene)
    third = dict(contacts[1], finger=2, point=scene.data.xipos[scene.body_ids['carton']]+[0., .04, 0.])
    contacts.append(third)
    for contact in contacts:
        contact['normal_force'] = 0. if contact['finger'] == 2 else 1.
    monkeypatch.setattr(module, 'contact_state', lambda scene: contacts)
    for time in (2., 3., 4., 5.):
        scene.data.time = time
        acquisition.step(time)
    assert not acquisition.ready and acquisition.stable == 0.
    # PPO can begin effort at geometric touch. Analytical preload waits for load.
    assert acquisition.started == (2. if learned_force else None)
    if learned_force:
        np.testing.assert_array_equal(acquisition.preload_effort, np.zeros(7))


def test_three_contacts_with_wrong_pad_orientation_do_not_start_force_ramp(scene, monkeypatch):
    import controller.acquisition as module
    from controller.grasp import native_hand_targets
    opening, closing = native_hand_targets(scene)
    plan = SimpleNamespace(grasp=dict(opening=opening, closing=closing,
        contact_quality=dict(contact_fractions=[.5]*7)), demonstration=SimpleNamespace(
            events=dict(grasp=dict(start_seconds=1., end_seconds=2.))))
    config = load_yaml('configs/controller.yaml')
    config['acquisition']['verification'] = True
    acquisition = GraspAcquisition(scene, plan, config, learned_force=True)
    contacts = opposed_contacts(scene)
    contacts.append(dict(contacts[1], finger=2))
    for contact in contacts:
        contact['normal_force'] = 0.
    monkeypatch.setattr(module, 'contact_state', lambda scene: contacts)
    monkeypatch.setattr(acquisition.pads, 'contacts_valid', lambda *args, **kwargs: False)
    scene.data.time = 2.
    acquisition.step(2.)
    assert acquisition.started is None and not acquisition.ready
    assert acquisition.reason == 'inner_pads_not_aligned'
    monkeypatch.setattr(acquisition.pads, 'contacts_valid', lambda *args, **kwargs: True)
    acquisition.step(2.)
    assert acquisition.started == 2. and not acquisition.ready


def test_unqualified_contact_still_stops_that_finger_from_curling(scene, monkeypatch):
    import controller.acquisition as module
    from controller.grasp import native_hand_targets
    opening, closing = native_hand_targets(scene)
    plan = SimpleNamespace(grasp=dict(opening=opening, closing=closing,
        contact_quality=dict(contact_fractions=[.5]*7)), demonstration=SimpleNamespace(
            events=dict(grasp=dict(start_seconds=1., end_seconds=2.))))
    acquisition = GraspAcquisition(scene, plan, load_yaml('configs/controller.yaml'))
    raw = opposed_contacts(scene)
    for contact in raw:
        contact['normal_force'] = 1.
    monkeypatch.setattr(module, 'contact_state', lambda scene: raw)
    monkeypatch.setattr(acquisition.pads, 'support_contacts', lambda *args, **kwargs: [])
    scene.data.time = 4.
    command = acquisition.step(4.)
    *_, gravity, gain, offset, lower, upper = effort_bounds(scene)
    expected = np.clip(scene.data.qpos[scene.hand_q]+gravity/gain, lower, upper)
    np.testing.assert_allclose(command[3:5], expected[3:5])
    assert not acquisition.ready and acquisition.started is None


def test_three_collinear_loaded_contacts_do_not_form_stabilizing_triangle(scene, monkeypatch):
    import controller.acquisition as module
    from controller.grasp import native_hand_targets
    opening, closing = native_hand_targets(scene)
    plan = SimpleNamespace(grasp=dict(opening=opening, closing=closing,
        contact_quality=dict(contact_fractions=[None, .5, .5, .5, .5, .5, .5])),
        demonstration=SimpleNamespace(events=dict(grasp=dict(start_seconds=1., end_seconds=2.))))
    config = load_yaml('configs/controller.yaml')
    config['acquisition']['verification'] = True
    acquisition = GraspAcquisition(scene, plan, config)
    contacts = opposed_contacts(scene)
    contacts.append(dict(contacts[1], finger=2, point=scene.data.xipos[scene.body_ids['carton']].copy()))
    for contact in contacts:
        contact['normal_force'] = 1.
    monkeypatch.setattr(module, 'contact_state', lambda scene: contacts)
    monkeypatch.setattr(module, 'allocate_forces', lambda *args, **kwargs: {'residual': 0., 'normal_effort': np.full(7, .1), 'margin': 1.})
    for time in np.arange(2., 5., .1):
        scene.data.time = time
        acquisition.step(time)
    assert not acquisition.ready and acquisition.stable == 0.


def test_below_com_contacts_do_not_veto_an_otherwise_verified_hold(scene, monkeypatch):
    import controller.acquisition as module
    from controller.grasp import native_hand_targets
    opening, closing = native_hand_targets(scene)
    plan = SimpleNamespace(grasp=dict(opening=opening, closing=closing,
        contact_quality=dict(contact_fractions=[.5]*7)), demonstration=SimpleNamespace(
            events=dict(grasp=dict(start_seconds=1., end_seconds=2.))))
    config = load_yaml('configs/controller.yaml')
    config['acquisition']['verification'] = True
    acquisition = GraspAcquisition(scene, plan, config)
    contacts = opposed_contacts(scene)
    contacts.append(dict(contacts[1], finger=2,
        point=scene.data.xipos[scene.body_ids['carton']]+[0., .04, 0.]))
    for contact in contacts:
        contact['point'] = contact['point']-np.array([0., 0., .005])
        contact['normal_force'] = 1.
    monkeypatch.setattr(module, 'contact_state', lambda scene: contacts)
    monkeypatch.setattr(module, 'allocate_forces', lambda *args, **kwargs: {'residual': 0., 'normal_effort': np.full(7, .1), 'margin': 1.})
    for time in np.arange(2., 4.1, .1):
        scene.data.time = time
        acquisition.step(time)
    assert acquisition.ready
    assert len(acquisition.contact_heights) == 3
    assert all(height < 0. for height in acquisition.contact_heights.values())


@pytest.mark.parametrize('complete_closure', [False, True])
def test_verification_off_does_not_call_force_capacity_solver(scene, monkeypatch, complete_closure):
    import controller.acquisition as module
    from controller.grasp import native_hand_targets
    opening, closing = native_hand_targets(scene)
    config = load_yaml('configs/controller.yaml')
    config['acquisition']['verification'] = False
    plan = SimpleNamespace(grasp=dict(opening=opening, closing=closing,
        contact_quality=dict(contact_fractions=np.ones(7), touch_target=closing)),
        demonstration=SimpleNamespace(events=dict(grasp=dict(start_seconds=1., end_seconds=2.))))
    from outputs.upright_uncertainty_fresh_20261104.closure_sequence_probe import CompleteClosure
    kind = CompleteClosure if complete_closure else GraspAcquisition
    hold = kind(scene, plan, config, learned_force=True)
    monkeypatch.setattr(module, 'allocate_forces', lambda *a, **k: pytest.fail('No verification LP'))
    monkeypatch.setattr(module, 'contact_state', lambda *a: [])
    handoff = 3. if complete_closure else 2.
    scene.data.time = handoff-.1
    hold.step(handoff-.1)
    assert hold.started is None
    scene.data.time = handoff
    hold.step(handoff)
    assert hold.started == handoff
    scene.data.time = handoff+1.
    hold.step(handoff+1.)
    assert hold.ready and hold.verification is None
