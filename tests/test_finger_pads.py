"""Native inner-face geometry and rejection of rolled, edge and rear contacts."""
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller.finger_pads import FingerPads
from controller.finger_pads import closure_position
from controller.grasp import native_hand_targets, pad_contacts_valid
from environment.config import load_yaml
from environment.scene import Scene


@pytest.fixture(scope='module')
def scene():
    return Scene(load_yaml('configs/environment.yaml'))


def test_contact_patch_reuses_world_normal_within_each_geom(scene, monkeypatch):
    pads = FingerPads(scene, *native_hand_targets(scene))
    pad = pads.pads[0]
    point, normal = pads.world(scene.data, 0)
    contacts = [dict(finger=0, geom=pad['geom'], point=point.copy(),
                     frame=np.array([normal, normal, normal]), normal_force=1.) for _ in range(8)]
    original = pads.world
    calls = []
    def world(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(pads, 'world', world)
    monkeypatch.setattr(pads, 'measure', lambda *a, **kw: pytest.fail('Unused full grasp measurement'))
    result = pads.support_contacts(scene.data, contacts, 0.)
    assert len(result) == len(contacts)
    assert len(calls) <= 2


def test_cached_face_classification_matches_original_geometry_rule(scene):
    pads = FingerPads(scene, *native_hand_targets(scene))
    for pad in pads.surfaces.values():
        expected = [face @ pad['normal'] > np.max(abs(face @ pad['tangent']))
                    for face in pad['planes'][:, :3]]
        np.testing.assert_array_equal(pad['inner_faces'], expected)


def test_contiguous_hull_normals_preserve_exact_point_projections(scene):
    pads = FingerPads(scene, *native_hand_targets(scene))
    points = np.random.default_rng(42).normal(size=(100, 3))
    for pad in pads.surfaces.values():
        assert pad['normals'].flags.c_contiguous
        for point in points:
            np.testing.assert_array_equal(pad['normals'] @ point, pad['planes'][:, :3] @ point)
        batched = (pad['normals'] @ points[..., None])[..., 0]
        np.testing.assert_array_equal(batched, np.array([pad['planes'][:, :3] @ point for point in points]))


def test_contact_patch_batches_hull_projection(scene, monkeypatch):
    pads = FingerPads(scene, *native_hand_targets(scene))
    pad = pads.pads[0]
    point, normal = pads.world(scene.data, 0)
    contacts = [dict(finger=0, geom=pad['geom'], point=point.copy(),
                    frame=np.array([normal, normal, normal]), normal_force=1.) for _ in range(8)]
    calls = []
    class Normals(np.ndarray):
        def __matmul__(self, other):
            calls.append(1)
            return np.asarray(self) @ other
    monkeypatch.setitem(pad, 'normals', pad['normals'].view(Normals))
    result = pads.support_contacts(scene.data, contacts, 0.)
    assert len(result) == len(contacts)
    assert len(calls) == 1


def test_empty_support_does_not_read_any_body_transform(scene):
    from types import SimpleNamespace
    pads = FingerPads(scene, *native_hand_targets(scene))
    assert pads.support_contacts(SimpleNamespace(), [], .001) == []


def test_native_pad_normals_and_centres_move_with_the_fingers(scene):
    pads = FingerPads(scene, *native_hand_targets(scene))
    data = mujoco.MjData(scene.model)
    data.qpos[:] = scene.data.qpos
    data.qpos[scene.arm_q[0]] += .2
    mujoco.mj_forward(scene.model, data)
    for finger, pad in enumerate(pads.pads):
        point, normal = pads.world(data, finger)
        check = pads.measure(data, finger, point, pad['geom'], normal)
        assert check['angle'] == pytest.approx(0., abs=1e-7)
        assert check['front_surface'] and check['interior_metres'] > .001
        assert np.linalg.norm(normal) == pytest.approx(1.)


def test_flat_native_pad_passes_but_45_degree_roll_and_back_contact_fail(scene):
    pads = FingerPads(scene, *native_hand_targets(scene))
    settings = load_yaml('configs/controller.yaml')['ik']
    checks = []
    for finger, pad in enumerate(pads.pads):
        point, normal = pads.world(scene.data, finger)
        checks.append(pads.measure(scene.data, finger, point, pad['geom'], normal))
    assert pad_contacts_valid({'pad_contacts': checks}, settings)
    finger = 2
    point, normal = pads.world(scene.data, finger)
    axis = scene.data.xmat[pads.pads[finger]['body']].reshape(3, 3) @ pads.pads[finger]['tangent'][:, 0]
    for angle in (np.pi/4, np.pi):
        inward = Rotation.from_rotvec(axis*angle).apply(normal)
        changed = pads.measure(scene.data, finger, point, pads.pads[finger]['geom'], inward)
        assert not pad_contacts_valid({'pad_contacts': [*checks[:2], changed]}, settings)


def test_loaded_side_contact_cannot_certify_a_grasp(scene):
    pads = FingerPads(scene, *native_hand_targets(scene))
    contacts = []
    for finger, pad in enumerate(pads.pads):
        point, normal = pads.world(scene.data, finger)
        contacts.append(dict(finger=finger, geom=pad['geom'], point=point,
                             normal_force=1., frame=np.array([normal, [0., 1., 0.], [0., 0., 1.]])))
    assert pads.contacts_valid(scene.data, contacts, .001)
    contacts[2]['geom'] = scene.model.geom('right_hand_middle_0_link_geom_1').id
    assert not pads.contacts_valid(scene.data, contacts, .001)


def test_zero_load_inner_face_touch_can_start_pressure_but_does_not_certify_load(scene):
    pads = FingerPads(scene, *native_hand_targets(scene))
    contacts = []
    for finger, pad in enumerate(pads.pads):
        point, normal = pads.world(scene.data, finger)
        contacts.append(dict(finger=finger, geom=pad['geom'], point=point, normal_force=0.,
            frame=np.array([normal, [0., 1., 0.], [0., 0., 1.]])))
    assert pads.contacts_valid(scene.data, contacts, .001, loaded_only=False)
    assert not pads.contacts_valid(scene.data, contacts, .001)


def test_native_proximal_inner_face_is_valid_support_and_back_contact_is_not(scene):
    pads = FingerPads(scene, *native_hand_targets(scene))
    contacts = []
    for finger in range(3):
        pad = next(p for p in pads.surfaces.values() if p['finger'] == finger and p is not pads.pads[finger])
        point, normal = pads.world(scene.data, finger, pad['geom'])
        contacts.append(dict(finger=finger, geom=pad['geom'], point=point, normal_force=1.,
            frame=np.array([normal, [0., 1., 0.], [0., 0., 1.]])))
    assert pads.contacts_valid(scene.data, contacts, .001)
    contacts[2]['frame'][0] *= -1.
    assert not pads.contacts_valid(scene.data, contacts, .001)


def test_back_facing_contact_skips_hull_projection(scene, monkeypatch):
    pads = FingerPads(scene, *native_hand_targets(scene))
    pad = pads.pads[0]
    point, normal = pads.world(scene.data, 0)
    contact = dict(finger=0, geom=pad['geom'], point=point, normal_force=1.,
                   frame=np.array([-normal, [0., 1., 0.], [0., 0., 1.]]))
    monkeypatch.setitem(pad, 'planes', None)
    assert pads.support_contacts(scene.data, [contact], .001) == []


def test_closure_passes_through_fitted_contact_posture_before_pressure_target():
    opening, waypoint, closing = np.array([0., 0.]), np.array([1., 0.]), np.array([1., 3.])
    np.testing.assert_array_equal(closure_position(opening, waypoint, closing, .25), waypoint)
    np.testing.assert_array_equal(closure_position(opening, waypoint, closing, 1.), closing)
    np.testing.assert_array_equal(closure_position(opening, waypoint, closing, 0.), opening)


def test_native_arm_bias_compensation_uses_existing_servo_gains_and_bounds(scene):
    from controller.pipeline import joint_command
    data = mujoco.MjData(scene.model)
    data.qpos[:] = scene.data.qpos
    mujoco.mj_forward(scene.model, data)
    from copy import copy
    private = copy(scene)
    private.data = data
    command = joint_command(private, data.qpos.copy())
    expected = data.qfrc_bias[scene.joint_v[:7]].copy()
    data.ctrl[:] = command
    mujoco.mj_forward(scene.model, data)
    np.testing.assert_allclose(data.actuator_force[scene.arm_u], expected, atol=1e-8)
    lower, upper = scene.arm_command_bounds
    assert np.all(command[scene.arm_u] >= lower) and np.all(command[scene.arm_u] <= upper)


def test_edge_centroid_is_rejected_even_with_three_aligned_loaded_fingers(scene):
    pads = FingerPads(scene, *native_hand_targets(scene))
    contacts = []
    for finger, pad in enumerate(pads.pads):
        point, normal = pads.world(scene.data, finger)
        if finger == 2:
            # Move from the centre exactly to a native projected boundary.
            eq = pad['footprint']
            direction = eq[0, :2]
            distance = min(-row[2]/(row[:2] @ direction) for row in eq if row[:2] @ direction > 0.)
            rotation = scene.data.xmat[pad['body']].reshape(3, 3)
            point += rotation @ pad['tangent'] @ (direction*distance)
        contacts.append(dict(finger=finger, geom=pad['geom'], point=point,
            normal_force=1., frame=np.array([normal, [0., 1., 0.], [0., 0., 1.]])))
    assert not pads.contacts_valid(scene.data, contacts, .001)


def test_scratch_contact_pipeline_matches_full_position_pipeline(scene):
    from controller.finger_pads import _update_contact_geometry
    from environment.model import native_position_bounds, ARM_NAMES, HAND_NAMES
    full, scratch = mujoco.MjData(scene.model), mujoco.MjData(scene.model)
    low, high = native_position_bounds(scene.model, ARM_NAMES + HAND_NAMES)
    rng = np.random.default_rng(96058)
    for _ in range(100):
        full.qpos[:] = scene.data.qpos
        full.qpos[scene.joint_q] = rng.uniform(low, high)
        scratch.qpos[:] = full.qpos
        mujoco.mj_fwdPosition(scene.model, full)
        _update_contact_geometry(scene.model, scratch)
        for field in ('xpos', 'xmat', 'site_xpos', 'site_xmat', 'geom_xpos', 'geom_xmat'):
            np.testing.assert_array_equal(getattr(full, field), getattr(scratch, field))
        assert full.ncon == scratch.ncon
        for field in ('geom1', 'geom2', 'dist', 'frame'):
            np.testing.assert_array_equal(getattr(full.contact, field), getattr(scratch.contact, field))


@pytest.mark.parametrize('kind', ['carton', 'bottle', 'mug', 'triangular_prism'])
def test_refinement_reuse_preserves_residuals_and_collision_constraints(scene, monkeypatch, kind):
    from types import SimpleNamespace
    from controller import finger_pads
    from controller.grasp_contacts import GraspContacts
    from environment.model import ARM_NAMES, HAND_NAMES, native_position_bounds
    from environment.config import load_yaml
    from environment.scene import Scene

    if scene.geometry.kind != kind:
        config = load_yaml('configs/environment.yaml')
        config['objects']['types'] = [kind]
        scene = Scene(config)

    probe = GraspContacts(scene, 8, .001)
    reference = mujoco.MjData(scene.model)
    opening, closing = native_hand_targets(scene)
    initial = scene.data.qpos[scene.joint_q].copy()
    initial[7:] = opening
    points, normals = np.zeros((3, 3)), np.eye(3)
    quality = dict(contact_points=points, contact_normals=normals,
                   contact_fractions=np.zeros(7), touch_target=opening)
    settings = dict(position_tolerance=.001, orientation_tolerance=.1,
                    posture_cost=.01, iterations=10,
                    solver_recovery=dict(ftol=1e-6, maxiter=10))
    pose = scene.pose('carton')
    target_points = points @ pose[:3, :3].T + pose[:3, 3]
    target_normals = -normals @ pose[:3, :3].T
    moving = sorted(probe.moving)
    lower, upper = native_position_bounds(scene.model, ARM_NAMES + HAND_NAMES)
    samples = np.random.default_rng(28).uniform(lower, upper, (12, len(initial)))

    def expected(joints):
        reference.qpos[:] = scene.data.qpos
        reference.qpos[scene.joint_q] = joints
        mujoco.mj_fwdPosition(scene.model, reference)
        rows = []
        for finger in range(3):
            point, normal = probe.pads.world(reference, finger)
            rows.append((point-target_points[finger]) @ target_normals[finger] / .001)
            rows.extend((normal-target_normals[finger]) / .1)
            rows.extend(np.sqrt(.01)*(point-target_points[finger]) / .001)
        clearance = np.array([min([0.] + [contact.dist for contact in reference.contact
                              if geom in (contact.geom1, contact.geom2)]) for geom in moving]) / .001
        rows.extend(-clearance)
        rows.extend(np.sqrt(.01)*(joints-initial))
        return np.asarray(rows), clearance

    def least_squares(residual, start, **kwargs):
        for joints in samples:
            previous = residual(joints)
            np.testing.assert_array_equal(previous, expected(joints)[0])
            if 'jac' in kwargs:
                derivative = kwargs['jac'](joints)
                numerical = np.empty_like(derivative)
                for joint in range(len(joints)):
                    shifted = joints.copy()
                    step = np.sqrt(np.finfo(float).eps)*max(1., abs(joints[joint]))
                    if joints[joint]+step > upper[joint]:
                        step = -step
                    shifted[joint] += step
                    numerical[:, joint] = (expected(shifted)[0]-previous)/step
                np.testing.assert_allclose(derivative, numerical, atol=1e-3, rtol=1e-5)
                np.testing.assert_array_equal(derivative[21:21+len(moving)],
                                              numerical[21:21+len(moving)])
            residual(initial)
            np.testing.assert_array_equal(previous, expected(joints)[0])
        return SimpleNamespace(x=start)

    def minimize(objective, start, constraints, **kwargs):
        for joints in samples:
            residual, clearance = expected(joints)
            assert objective(joints) == .5*np.sum(residual**2)
            np.testing.assert_array_equal(constraints[0]['fun'](joints), clearance)
        return SimpleNamespace(x=start, success=False)

    monkeypatch.setattr(finger_pads, 'least_squares', least_squares)
    monkeypatch.setattr(finger_pads, 'minimize', minimize)
    monkeypatch.setattr(finger_pads, 'opening_posture', lambda *args: None)
    refined, _, _ = finger_pads.refine_pad_pose(
        probe, scene.data.qpos.copy(), quality, opening, closing, settings)
    np.testing.assert_array_equal(refined[scene.joint_q], initial)


@pytest.mark.parametrize('level,budget', [(1, 25), (2, 50), (3, 75), (4, 100), (5, 200)])
def test_refinement_levels_scale_only_optimizer_budgets(scene, monkeypatch, level, budget):
    from copy import deepcopy
    from types import SimpleNamespace
    from controller import finger_pads
    from controller.grasp_contacts import GraspContacts
    from environment.config import load_yaml

    settings = {**load_yaml('configs/controller.yaml')['ik'], 'refinement_level': level}
    original = deepcopy(settings)
    opening, closing = native_hand_targets(scene)
    probe = GraspContacts(scene, 8, .001)
    quality = dict(contact_points=np.zeros((3, 3)), contact_normals=np.eye(3),
                   contact_fractions=np.zeros(7), touch_target=opening)
    calls = []

    def least_squares(function, start, **kwargs):
        calls.append('least_squares')
        assert kwargs['max_nfev'] == budget
        assert kwargs['ftol'] == kwargs['xtol'] == kwargs['gtol'] == original['solver_recovery']['ftol']
        return SimpleNamespace(x=start)

    def minimize(function, start, **kwargs):
        calls.append('minimize')
        assert kwargs['options'] == {**original['solver_recovery'], 'maxiter': budget}
        assert kwargs['constraints'][0]['type'] == 'ineq'
        return SimpleNamespace(x=start, success=False)

    monkeypatch.setattr(finger_pads, 'least_squares', least_squares)
    monkeypatch.setattr(finger_pads, 'minimize', minimize)
    monkeypatch.setattr(finger_pads, 'opening_posture', lambda *args: None)
    finger_pads.refine_pad_pose(probe, scene.data.qpos.copy(), quality, opening, closing, settings)
    assert calls == ['least_squares', 'minimize']
    assert settings == original


@pytest.mark.parametrize('level', [0, 6, -1, True, 2.5, '4', None])
def test_invalid_refinement_level_is_rejected_before_planning(level):
    from controller.pipeline import prepare_controller
    from environment.config import load_yaml
    config = load_yaml('configs/controller.yaml')
    config['grasp']['refinement_level'] = level
    with pytest.raises(ValueError, match='refinement_level'):
        prepare_controller(None, config)


@pytest.mark.parametrize('level,budget', [(1, 25), (2, 50), (3, 75), (4, 100), (5, 200), (None, 100)])
def test_opposed_fit_levels_preserve_seeds_bounds_and_tolerances(scene, monkeypatch, level, budget):
    from copy import deepcopy
    from types import SimpleNamespace
    from controller import finger_pads
    from environment.model import HAND_NAMES, native_position_bounds

    settings = load_yaml('configs/controller.yaml')['ik']
    if level is not None:
        settings['refinement_level'] = level
    original = deepcopy(settings)
    opening, closing = native_hand_targets(scene)
    initials = [opening, (opening+closing)/2]
    lower, upper = native_position_bounds(scene.model, HAND_NAMES)
    calls = []

    def least_squares(function, start, **kwargs):
        np.testing.assert_array_equal(start, np.clip(initials[len(calls)], lower, upper))
        np.testing.assert_array_equal(kwargs['bounds'], (lower, upper))
        assert kwargs['max_nfev'] == budget
        assert kwargs['ftol'] == kwargs['xtol'] == kwargs['gtol'] == original['solver_recovery']['ftol']
        calls.append(start.copy())
        return SimpleNamespace(x=start)

    monkeypatch.setattr(finger_pads, 'least_squares', least_squares)
    finger_pads.fit_opposed_pads(scene, .08, initials, settings)
    assert len(calls) == len(initials)
    assert settings == original


def test_opposed_fit_receives_configured_level_without_changing_ik(scene, monkeypatch):
    from copy import deepcopy
    from controller import grasp

    config = load_yaml('configs/controller.yaml')
    config['grasp']['refinement_level'] = 2
    original = deepcopy(config)
    received = []
    monkeypatch.setattr(grasp, 'fit_opposed_pads',
                        lambda scene, width, initials, settings: received.append(settings) or [])
    monkeypatch.setattr(grasp, 'opposed_pad_candidates', lambda *args: iter(()))
    candidate = {'pad_fit': (.08, [], [], [(0.,), (1.,)])}
    cache = {}
    list(grasp.materialize_candidate(scene, candidate, config, cache))
    list(grasp.materialize_candidate(scene, candidate, config, cache))
    assert len(received) == 1
    assert received[0] == {**original['ik'], 'refinement_level': 2}
    assert config == original
