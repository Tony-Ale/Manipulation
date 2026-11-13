"""Native geometry, isolated contact probes and contact-aware grasp selection."""

from copy import deepcopy
import json

import mujoco
import numpy as np
import pytest

from controller.grasp import (hand_vertices, native_hand_targets, sample_hand_geometry,
                              select_grasp)
from controller.grasp_contacts import GraspContacts
from environment.config import load_yaml
from environment.model import HAND_NAMES
from environment.scene import Scene


@pytest.fixture(scope="module")
def scene():
    return Scene(load_yaml("configs/environment.yaml"))


def test_posture_samples_use_complete_geometry_and_native_ranges(scene):
    settings = load_yaml("configs/controller.yaml")["grasp"]
    ranges = np.array([scene.model.joint(name).range for name in HAND_NAMES])
    before = scene.data.qpos.copy()
    for angle in np.linspace(*ranges[0], settings["thumb_samples"]):
        shapes, opening, closing = sample_hand_geometry(scene, settings, angle)
        assert opening[0] == closing[0] == angle
        assert np.all(opening >= ranges[:, 0]) and np.all(opening <= ranges[:, 1])
        assert np.all(closing >= ranges[:, 0]) and np.all(closing <= ranges[:, 1])
        data = mujoco.MjData(scene.model)
        data.qpos[:] = scene.data.qpos
        data.qpos[scene.hand_q] = opening
        mujoco.mj_forward(scene.model, data)
        vertices = hand_vertices(scene.model, data, scene.model.site("grasp").id,
                                 include_primitives=True)
        assert "right_hand_thumb_1_link_geom_1" in vertices
        np.testing.assert_array_equal(shapes[0][4], np.vstack(list(vertices.values())))
    np.testing.assert_array_equal(scene.data.qpos, before)


def test_probe_keeps_live_state_and_reports_missing_contacts_without_infinity(scene):
    settings = load_yaml("configs/controller.yaml")["grasp"]
    probe = GraspContacts(scene, settings["closure_samples"], settings["contact_fraction_tolerance"])
    state = scene.data.qpos.copy(), scene.data.qvel.copy(), scene.data.ctrl.copy(), scene.data.time
    opening, closing = native_hand_targets(scene)
    result = probe.evaluate(scene.data.qpos.copy(), opening, closing)
    assert result["missing_contacts"] == 3  # Standing hand is not touching the carton.
    assert not result["opposing_fingers"]
    assert result["centring"] is None
    json.dumps(result, allow_nan=False)
    np.testing.assert_array_equal(scene.data.qpos, state[0])
    np.testing.assert_array_equal(scene.data.qvel, state[1])
    np.testing.assert_array_equal(scene.data.ctrl, state[2])
    assert scene.data.time == state[3]


def test_contact_probe_includes_native_thumb_box(scene):
    probe = GraspContacts(scene, 11, 1e-6)
    thumb = next(geoms for name, _, geoms in probe.fingers if name == "thumb")
    assert scene.model.geom("right_hand_thumb_1_link_geom_1").id in thumb
    assert all(scene.model.geom_contype[g] or scene.model.geom_conaffinity[g]
               for _, _, geoms in probe.fingers for g in geoms)


def test_first_contact_is_root_not_a_runtime_close_target(scene, monkeypatch):
    probe = GraspContacts(scene, 11, 1e-8)
    opening, closing = native_hand_targets(scene)
    probe.data.qpos[:] = scene.data.qpos
    probe.data.qpos[scene.hand_q] = opening
    probe.sweep_penetration = 0.
    joints = slice(3, 5)
    original_closing = closing.copy()

    def nearest(geoms):
        fraction = ((probe.data.qpos[scene.hand_q[3]] - opening[3])
                    / (closing[3] - opening[3]))
        return .37 - fraction, np.zeros(3), 0

    monkeypatch.setattr(probe, "nearest", nearest)
    monkeypatch.setattr(probe, "unwanted_penetration", lambda **kwargs: 0.)
    assert probe.first_contact(opening, closing, joints, [0]) is not None
    expected = opening[joints] + .37 * (closing[joints] - opening[joints])
    np.testing.assert_allclose(probe.data.qpos[scene.hand_q[joints]], expected, atol=1e-8)
    np.testing.assert_array_equal(closing, original_closing)


def candidate(scene, quality):
    opening, closing = native_hand_targets(scene)
    return {"pose": scene.pose("grasp"), "pregrasp": scene.pose("grasp"),
            "width": .08, "opening": opening, "closing": closing, "quality": quality}


def mock_selection(scene, monkeypatch):
    import controller.grasp as grasp

    class Solver:
        def __init__(self, *args):
            pass

        def fit(self, seed, target):
            return scene.data.qpos.copy(), {"converged": True, "position": 0., "angle": 0.}

    monkeypatch.setattr(grasp, "InverseKinematics", Solver)
    quality = {"missing_contacts": 0, "opposing_fingers": True,
               'contact_fractions': [.5]*7, 'touch_target': scene.data.qpos[scene.hand_q].tolist(),
               'pad_contacts': [dict(angle=0., interior_metres=.01, front_surface=True)]*3,
               "opening_penetration_m": 0., "obstacle_penetration_m": 0.,
               "opposition": .8, "centring": .2, "underside_contacts": 0, "below_com_contacts": 0}
    return quality


@pytest.mark.parametrize('change', [dict(angle=np.pi/4), dict(front_surface=False), dict(interior_metres=0.)])
def test_inner_pad_constraint_excludes_edge_side_and_rolled_contact(change):
    from controller.grasp import pad_contacts_valid
    settings = load_yaml('configs/controller.yaml')['ik']
    contact = dict(angle=0., interior_metres=.01, front_surface=True)
    assert pad_contacts_valid({'pad_contacts': [contact]*3}, settings)
    assert not pad_contacts_valid({'pad_contacts': [contact, contact, {**contact, **change}]}, settings)


def test_selection_prefers_contact_alignment_over_input_order(scene, monkeypatch):
    quality = mock_selection(scene, monkeypatch)
    proposals = [candidate(scene, {**quality, 'opposition': .2}), candidate(scene, quality)]
    proposals[1]['pose'] = proposals[1]['pose'].copy()
    proposals[1]['pose'][0,3] += .001
    results = iter(c['quality'] for c in proposals)
    monkeypatch.setattr(GraspContacts, 'evaluate', lambda *args: next(results))
    selected, _ = select_grasp(scene, proposals, load_yaml('configs/controller.yaml'))
    assert selected['contact_quality']['opposition'] == .8


@pytest.mark.parametrize('field', ['opening_penetration_m'])
def test_native_collision_is_still_rejected(scene, monkeypatch, field):
    quality = mock_selection(scene, monkeypatch)
    monkeypatch.setattr(GraspContacts, 'evaluate', lambda *args: {**quality, field: .001})
    with pytest.raises(ValueError, match='No native-feasible'):
        select_grasp(scene, [candidate(scene, quality)], load_yaml('configs/controller.yaml'))


def test_missing_finger_is_an_improvable_proposal_not_a_planning_failure(scene, monkeypatch):
    quality = mock_selection(scene, monkeypatch)
    quality = {**quality, 'missing_contacts': 1, 'pad_contacts': [*quality['pad_contacts'][:2], None]}
    monkeypatch.setattr(GraspContacts, 'evaluate', lambda *args: quality)
    selected, _ = select_grasp(scene, [candidate(scene, quality)], load_yaml('configs/controller.yaml'))
    assert not selected['constraints_satisfied']
    assert selected['contact_quality']['missing_contacts'] == 1
    assert np.isfinite(selected['joints']).all()


def test_invalid_ik_cannot_become_an_approximate_proposal(scene, monkeypatch):
    quality = mock_selection(scene, monkeypatch)
    monkeypatch.setattr('controller.grasp.InverseKinematics.fit',
        lambda self, q, pose: (np.full_like(q, np.nan), dict(converged=False)))
    with pytest.raises(ValueError, match='No native-feasible'):
        select_grasp(scene, [candidate(scene, quality)], load_yaml('configs/controller.yaml'))


def test_shortlist_bounds_ik_work_before_fitting(scene, monkeypatch):
    import controller.grasp as grasp
    quality = mock_selection(scene, monkeypatch)
    monkeypatch.setattr(GraspContacts, 'evaluate', lambda *args: quality)
    calls = []
    def fit(self, q, pose):
        calls.append(pose.copy())
        return q, dict(converged=True)
    monkeypatch.setattr(grasp.InverseKinematics, 'fit', fit)
    config = load_yaml('configs/controller.yaml')
    config['grasp']['candidate_count'] = 2
    selected, _ = select_grasp(scene, [candidate(scene, quality) for _ in range(100)], config)
    assert len(calls) == 1  # Identical candidates are evaluated once.
    assert len(selected['alternatives']) == 0


@pytest.mark.parametrize("offset", [0., .5])
def test_cuboid_contact_opposition_and_centring_have_analytic_values(scene, monkeypatch, offset):
    probe = GraspContacts(scene, 11, 1e-6)
    half = np.asarray(scene.parameters["carton_size"]) / 2
    pose = scene.pose("carton")
    local = np.array([[-half[0], offset * half[1], 0.],
                      [half[0], offset * half[1], 0.],
                      [half[0], offset * half[1], 0.]])
    world = local @ pose[:3, :3].T + pose[:3, 3]
    points = iter(world)
    monkeypatch.setattr(probe, "first_contact", lambda *args: (next(points), 0, 0))
    monkeypatch.setattr(probe, "unwanted_penetration", lambda **kwargs: 0.)
    result = probe.evaluate(scene.data.qpos.copy(), *native_hand_targets(scene))
    assert result["opposition"] == pytest.approx(1.)
    assert result["centring"] == pytest.approx(offset)


@pytest.mark.parametrize("setting,value", [("thumb_samples", 1), ("thumb_samples", 2.5),
                                           ("contact_fraction_tolerance", 0.),
                                           ("contact_fraction_tolerance", float("nan"))])
def test_invalid_posture_search_settings_fail_before_planning(scene, setting, value):
    from controller.pipeline import prepare_controller
    config = deepcopy(load_yaml("configs/controller.yaml"))
    config["grasp"][setting] = value
    with pytest.raises(ValueError):
        prepare_controller(scene, config)


def test_valid_ik_endpoint_is_an_explicit_approximation_not_a_fabricated_fit(scene, monkeypatch):
    import controller.grasp as grasp
    quality = mock_selection(scene, monkeypatch)
    monkeypatch.setattr(GraspContacts, 'evaluate', lambda *args: quality)
    monkeypatch.setattr(grasp.InverseKinematics, 'fit', lambda self,q,pose:
        (q, dict(converged=False,position=.01,angle=.1)))
    selected, _ = select_grasp(scene,[candidate(scene,quality)],load_yaml('configs/controller.yaml'))
    assert not selected['constraints_satisfied']
    assert not selected['pose_fit']['converged']
    assert selected['pose_fit']['position'] == .01
    np.testing.assert_allclose(selected['pose'],scene.pose('grasp'),atol=1e-12)


def test_full_closure_interference_is_reported_for_ppo_correction(scene, monkeypatch):
    quality = mock_selection(scene, monkeypatch)
    quality = {**quality, 'missing_contacts': 1, 'obstacle_penetration_m': .001,
               'pad_contacts': [*quality['pad_contacts'][:2],None]}
    monkeypatch.setattr(GraspContacts, 'evaluate', lambda *args: quality)
    selected, _ = select_grasp(scene,[candidate(scene,quality)],load_yaml('configs/controller.yaml'))
    assert not selected['constraints_satisfied']
    assert selected['contact_quality']['obstacle_penetration_m'] == .001


def test_exact_wrist_fit_is_reused_across_distinct_finger_closures(scene,monkeypatch):
    import controller.grasp as grasp
    quality=mock_selection(scene,monkeypatch)
    monkeypatch.setattr(GraspContacts,'evaluate',lambda *args:quality)
    calls=[]
    def fit(self,q,pose):
        calls.append(pose.copy())
        return q.copy(),dict(converged=True,position=0.,angle=0.)
    monkeypatch.setattr(grasp.InverseKinematics,'fit',fit)
    first=candidate(scene,quality)
    second=candidate(scene,quality)
    second['closing']=second['closing'].copy();second['closing'][1]-=.001
    selected,_=select_grasp(scene,[first,second],load_yaml('configs/controller.yaml'))
    assert len(calls)==1 and len(selected['alternatives'])==1
