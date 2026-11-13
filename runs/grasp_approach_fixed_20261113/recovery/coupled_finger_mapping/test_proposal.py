"""Proposal selection, native-bound postures and nominal approach contracts."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch

from controller.grasp_network import rotation
from rl.observations import pose_features
from . import proposal
from .proposal import ProposalAdapter, ProposalSource, apply_approach, edit_proposals, finger_correction_bounds, split_action


def pose(position, angles=(0., 0., 0.)):
    value = np.eye(4)
    value[:3, :3] = Rotation.from_rotvec(angles).as_matrix()
    value[:3, 3] = position
    return value


def decode(value):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation(value[3:9]), value[:3]
    return result


@pytest.fixture
def values():
    result = np.zeros((4, 39))
    for index, row in enumerate(result):
        row[:9] = pose_features(pose([.01 * index, -.03, .05], [.1, .03 * index, -.2]))
        row[9:16] = np.linspace(-.1, .3, 7)
        row[16:23] = np.linspace(-.4, .1, 7)
        row[23:30] = row[9:16] + .15
        row[30:] = pose_features(pose([.04, .02 * index, .06], [-.2, .1, .03]))
    return result


def test_zero_edit_and_priority_keep_all_values_exact(values):
    original = values.copy()
    for mode in range(4):
        corrected, order = edit_proposals(values, np.r_[mode, np.zeros(19)], np.ones(3), -np.ones(7), np.ones(7))
        assert order == [mode, *[index for index in range(4) if index != mode]]
        np.testing.assert_array_equal(corrected, original[order])
    np.testing.assert_array_equal(values, original)


def test_only_selected_mode_changes_and_destination_object_goal_is_preserved(values):
    action = np.r_[2., np.zeros(19)]
    action[1:7] = [.2, -.1, .15, .03, -.04, .02]
    corrected, order = edit_proposals(values, action, np.array([.1, .08, .12]), -np.ones(7), np.ones(7))
    np.testing.assert_array_equal(corrected[1:], values[order[1:]])
    old_goal = decode(values[2, 30:]) @ np.linalg.inv(decode(values[2, :9]))
    new_goal = decode(corrected[0, 30:]) @ np.linalg.inv(decode(corrected[0, :9]))
    np.testing.assert_allclose(new_goal, old_goal, atol=1e-14, rtol=0.)


def test_touch_and_closing_share_one_feasible_offset_and_opening_stays_exact(values):
    lower, upper = -np.ones(7), np.ones(7)
    values[1, 9:16] = [.9, -.9, 1., -1., .1, .3, .4]
    values[1, 23:30] = [.95, -.8, 1., -1., -.2, .5, .2]
    action = np.r_[1., np.zeros(12), np.array([1., -1., 1., -1., 1., -1., 1.])]
    corrected, _ = edit_proposals(values, action, np.ones(3), lower, upper)
    row = corrected[0]
    touch_delta = row[9:16] - values[1, 9:16]
    closing_delta = row[23:30] - values[1, 23:30]
    np.testing.assert_allclose(touch_delta, closing_delta, atol=1e-15, rtol=0.)
    np.testing.assert_array_equal(row[16:23], values[1, 16:23])
    assert np.all(row[9:16] >= lower) and np.all(row[9:16] <= upper)
    assert np.all(row[23:30] >= lower) and np.all(row[23:30] <= upper)
    assert touch_delta[0] == pytest.approx(.05)
    assert touch_delta[2] == touch_delta[3] == 0.


def test_finger_authority_does_not_include_the_opening_endpoint(values):
    values[0, 16:23] = -1.
    values[0, 9:16], values[0, 23:30] = .4, 1.
    low, high = finger_correction_bounds(values[0], -np.ones(7), np.ones(7))
    np.testing.assert_allclose(low, -1.4)
    np.testing.assert_allclose(high, 0.)
    assert np.all(high - low > 0.)


def test_finger_only_edit_preserves_raw_wrist_and_placement_predictions(values):
    action = np.r_[0., np.zeros(12), np.full(7, .02)]
    corrected, _ = edit_proposals(values, action, np.ones(3), -np.ones(7), np.ones(7))
    np.testing.assert_array_equal(corrected[0, :9], values[0, :9])
    np.testing.assert_array_equal(corrected[0, 30:], values[0, 30:])


def test_invalid_selected_rotation_reaches_native_fallback(values):
    values[1, 3:9] = 0.
    action = np.r_[1., np.ones(6), np.zeros(13)]
    corrected, order = edit_proposals(values, action, np.ones(3), -np.ones(7), np.ones(7))
    np.testing.assert_array_equal(corrected[0], values[1])
    np.testing.assert_array_equal(corrected[1:], values[order[1:]])


@pytest.mark.parametrize('mode', [-1., 4., 1.5, np.nan])
def test_invalid_modes_are_rejected(mode):
    with pytest.raises(ValueError):
        split_action(np.r_[mode, np.zeros(19)])


def test_raw_action_is_preserved_while_execution_residual_is_clipped():
    raw = np.r_[3., np.full(19, 2.)]
    mode, delta = split_action(raw)
    assert mode == 3
    np.testing.assert_array_equal(delta, np.ones(19))
    np.testing.assert_array_equal(raw[1:], np.full(19, 2.))


def test_approach_edits_are_in_object_coordinates():
    obj = pose([.2, -.1, .9], [.1, -.2, np.pi / 2])
    local = pose([.04, -.05, .1], [.2, .1, -.1])
    candidate = dict(pregrasp=obj @ local)
    scene = SimpleNamespace(pose=lambda name: obj, geometry=SimpleNamespace(size=np.array([.1, .08, .12])))
    delta = np.zeros(19)
    delta[6:12] = [.2, -.1, .3, .05, -.08, .1]
    apply_approach(candidate, delta, scene)
    expected = local.copy()
    expected[:3, 3] += delta[6:9] * scene.geometry.size
    expected[:3, :3] = Rotation.from_rotvec(delta[9:12] * np.pi).as_matrix() @ local[:3, :3]
    np.testing.assert_allclose(candidate['pregrasp'], obj @ expected, atol=1e-14, rtol=0.)


def test_zero_approach_requires_no_scene_access():
    candidate = dict(pregrasp=np.eye(4))
    apply_approach(candidate, np.zeros(19), None)
    np.testing.assert_array_equal(candidate['pregrasp'], np.eye(4))


def fake_generator(values):
    class Model:
        proposals, output_size = 4, 39
        mean, scale = torch.zeros(39), torch.ones(39)
        def condition(self, points, context):
            return torch.arange(152, dtype=torch.float32)[None]
        def mode_probabilities(self, condition):
            return torch.tensor([[2., 0., 3., 1.]])
        def generate(self, points, context, count):
            self.condition(points, context)
            return values.copy()
    return Model()


def fake_scene():
    return SimpleNamespace(pose=lambda name: np.eye(4), geometry=SimpleNamespace(size=np.ones(3)),
        model=SimpleNamespace(geom=lambda name: SimpleNamespace(id=0), geom_size=np.array([[.5, .5, .05]])),
        data=SimpleNamespace(geom_xpos=np.array([[0., 0., .5]])))


@pytest.mark.parametrize('skip_selected', [False, True])
def test_adapter_orders_modes_and_reports_requested_and_executed_identity(monkeypatch, values, skip_selected):
    scene = fake_scene()
    model = fake_generator(values)
    hints = np.arange(12, dtype=np.float32).reshape(4, 3)
    monkeypatch.setattr(proposal, 'native_position_bounds', lambda *args: (-np.ones(7), np.ones(7)))
    monkeypatch.setattr(proposal, 'NominalApproaches', lambda *args: SimpleNamespace(features=lambda *args: hints))
    seen = []
    def generated(scene, config, model, point_count, use_placement):
        seen.append(model.generate(np.zeros((128, 6)), np.zeros(24), 4))
        candidates = [dict(neural_proposal=index, pregrasp=pose([0., 0., .2]))
                      for index in range(int(skip_selected), 4)]
        return dict(candidates[0], alternatives=candidates[1:])
    monkeypatch.setattr(proposal, 'ORIGINAL_GENERATE', generated)
    action = np.r_[2., np.zeros(19)]
    action[7] = .1
    adapter = ProposalAdapter(ProposalSource(action=action))
    result = adapter.generated(scene, {'release': {'opening_resolution_rad': .05}}, model)
    order = [2, 0, 1, 3]
    np.testing.assert_array_equal(seen[0], values[order])
    assert adapter.record['observation'].shape == (328,)
    np.testing.assert_array_equal(adapter.record['observation'][308:320], hints.ravel())
    np.testing.assert_array_equal(adapter.record['observation'][-4:], [3., 2., 1., 0.])
    assert result['requested_proposal_mode'] == 2
    assert result['proposal_mode'] == (0 if skip_selected else 2)
    assert result['proposal_edited'] is not skip_selected
    assert result['generator_mode_id'] == (2 if skip_selected else 3)
    for candidate in [result, *result['alternatives']]:
        assert candidate['pregrasp'][0, 3] == (.1 if candidate['proposal_edited'] else 0.)


def test_source_uses_private_randomness_and_retains_raw_sample():
    class Head:
        def sample(self, observation, deterministic, generator):
            return dict(observation=observation.copy(), action=np.r_[1., torch.randn(19, generator=generator).numpy()],
                        log_prob=-1., value=.2)
    first, second = ProposalSource(Head(), seed=43), ProposalSource(Head(), seed=43)
    state = torch.get_rng_state().clone()
    a, b = first.sample(np.zeros(328)), second.sample(np.zeros(328))
    np.testing.assert_array_equal(a['action'], b['action'])
    torch.testing.assert_close(torch.get_rng_state(), state, rtol=0., atol=0.)
    assert a['requested_mode'] == 1 and a['version'] == 0


def test_nominal_features_use_cached_local_opening_geometry(monkeypatch, values):
    obj = pose([.2, -.1, .8], [0., 0., np.pi / 2])
    container = pose([.3, -.1, .8])
    scene = SimpleNamespace(pose=lambda name: obj if name == 'carton' else container,
        geometry=SimpleNamespace(size=np.array([.1, .08, .12]), vertices=np.array([[-.05, -.04, -.06], [.05, .04, .06]])),
        parameters=dict(wall_thickness=.005, container_size=[.2, .2, .1]))
    nominal = object.__new__(proposal.NominalApproaches)
    nominal.scene = scene
    calls = []
    def sweep(touch, opening):
        calls.append((touch.copy(), opening.copy()))
        return [np.array([[0., 0., -.05], [0., 0., .05]])]
    nominal.local_sweep = sweep
    result = nominal.features(values, -np.ones(7), np.ones(7))
    assert result.shape == (4, 3)
    assert np.isfinite(result).all() and len(calls) == 4
    np.testing.assert_allclose(result[:, :2], 0., atol=1e-14)


def test_local_opening_sweep_is_cached_without_mutating_live_qpos(monkeypatch):
    scene = SimpleNamespace(model=SimpleNamespace(site=lambda name: SimpleNamespace(id=0)),
        data=SimpleNamespace(qpos=np.arange(14, dtype=float)), hand_q=np.arange(7, 14))
    original = scene.data.qpos.copy()
    calls = []
    monkeypatch.setattr(proposal.mujoco, 'MjData', lambda model: SimpleNamespace(qpos=np.zeros(14)))
    monkeypatch.setattr(proposal.mujoco, 'mj_kinematics', lambda model, data: calls.append(data.qpos.copy()))
    monkeypatch.setattr(proposal, 'hand_vertices',
        lambda model, data, site, include_primitives: {'pad': np.array([[0., 0., data.qpos[7]]])})
    nominal = proposal.NominalApproaches(scene, resolution=.5)
    first = nominal.local_sweep(np.zeros(7), np.ones(7))
    second = nominal.local_sweep(np.zeros(7), np.ones(7))
    assert first is second and len(calls) == 3
    np.testing.assert_array_equal(scene.data.qpos, original)
