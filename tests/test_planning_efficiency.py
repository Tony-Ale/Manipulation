"""Optimizations retain the scalar collision oracle and the finite search bank."""
from types import SimpleNamespace

import mink
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller.collisions import collision_limit, robot_collision_groups
from controller.ik import InverseKinematics
from environment.config import load_yaml
from environment.scene import Scene


@pytest.mark.parametrize('cutoff', [np.inf, .05])
def test_batched_contact_jacobians_match_scalar_native_oracle(cutoff):
    scene = Scene(load_yaml('configs/environment.yaml'))
    limit = collision_limit(scene.model, robot_collision_groups(scene.model))
    limit.collision_detection_distance = cutoff
    configuration = mink.Configuration(scene.model, q=scene.data.qpos)
    rng = np.random.default_rng(19)
    for _ in range(5):
        q = scene.data.qpos.copy()
        q[scene.joint_q] += rng.uniform(-.1, .1, len(scene.joint_q))
        configuration.update(q)
        expected = mink.CollisionAvoidanceLimit.compute_qp_inequalities(limit, configuration, 1.)
        actual = limit.compute_qp_inequalities(configuration, .01)
        np.testing.assert_allclose(actual.G, expected.G, atol=2e-14, rtol=2e-14)
        np.testing.assert_array_equal(actual.h, expected.h)


@pytest.mark.parametrize('offset', [.001, .05])
def test_deferred_angle_preserves_pose_fit_and_stopping(offset):
    scene = Scene(load_yaml('configs/environment.yaml'))
    settings = load_yaml('configs/controller.yaml')['ik']
    target = scene.pose('grasp'); target[2, 3] += offset
    seed = scene.data.qpos.copy()
    original = InverseKinematics(scene, settings)
    original.configuration.update(seed)
    original.posture.set_target(seed)
    for _ in range(settings['iterations']):
        expected_q = original.step(target)
        data = original.configuration.data
        position = float(np.linalg.norm(target[:3, 3]-data.site_xpos[original.site]))
        angle = float(Rotation.from_matrix(target[:3, :3].T @
            data.site_xmat[original.site].reshape(3, 3)).magnitude())
        if position <= settings['position_tolerance'] and angle <= settings['orientation_tolerance']:
            break
    actual_q, report = InverseKinematics(scene, settings).fit(seed, target)
    np.testing.assert_array_equal(actual_q, expected_q)
    assert report['position'] == position
    assert report['angle'] == angle


def test_reserve_batches_reuse_proposals_and_width_fits(monkeypatch):
    import controller.grasp as grasp
    from outputs.acquisition_planning_recovery_20261031 import reserve_search as search
    generated, fitted, attempted, pose_fits = [], [], [], []
    proposals = list(range(6))
    scene = SimpleNamespace(data=SimpleNamespace(time=0., **{
        k: np.zeros(1) for k in ('qpos', 'qvel', 'ctrl', 'qacc_warmstart')}))
    config = {'grasp': {'candidate_count': 2}}

    class Solver:
        def __init__(self, *args):
            self.configuration = SimpleNamespace(update=lambda q: None)
            self.posture = SimpleNamespace(set_target=lambda q: None)
            self.frame = SimpleNamespace(transform_target_to_world=np.eye(4), set_target=lambda p: None)

        def fit(self, seed, target):
            pose_fits.append(True)
            return seed.copy(), {'converged': True}

    def sample(*args):
        generated.append(True)
        yield from proposals

    def materialize(scene, candidate, config, fits):
        if 'width' not in fits:
            fitted.append(True); fits['width'] = True
        return iter([candidate])

    def native(scene, config, **kwargs):
        bank = grasp.geometric_shortlist(scene, grasp.sample_grasp_candidates(scene, config), config)
        attempted.append(list(bank))
        for candidate in bank:
            list(grasp.materialize_candidate(scene, candidate, config, {}))
            solver = grasp.InverseKinematics(scene, {})
            q, error = solver.fit(np.zeros(1), np.eye(4))
            q[:] = 99.  # A caller must not mutate the cached result.
            again, _ = solver.fit(np.zeros(1), np.eye(4))
            np.testing.assert_array_equal(again, np.zeros(1))
        if len(attempted) % 3:
            raise ValueError('No native-feasible open grasp proposal found')
        return SimpleNamespace(plan=SimpleNamespace(grasp={
            'constraints_satisfied': True, 'alternatives': []}))

    monkeypatch.setattr(grasp, 'sample_grasp_candidates', sample)
    monkeypatch.setattr(search, 'SHORTLIST', lambda s, bank, c: list(bank)[:c['grasp']['candidate_count']])
    monkeypatch.setattr(search, 'MATERIALIZE', materialize)
    monkeypatch.setattr(search, 'IK', Solver)
    monkeypatch.setattr(search, 'NativeController', native)
    result = search.controller(scene, config)
    assert attempted == [[0, 1], [2, 3], [4, 5]]
    assert len(generated) == len(fitted) == len(pose_fits) == 1
    assert result.search_recovery['used']
    search.controller(scene, config)
    assert len(generated) == len(fitted) == len(pose_fits) == 2  # No cross-reset cache.
