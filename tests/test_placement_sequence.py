"""Placement/release contracts use geometry and existing task criteria only."""

from copy import deepcopy
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller.release import ReleaseSequence
from environment.config import load_yaml
from environment.scene import Scene, placement_ready


@pytest.fixture
def scene():
    return Scene(load_yaml('configs/environment.yaml'))


def placement_pose(scene):
    pose = scene.pose('container')
    pose[2, 3] += scene.parameters['wall_thickness']+scene.geometry.size[2]/2
    return pose


def test_readiness_does_not_circularly_require_the_object_already_released(scene):
    metrics = dict(inside=True, supported=True, released=False, tilt_degrees=0., linear_speed=0., angular_speed=0.)
    assert placement_ready(metrics, scene.config['evaluation'])
    for key in ('inside', 'supported'):
        assert not placement_ready({**metrics, key: False}, scene.config['evaluation'])
    for key, criterion in (('tilt_degrees', 'upright_degrees'), ('linear_speed', 'linear_speed'), ('angular_speed', 'angular_speed')):
        assert not placement_ready({**metrics, key: np.nextafter(scene.config['evaluation'][criterion], np.inf)}, scene.config['evaluation'])


def test_measurement_rejects_overhang_held_motion_and_downward_support(scene):
    scene.data.qvel[:] = 0.
    mujoco.mj_forward(scene.model, scene.data)
    state = scene.observe()
    state['carton'] = placement_pose(scene)
    state['forces'] = {'container_floor': 1.}
    state['support_force'] = 1.
    state['relations']['grasp'] = False
    assert scene.metrics(state)['placed']
    invalid = deepcopy(state)
    invalid['support_force'] = -1.
    assert not scene.metrics(invalid)['placed']
    invalid = deepcopy(state)
    invalid['relations']['grasp'] = True
    assert not scene.metrics(invalid)['released']
    invalid = deepcopy(state)
    invalid['carton'][0, 3] += scene.parameters['container_size'][0]/2
    assert not scene.metrics(invalid)['inside']
    scene.data.qvel[scene.model.joint('carton_free').dofadr[0]] = 1.
    mujoco.mj_forward(scene.model, scene.data)
    assert not scene.metrics(state)['placed']


def test_containment_and_upright_are_in_container_coordinates(scene):
    state = scene.observe()
    state['carton'] = placement_pose(scene)
    expected = scene.metrics(state)
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler('xyz', [.2, -.3, .7]).as_matrix()
    transform[:3, 3] = [.8, -.5, .2]
    for key in ('carton', 'container'):
        state[key] = transform @ state[key]
    actual = scene.metrics(state)
    assert actual['inside'] == expected['inside']
    assert actual['tilt_degrees'] == pytest.approx(expected['tilt_degrees'], abs=2e-6)


def coordinator(scene):
    from controller.grasp import native_hand_targets
    settings = load_yaml('configs/controller.yaml')
    opening, closing = native_hand_targets(scene)
    return ReleaseSequence(scene, dict(opening=opening, closing=closing), settings['ik'],
        settings['release']['opening_resolution_rad'], .5, 1., 0.)


def test_opening_uses_solved_joints_without_changing_live_state(scene, monkeypatch):
    sequence = coordinator(scene)
    expected = sequence.motion.start
    before = scene.data.qpos.copy()
    solver = Mock(return_value=before)
    monkeypatch.setattr(sequence.motion, 'solve', solver)
    _, target = sequence.step()
    np.testing.assert_allclose(target, expected)
    assert sequence.phase == 'opening'
    np.testing.assert_array_equal(scene.data.qpos, before)


def test_selected_phase_delay_opens_before_withdrawal_without_new_offsets(scene, monkeypatch):
    import controller.release as release
    motions = []
    targets, postures = [], []

    class Motion:
        def __init__(self, *args):
            self.start = scene.pose('grasp')
            self.initial_q = scene.data.qpos.copy()
            motions.append(self)

        def progress(self, fraction):
            return np.clip(fraction, 0., 1.)

        @property
        def trajectory(self):
            return self

        def sample(self, fraction):
            target = self.start.copy()
            target[2, 3] += fraction
            return target

        def posture(self, fraction):
            return self.initial_q.copy()+np.clip(fraction, 0., 1.)

        def solve(self, target, posture):
            targets.append(target.copy())
            postures.append(posture.copy())
            return posture

        def step(self, fraction):
            return self.initial_q, self.start

    monkeypatch.setattr(release, 'ReleaseMotion', Motion)
    sequence = coordinator(scene)
    sequence.step()
    assert sequence.phase == 'opening'
    scene.data.time += sequence.duration/2
    sequence.step()
    assert sequence.phase == 'opening'
    np.testing.assert_array_equal(targets[-1], motions[0].start)
    np.testing.assert_allclose(postures[-1], motions[0].initial_q+.5)
    scene.data.time += sequence.duration
    sequence.step()
    assert sequence.phase == 'withdrawal'
    assert len(motions) == 1  # No discontinuous reinitialization between phases.
    assert targets[-1][2, 3] == pytest.approx(motions[0].start[2, 3]+.5)


def test_zero_delay_retains_the_original_coupled_release(scene):
    from controller.release import ReleaseMotion
    from controller.grasp import native_hand_targets
    settings = load_yaml('configs/controller.yaml')
    opening, closing = native_hand_targets(scene)
    grasp = dict(opening=opening, closing=closing)
    ordinary = ReleaseMotion(scene, grasp, settings['ik'], .02)
    sequence = ReleaseSequence(scene, grasp, settings['ik'], .02, .5, 0., .25)
    expected, target = ordinary.step(.5)
    actual, sampled = sequence.step()
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(sampled, target, atol=1e-12)
