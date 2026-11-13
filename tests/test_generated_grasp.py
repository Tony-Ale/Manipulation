"""Neural proposal validation retains the native contact contract."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from controller.grasp_network import generated_grasp, generated_quality_valid
from environment.config import load_yaml
from environment.scene import Scene


def quality():
    return dict(opening_penetration_m=0., missing_contacts=0,
                touch_target=np.zeros(7), pad_contacts=[
                    dict(front_surface=True, angle=.1, interior_metres=.002)
                    for _ in range(3)])


@pytest.mark.parametrize('defect', ['penetration', 'missing', 'back', 'edge', 'angle'])
def test_planning_gate_rejects_the_same_native_defects(defect):
    value = quality()
    if defect == 'penetration': value['opening_penetration_m'] = 1e-6
    if defect == 'missing': value['missing_contacts'] = 1
    if defect == 'back': value['pad_contacts'][0]['front_surface'] = False
    if defect == 'edge': value['pad_contacts'][0]['interior_metres'] = 0.
    if defect == 'angle': value['pad_contacts'][0]['angle'] = np.pi/2
    assert not generated_quality_valid(value, dict(position_tolerance=.001))


def test_direct_generation_preserves_an_accepted_proposal(monkeypatch):
    import controller.grasp_network as module
    scene = Scene(load_yaml('configs/environment.yaml'))
    config = load_yaml('configs/controller.yaml')
    pose = scene.pose('grasp')
    local = np.linalg.inv(scene.pose('carton')) @ pose
    value = np.r_[local[:3, 3], local[:3, :2].T.flatten(), np.zeros(21)]
    from environment.model import HAND_NAMES, native_position_bounds
    low, high = native_position_bounds(scene.model, HAND_NAMES)
    value[9:16] = (low+high)/2
    model = SimpleNamespace(proposals=1, generate=lambda *args: value[None])
    result = quality()
    before = {name: getattr(scene.data, name).copy()
              for name in ('qpos', 'qvel', 'ctrl', 'qacc_warmstart')}
    monkeypatch.setattr(module, 'InverseKinematics', lambda *args: SimpleNamespace(
        fit=lambda q, target: (q.copy(), dict(converged=True))))
    monkeypatch.setattr(module, 'GraspContacts', lambda *args, **kwargs: SimpleNamespace(
        evaluate=lambda *args: deepcopy(result)))
    monkeypatch.setattr(module, 'clearance_pose', lambda *args: pose.copy())
    model.predict_placement = False
    direct = generated_grasp(scene, config, model)
    assert 'neural_refinement' not in direct
    np.testing.assert_array_equal(direct['joints'][scene.hand_q], value[9:16])
    np.testing.assert_array_equal(direct['contact_quality']['touch_target'], value[9:16])
    # The strict planner-fit flag is separate from the existing inference gate.
    assert not direct['constraints_satisfied']
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(scene.data, name), original)


@pytest.mark.parametrize('defect', ['nonfinite','grasp_rotation','placement_rotation','pregrasp'])
def test_unused_bad_mode_cannot_discard_the_valid_primary(monkeypatch, defect):
    import controller.grasp_network as module
    from rl.observations import pose_features
    scene = Scene(load_yaml('configs/environment.yaml'))
    config = load_yaml('configs/controller.yaml'); config['planning_checks'] = False
    local = np.linalg.inv(scene.pose('carton')) @ scene.pose('grasp')
    value = np.r_[pose_features(local), np.zeros(21), pose_features(np.eye(4))]
    other = value.copy(); other[9] = .01
    if defect == 'nonfinite': other[0] = np.nan
    if defect == 'grasp_rotation': other[3:9] = 0.
    if defect == 'placement_rotation': other[33:39] = 0.
    requested = []

    def generate(points, context, count):
        requested.append(count)
        return np.stack((value, other))

    def clearance(private, *args):
        if defect == 'pregrasp' and private.data.qpos[scene.hand_q[0]] > 0.:
            raise ValueError('Alternate cannot open safely')
        return scene.pose('grasp').copy()

    monkeypatch.setattr(module, 'GraspContacts', lambda *a, **k: pytest.fail('Quality checks remain off'))
    monkeypatch.setattr(module, 'InverseKinematics', lambda *a: SimpleNamespace(
        fit=lambda q, p: (q.copy(), dict(converged=True))))
    monkeypatch.setattr(module, 'clearance_pose', clearance)
    before = scene.data.qpos.copy()
    result = generated_grasp(scene, config, SimpleNamespace(proposals=2,predict_placement=True,generate=generate))
    assert requested == [2] and result['neural_proposal'] == 0
    assert result['alternatives'] == []
    np.testing.assert_array_equal(scene.data.qpos,before)
