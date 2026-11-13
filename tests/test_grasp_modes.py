"""Neural-only execution switches and grasp-conditioned placement."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from controller.grasp_network import Generator, generated_grasp
from environment.config import load_yaml
from environment.scene import Scene
from rl.config import load_config, validate_config
from rl.env import ResidualEnv
from rl.grasp_learning import GraspLearner


def test_extended_generator_learns_both_outputs_and_reloads(tmp_path):
    config = deepcopy(load_config()['grasp_generator'])
    config['model']['predict_placement'] = True
    learner = GraspLearner(config, 42)
    rng = np.random.default_rng(42)
    for _ in range(2):
        learner.complete((rng.normal(size=(2, 8, 6)), rng.normal(size=24), rng.normal(size=39)), True)
    before = deepcopy(learner.network.state_dict())
    learner.update(epochs=2)
    assert not torch.equal(before['placement.0.weight'], learner.network.placement[0].weight)
    assert not torch.equal(before['decoder.4.weight'], learner.network.decoder[4].weight)
    path = tmp_path/'generator.pt'
    learner.save(path)
    restored = GraspLearner(config, 9)
    restored.load(path)
    x, c, _ = learner.buffer[0]
    np.testing.assert_array_equal(learner.network.generate(x[0], c, 1),
                                  restored.network.generate(x[0], c, 1))


def test_checks_off_do_not_probe_contacts_or_fit_grasp(monkeypatch):
    import controller.grasp_network as module
    from rl.observations import pose_features
    scene = Scene(load_yaml('configs/environment.yaml'))
    controller = load_yaml('configs/controller.yaml')
    controller['planning_checks'] = False
    pose = np.linalg.inv(scene.pose('carton')) @ scene.pose('grasp')
    value = np.r_[pose_features(pose), scene.data.qpos[scene.hand_q].tolist()*3,
                  pose_features(np.eye(4))]
    network = SimpleNamespace(proposals=1, predict_placement=True, generate=lambda *args: value[None])
    monkeypatch.setattr(module, 'GraspContacts', lambda *a, **k: pytest.fail('No geometric rejection'))
    monkeypatch.setattr(module, 'clearance_pose', lambda *a, **k: scene.pose('grasp'))
    monkeypatch.setattr(module, 'InverseKinematics', lambda *a: SimpleNamespace(
        fit=lambda q, p: (q.copy(), dict(converged=True))))
    result = generated_grasp(scene, controller, network)
    assert result['constraints_satisfied'] is None
    np.testing.assert_allclose(result['placement'] @ result['object_to_hand'], scene.pose('container'), atol=1e-12)
    assert 'placement' not in generated_grasp(scene, controller, network, use_placement=False)


def test_fallback_requires_checks_and_source_is_validated():
    config = load_config()
    config['grasp_generator']['source'] = 'invalid'
    with pytest.raises(ValueError, match='source'):
        validate_config(config)
    config['grasp_generator']['source'] = 'neural_with_analytical_fallback'
    controller = load_yaml('configs/controller.yaml')
    controller['planning_checks'] = False
    with pytest.raises(ValueError, match='fallback requires'):
        ResidualEnv(load_yaml('configs/environment.yaml'), controller, config, grasp_fallback=True)


def test_object_gate_off_preserves_native_obstacle_pairs_and_physics():
    from controller.reaching import ReachGeometry
    scene = Scene(load_yaml('configs/environment.yaml'))
    masks = scene.model.geom_contype.copy(), scene.model.geom_conaffinity.copy()
    ordinary = ReachGeometry(scene, .01)
    disabled = ReachGeometry(scene, .01, check_object=False)
    assert ordinary.pairs - disabled.pairs
    assert disabled.pairs
    assert all(a not in scene.object_geoms and b not in scene.object_geoms for a,b in disabled.pairs)
    np.testing.assert_array_equal(scene.model.geom_contype, masks[0])
    np.testing.assert_array_equal(scene.model.geom_conaffinity, masks[1])


@pytest.mark.parametrize('checks', [False, True])
def test_free_approach_and_grasp_contact_have_separate_checks(monkeypatch, checks):
    import controller.reaching as module
    scene = Scene(load_yaml('configs/environment.yaml'))
    config = load_yaml('configs/controller.yaml')
    config['planning_checks'] = checks
    observed = []
    monkeypatch.setattr(module.ReachGeometry, 'valid', lambda *a: True)
    monkeypatch.setattr(module.InverseKinematics, 'fit', lambda self, q, *a, **k:
                        (q.copy(), dict(converged=True)))
    def connect(start, goal, geometry, settings):
        observed.append(bool(geometry.obstacles & scene.object_geoms))
        return np.array([start, goal])
    monkeypatch.setattr(module, 'connect_path', connect)
    pose = scene.pose('grasp')
    module.plan_reaching(scene, pose, scene.data.qpos[scene.hand_q], config,
                         goal=scene.data.qpos.copy(), via=pose)
    # Both endpoints here are free: the corrected final segment avoids the object too.
    assert observed == [True, True]


def test_neural_endpoint_skips_analytical_placement_search(monkeypatch):
    import controller.pipeline as pipeline
    import controller.placement as placement
    scene = Scene(load_yaml('configs/environment.yaml'))
    config = load_yaml('configs/controller.yaml')
    plan = SimpleNamespace(duration_seconds=1., grasp={'placement': np.eye(4)},
                           demonstration=SimpleNamespace(times=np.array([0., 1.])))
    monkeypatch.setattr(placement, 'adapt_plan', lambda *a: pytest.fail('No placement search'))
    monkeypatch.setattr(pipeline, 'GraspAcquisition', lambda *a, **k: SimpleNamespace())
    controller = pipeline.Controller(scene, config, prepared_plan=plan)
    assert controller.placement_report['source'] == 'neural'
    assert controller.plan is plan


def test_search_off_uses_the_existing_demonstration_placement(monkeypatch):
    import controller.pipeline as pipeline
    import controller.placement as placement
    scene = Scene(load_yaml('configs/environment.yaml'))
    config = load_yaml('configs/controller.yaml')
    config['analytical_placement_search'] = False
    plan = SimpleNamespace(duration_seconds=1., grasp={},
                           demonstration=SimpleNamespace(times=np.array([0., 1.])))
    monkeypatch.setattr(placement, 'adapt_plan', lambda *a: pytest.fail('Placement search is off'))
    monkeypatch.setattr(pipeline, 'GraspAcquisition', lambda *a, **k: SimpleNamespace())
    controller = pipeline.Controller(scene, config, prepared_plan=plan)
    assert controller.placement_report['source'] == 'demonstration'
    assert controller.plan is plan


def test_predicted_placement_becomes_the_carried_object_endpoint(monkeypatch):
    import controller.pipeline as pipeline
    scene = Scene(load_yaml('configs/environment.yaml'))
    config = load_yaml('configs/controller.yaml')
    goal = scene.pose('container').copy()
    goal[2, 3] += .1
    grasp = dict(placement=goal, alternatives=[], diagnostics=[])
    monkeypatch.setattr(pipeline, 'grasp_motion', lambda s, c, motion, g:
        (motion.copy(), None, motion[0], motion[0]))
    plan = pipeline.prepare_controller(scene, config, grasp_generator=lambda *a: grasp)
    np.testing.assert_allclose(plan.object_poses[0], scene.pose('carton'))
    np.testing.assert_allclose(plan.object_poses[-1], goal)
    np.testing.assert_allclose(plan.object_trajectory.sample(plan.motion_times[-1]), goal, atol=1e-12)


def test_alternative_uses_its_own_placement_when_primary_approach_fails(monkeypatch):
    import controller.pipeline as pipeline
    scene = Scene(load_yaml('configs/environment.yaml'))
    config = load_yaml('configs/controller.yaml')
    first, second = scene.pose('container').copy(), scene.pose('container').copy()
    first[2, 3] += .1
    second[2, 3] += .2
    alternative = dict(placement=second)
    primary = dict(placement=first, alternatives=[alternative], diagnostics=[])

    def motion(s, c, poses, grasp):
        if grasp is primary:
            raise ValueError('Primary approach is infeasible')
        return poses.copy(), None, poses[0], poses[0]

    monkeypatch.setattr(pipeline, 'grasp_motion', motion)
    plan = pipeline.prepare_controller(scene, config, grasp_generator=lambda *a: primary)
    np.testing.assert_allclose(plan.object_poses[0], scene.pose('carton'))
    np.testing.assert_allclose(plan.object_poses[-1], second)


def test_online_label_uses_the_wrist_before_opening_once():
    from rl.grasp_learning import GraspCapture
    from rl.observations import pose_features
    capture = GraspCapture((np.zeros((1, 8, 6)), np.zeros(24)), np.zeros(7), predict_placement=True)
    capture.example = (capture.inputs[0], capture.inputs[1], np.zeros(30))
    wrist, container = np.eye(4), np.eye(4)
    wrist[:3, 3] = [1., 2., 3.]
    container[:3, 3] = [0., 1., 0.]
    controller = SimpleNamespace(plan=SimpleNamespace(demonstration=SimpleNamespace(times=np.array([0., 1.]))),
        release=None, source_time=0., target_object=np.eye(4))
    def command(time):
        controller.release = object()
        return np.zeros(14), np.eye(4)
    controller.command = command
    env = SimpleNamespace(controller=controller, grasp_capture=capture, steps=0, dt=.01,
        scene=SimpleNamespace(pose=lambda name: container if name=='container' else wrist))
    ResidualEnv._prepare_command(env)
    expected = pose_features(np.linalg.inv(container) @ wrist).astype(np.float32)
    np.testing.assert_array_equal(capture.complete(True)[2][30:], expected)
    wrist[:3, 3] += 10.
    ResidualEnv._prepare_command(env)
    np.testing.assert_array_equal(capture.complete(True)[2][30:], expected)
    assert capture.complete(False) is None


@pytest.mark.parametrize('source', ['analytical', 'neural', 'neural_with_analytical_fallback'])
def test_training_command_routes_the_configured_grasp_source(monkeypatch, source):
    import sys
    import rl.training as training
    import rl.env as adapter
    config = load_config()
    config['grasp_generator']['source'] = source
    environment = load_yaml('configs/environment.yaml')
    controller = load_yaml('configs/controller.yaml')
    if source == 'neural_with_analytical_fallback':
        controller['planning_checks'] = True
    network, factories = object(), {}
    monkeypatch.setattr(sys, 'argv', ['training'])
    monkeypatch.setattr(training, 'load_config', lambda *a: config)
    monkeypatch.setattr(training, 'load_yaml', lambda path: environment if 'environment' in path else controller)
    monkeypatch.setattr(training, 'validate_sampling_domain', lambda *a: None)
    monkeypatch.setattr(training, 'prepare_validation_cases', lambda *a: [{}])
    monkeypatch.setattr(training, 'training_provenance', lambda *a: {})
    monkeypatch.setattr(training, 'GraspLearner', lambda *a: SimpleNamespace(network=network))
    monkeypatch.setattr(adapter, 'ResidualEnv', lambda *a, **kw: kw)
    def run(factory, *args, **kwargs):
        factories['train'] = factory()
        factories['evaluation'] = kwargs['make_eval_env']({})
        factories['collection'] = kwargs['make_collection_env']()
        return 'test_run'
    monkeypatch.setattr(training, 'train', run)
    training.main()
    assert factories['train']['grasp_network'] is (None if source=='analytical' else network)
    assert factories['train']['grasp_fallback'] == (source=='neural_with_analytical_fallback')
    assert factories['evaluation']['grasp_network'] is network
    assert not factories['evaluation'].get('grasp_fallback', False)
    assert 'grasp_network' not in factories['collection']
    assert factories['collection']['learned_force'] is False
