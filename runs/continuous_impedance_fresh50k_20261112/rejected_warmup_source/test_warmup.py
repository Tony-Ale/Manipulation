"""Physical label conversion and single-actor warm-up contracts."""
from copy import deepcopy
from types import SimpleNamespace

from gymnasium import spaces
import mujoco
import numpy as np
import pytest
import torch

from environment.config import load_yaml
from environment.scene import Scene
from rl.actions import FingerEffortResidual
from outputs.protected_force_20261109.contact_mechanics.features import ContactFeatures
from outputs.protected_force_20261109.continuous_impedance.actions import ContinuousImpedanceResidual
from outputs.protected_force_20261109.continuous_impedance.policy import ImpedancePolicy
from outputs.protected_force_20261109.continuous_impedance.warmup import _bias_at, fit, prepare_teacher


@pytest.fixture(scope='module')
def scene():
    config = load_yaml('configs/environment.yaml')
    config['viewer']['mode'] = 'off'
    return Scene(config)


def teachers(scene, *, at_limit=False):
    adapter = FingerEffortResidual(scene)
    case = {key: scene.parameters[key] for key in
            ('object_type', 'object_dimensions', 'carton_xy', 'container_xy',
             'carton_mass', 'sliding_friction')}
    episodes = []
    for seed in (11, 22):
        data = mujoco.MjData(scene.model)
        mujoco.mj_copyData(data, scene.model, scene.data)
        local = SimpleNamespace(model=scene.model, data=data)
        old = FingerEffortResidual(local)
        previous, samples = np.zeros(14), []
        for index in range(8):
            q = .5*(adapter.lower+adapter.upper)+.015*np.sin(index)
            q[7] = 0.
            velocity = np.linspace(-.002, .002, 14)
            if at_limit:
                q[7:] = adapter.upper[7:]+.02
                velocity[:] = 0.
            data.qpos[scene.joint_q], data.qvel[scene.joint_v] = q, velocity
            mujoco.mj_forward(scene.model, data)
            nominal = data.ctrl.copy()
            nominal[old.actuators] = np.clip(q, old.lower, old.upper)
            nominal[scene.hand_u] -= old.bias[:, 2]*velocity[7:]/old.gain
            nominal[scene.hand_u] = np.clip(nominal[scene.hand_u], old.lower[7:], old.upper[7:])
            desired = nominal.copy()
            desired[scene.hand_u] += np.linspace(-.8, .8, 7)/old.gain
            desired[scene.hand_u] = np.clip(desired[scene.hand_u], old.lower[7:], old.upper[7:])
            low, high = nominal.copy(), nominal.copy()
            low[scene.hand_u], high[scene.hand_u] = old.lower[7:], old.upper[7:]
            center = old.effort(nominal)
            state = np.zeros(203)
            state[:14], state[14:28] = q, velocity
            state[68:75] = nominal[scene.hand_u]
            state[105:119] = previous
            state[129:136] = np.clip(q[7:]+.03, old.lower[7:], old.upper[7:])
            action = old.inverse_effort(nominal, desired)
            samples.append(dict(state=state, geometry=np.full((4, 3), .02),
                action=action, negative=center-old.effort(low), positive=old.effort(high)-center))
            previous = np.r_[np.zeros(7), action]
        episodes.append(dict(seed=seed, family=scene.geometry.kind, case=case,
                             success=True, samples=samples))
    return episodes


def test_fast_bias_matches_full_dynamics_without_mutating_live_scene(scene):
    snapshot = scene.data.qpos.copy(), scene.data.qvel.copy(), scene.data.time
    data = mujoco.MjData(scene.model)
    mujoco.mj_copyData(data, scene.model, scene.data)
    state = teachers(scene)[0]['samples'][4]['state']
    bias = _bias_at(scene, data, state)
    mujoco.mj_forward(scene.model, data)
    np.testing.assert_allclose(bias, data.qfrc_bias[scene.joint_v[7:]], atol=1e-12, rtol=0.)
    assert np.any(abs(bias) > 1e-5)
    np.testing.assert_array_equal(scene.data.qpos, snapshot[0])
    np.testing.assert_array_equal(scene.data.qvel, snapshot[1])
    assert scene.data.time == snapshot[2]


def test_converted_actions_deliver_teacher_native_torque_and_new_previous_actions(scene):
    episodes = teachers(scene)
    arrays, report = prepare_teacher(episodes, scene)
    assert arrays['state'].shape == (16, 206)
    assert report['equilibrium_clipped_samples'] == 0
    assert report['bounded_torque_reconstruction_max_error_nm'] < 1e-10
    assert report['training_seeds'] == [11]
    assert report['holdout_seeds'] == [22]
    np.testing.assert_array_equal(arrays['state'][:8, 112:119],
        np.vstack((np.zeros(7), arrays['labels'][:7, 7:14])))
    np.testing.assert_array_equal(arrays['state'][8, 112:122], np.zeros(10))
    np.testing.assert_array_equal(arrays['state'][:, 119:122], np.zeros((16, 3)))
    np.testing.assert_allclose(arrays['state'][0, 68:75], episodes[0]['samples'][0]['state'][129:136])
    assert not np.allclose(arrays['labels'][0, 7:14], episodes[0]['samples'][0]['action'])
    data = mujoco.MjData(scene.model)
    mujoco.mj_copyData(data, scene.model, scene.data)
    local = SimpleNamespace(model=scene.model, data=data)
    adapter = ContinuousImpedanceResidual(local, equilibrium=lambda: arrays['state'][0, 68:75])
    data.qpos[scene.joint_q] = arrays['state'][0, :14]
    data.qvel[scene.joint_v] = arrays['state'][0, 14:28]
    mujoco.mj_forward(scene.model, data)
    data.ctrl[:] = adapter.apply(data.ctrl, arrays['labels'][0])
    mujoco.mj_forward(scene.model, data)
    np.testing.assert_allclose(data.qfrc_actuator[scene.joint_v[7:]], arrays['target_torque'][0],
                               atol=3e-5, rtol=0.)


def test_native_reachability_clipping_is_reported(scene):
    arrays, report = prepare_teacher(teachers(scene, at_limit=True), scene)
    assert report['equilibrium_clipped_samples'] > 0
    assert report['equilibrium_clipped_joints'] > 0
    assert np.max(abs(arrays['labels'])) <= 1.
    assert np.all(arrays['equilibrium'] <= arrays['upper'])
    assert np.all(arrays['equilibrium'] >= arrays['lower'])


def test_previous_effort_action_misalignment_is_not_silently_accepted(scene):
    episodes = teachers(scene)
    episodes[0]['samples'][2]['state'][112] += .1
    with pytest.raises(ValueError, match='previous-action'):
        prepare_teacher(episodes, scene)


def test_transition_filter_preserves_previous_action_and_training_only_noise_scale(scene):
    episodes = teachers(scene)
    for episode in episodes:
        for index, sample in enumerate(episode['samples']):
            sample['state'][102] = index/10.
    full, _ = prepare_teacher(episodes, scene)
    arrays, report = prepare_teacher(episodes, scene, holding_progress_min=.3)
    assert report['source_samples'] == 16
    assert report['samples'] == 8
    assert report['excluded_transition_samples'] == 8
    np.testing.assert_array_equal(arrays['state'][:4], full['state'][4:8])
    np.testing.assert_array_equal(arrays['state'][4:], full['state'][12:16])
    native = FingerEffortResidual(scene)
    selected = episodes[0]['samples'][4:]
    expected = []
    for sample in selected:
        old_sensitivity = np.sqrt(.5*(sample['negative']**2+sample['positive']**2))
        center = sample['state'][129:136]
        new_sensitivity = (-.5*native.bias[:, 1])*np.sqrt(.5*((native.upper[7:]-center)**2+(center-native.lower[7:])**2))
        expected.append(old_sensitivity/new_sensitivity)
    np.testing.assert_allclose(report['position_std_per_old_effort_std'], np.median(expected, axis=0))


def test_changed_robot_dynamics_are_rejected(scene, monkeypatch):
    import outputs.protected_force_20261109.continuous_impedance.warmup as warmup
    original = warmup.Scene

    def different(*args, **kwargs):
        candidate = original(*args, **kwargs)
        candidate.model.body_mass[candidate.model.body('right_hand_thumb_0_link').id] *= 2.
        return candidate

    monkeypatch.setattr(warmup, 'Scene', different)
    with pytest.raises(ValueError, match='native body_mass'):
        prepare_teacher(teachers(scene), scene)


def test_single_actor_learns_and_every_parameter_returns_to_ppo(scene):
    torch.manual_seed(7)
    observation_space = spaces.Dict(dict(state=spaces.Box(-np.inf, np.inf, (206,)),
        geometry=spaces.Box(-np.inf, np.inf, (4, 3)), contact_patch=spaces.Box(-np.inf, np.inf, (6,))))
    policy = ImpedancePolicy(observation_space, spaces.Box(-1., 1., (17,)), lambda _: 3e-4,
        use_sde=True, net_arch=dict(pi=[16], vf=[16]),
        features_extractor_class=ContactFeatures, features_extractor_kwargs=dict(point_layers=[4]),
        mean_scale=np.ones(17), variance_epsilon=1e-12)
    model = SimpleNamespace(policy=policy, device=torch.device('cpu'), max_grad_norm=.5)
    encoder = deepcopy(policy.features_extractor.state_dict())
    actor = deepcopy(policy.mlp_extractor.policy_net.state_dict())
    critic = deepcopy(policy.mlp_extractor.value_net.state_dict())
    report, probe = fit(model, teachers(scene), scene, epochs=12, patience=5,
                        batch_size=8, lr=.001, return_probe=True)
    assert report['best_epoch'] >= 1
    assert report['scene_holdout_request_rmse_nm']**2 < report['history'][0]['scene_holdout_request_mse_nm2']
    assert report['training_samples'] == report['holdout_samples'] == 8
    assert probe['state'].shape == (8, 206)
    assert torch.count_nonzero(probe['contact_patch']) == 0
    assert all(parameter.requires_grad for parameter in policy.parameters())
    assert any(not torch.equal(value, policy.mlp_extractor.policy_net.state_dict()[key]) for key, value in actor.items())
    for key, value in encoder.items():
        torch.testing.assert_close(value, policy.features_extractor.state_dict()[key], rtol=0., atol=0.)
    for key, value in critic.items():
        torch.testing.assert_close(value, policy.mlp_extractor.value_net.state_dict()[key], rtol=0., atol=0.)
    with torch.no_grad():
        means = policy.action_net(policy.mlp_extractor.forward_actor(policy.features_extractor(probe)))
    assert torch.count_nonzero(means[:, :7]) == torch.count_nonzero(means[:, 14:]) == 0
    assert torch.count_nonzero(means[:, 7:14]) > 0
