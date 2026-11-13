"""Boundary, update and reload tests for the private two-value experiment."""
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from outputs.protected_force_20261109.acquisition_credit import (
    local_gae, AcquisitionPPO, AcquisitionPolicy, AcquisitionEnv)
from outputs.protected_force_20261109.terminal_failure50k import TerminalEnv
from outputs.protected_force_20261109 import merged50k as shared
from test_production_integration import Task, policy
from rl.ppo import LoggedPPO


def test_local_boundary_and_partial_rollout():
    rewards = np.array([[1.], [2.], [99.], [3.]], np.float32)
    values = np.array([[.2], [.3], [44.], [.4]], np.float32)
    active = np.array([[1], [1], [0], [1]], bool)
    boundary = np.array([[0], [1], [0], [0]], bool)
    adv, returns = local_gae(rewards, values, active, boundary, np.array([5.]), .9, 1.)
    np.testing.assert_allclose(returns[:,0], [2.8, 2., 0., 7.5], atol=1e-6)
    np.testing.assert_allclose(adv[:,0], [2.6, 1.7, 0., 7.1], atol=1e-6)


def test_failed_pickup_has_no_bootstrap_from_next_episode():
    adv, ret = local_gae(np.array([[-1.]],np.float32), np.array([[.5]],np.float32),
        np.array([[True]]), np.array([[True]]), np.array([1000.]), .998, 1.)
    assert ret.item() == -1. and adv.item() == -1.5


def credit_env():
    env = object.__new__(AcquisitionEnv)
    env.local_active, env.local_potential, env.lift_seen, env.lift_quality = True, .5, True, .4
    env.local_outcome = None
    env.source_time, env.dt = 2., .05
    env.dt, env.executed_control_steps = .01, 5
    env.rl_config = {'ppo': {'gamma': .998}}
    env.environment_config = {'evaluation': {'linear_speed': .1, 'angular_speed': .1}}
    env.controller = SimpleNamespace(plan=SimpleNamespace(demonstration=SimpleNamespace(
        times=np.array([0., 10.]), events={'lift_off': {'start_seconds':1., 'end_seconds':2.}})))
    env.holding_failure = SimpleNamespace(picked=True, support_height=0., tolerance=.001)
    pose = np.eye(4)
    pose[2,3] = .1
    env.scene = SimpleNamespace(pose=lambda name:pose, geometry=SimpleNamespace(vertices=np.zeros((1,3))))
    env.grasp_feedback = dict(relative_velocity=np.zeros(6), inner_load=np.ones(3),
        alignment=np.ones(3), load_support=1., contacts=np.ones(3), pad_approach=np.ones(3), pads_valid=True)
    return env


def test_local_completion_does_not_change_task_reward_or_later_failure():
    env = credit_env()
    with patch.object(TerminalEnv, 'step', return_value=({}, 7., False, False, {'success':False})):
        _, task_reward, done, _, info = env.step(np.zeros(14))
    assert task_reward == 7. and not done
    assert info['acquisition_credit']['boundary'] and env.local_outcome == .4
    with patch.object(TerminalEnv, 'step', return_value=({}, -10., True, False,
                      {'success':False, 'terminal_failure_reason':'object_lost'})):
        _, task_reward, done, _, info = env.step(np.zeros(14))
    assert task_reward == -10. and done
    assert info['acquisition_credit'] == dict(active=False,boundary=False,reward=0.)
    assert info['acquisition_score'] == .4


def test_dense_credit_uses_executed_time_including_partial_step():
    for ticks in (1, 2, 5):
        env = credit_env()
        env.executed_control_steps = ticks
        with patch.object(TerminalEnv, 'step', return_value=({}, 7., False, False, {'success':False})):
            *_, info = env.step(np.zeros(14))
        # Quality is one. Potential cancels at the local boundary; lift score .4.
        np.testing.assert_allclose(info['acquisition_credit']['reward'], -.5+ticks*.01/2.+.4)


def test_historical_pickup_cannot_certify_current_table_supported_object():
    env = credit_env()
    env.scene.pose('carton')[2,3] = 0.
    with patch.object(TerminalEnv, 'step', return_value=({}, 0., False, False, {'success':False})):
        *_, info = env.step(np.zeros(14))
    assert env.holding_failure.picked
    assert env.local_outcome == 0.


def test_execution_failure_before_lift_completion_gets_no_lift_bonus():
    env = credit_env()
    env.source_time = 1.5
    with patch.object(TerminalEnv, 'step', return_value=({}, -10., True, False,
                      {'success':False, 'terminal_failure_reason':'execution_failure'})):
        *_, info = env.step(np.zeros(14))
    assert env.lift_seen
    assert info['acquisition_credit']['boundary']
    assert env.local_outcome == 0.


class CreditTask(Task):
    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        info.update(case=dict(seed=1, object_type='synthetic'), acquisition_score=.5,
                    acquisition_credit=dict(active=self.tick<=2, boundary=self.tick==2,
                        reward=float(action[7]) if self.tick<=2 else 0.))
        return obs, reward, done, truncated, info


def test_both_heads_learn_and_reload_without_changing_reference(tmp_path):
    base, old_env = policy(learn_acquisition=True)
    kwargs = base.policy_kwargs
    old_env.close()
    env = DummyVecEnv([CreditTask])
    model = AcquisitionPPO(AcquisitionPolicy, env, n_steps=8, batch_size=4,
        n_epochs=2, use_sde=True, seed=42, policy_kwargs=kwargs)
    before = {k:v.clone() for k,v in model.policy.state_dict().items()}
    with patch.object(shared, 'OUT', tmp_path):
        model.learn(16)
    after = model.policy.state_dict()
    for key in ('acquisition_value.weight', 'value_net.weight', 'position_head.weight'):
        assert not torch.equal(before[key], after[key]), key
    for key in before:
        if key.startswith(('reference_encoder.', 'force_net.')):
            assert torch.equal(before[key], after[key]), key
    assert model.optimization_stats['total_actual'] == 8
    obs = env.reset()
    expected = model.predict(obs, deterministic=True)[0]
    model.save(tmp_path/'model')
    loaded = AcquisitionPPO.load(tmp_path/'model', env=env)
    np.testing.assert_array_equal(expected, loaded.predict(obs, deterministic=True)[0])
    env.close()


def test_zero_auxiliary_matches_installed_ppo_update(tmp_path):
    base, old_env = policy(learn_acquisition=True)
    kwargs = base.policy_kwargs
    old_env.close()
    states = []
    for algorithm in (LoggedPPO, AcquisitionPPO):
        env = DummyVecEnv([CreditTask])
        model = algorithm(AcquisitionPolicy, env, n_steps=8, batch_size=4,
            n_epochs=2, use_sde=True, seed=42, policy_kwargs=kwargs)
        model.auxiliary_weight = 0.
        with patch.object(shared, 'OUT', tmp_path):
            model.learn(16)
        states.append({k:v.clone() for k,v in model.policy.state_dict().items()})
        env.close()
    for key in states[0]:
        torch.testing.assert_close(states[0][key], states[1][key], atol=1e-7, rtol=1e-6, msg=key)


def test_acquisition_objective_changes_existing_actor_update(tmp_path):
    base, old_env = policy(learn_acquisition=True)
    kwargs = base.policy_kwargs
    old_env.close()
    positions = []
    for weight in (0., 1.):
        env = DummyVecEnv([CreditTask])
        model = AcquisitionPPO(AcquisitionPolicy, env, n_steps=8, batch_size=4,
            n_epochs=2, use_sde=True, seed=42, policy_kwargs=kwargs)
        model.auxiliary_weight = weight
        with patch.object(shared, 'OUT', tmp_path):
            model.learn(16)
        positions.append(model.policy.position_head.bias.detach().clone())
        env.close()
    assert not torch.equal(*positions)
