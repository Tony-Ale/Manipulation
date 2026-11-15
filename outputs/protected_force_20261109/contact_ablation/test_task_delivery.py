"""Check the actual reward wrapper and inherited PPO collector without physics."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from outputs.protected_force_20261109.optimizer_coupling.algorithm import SplitLossPPO
from outputs.protected_force_20261109.contact_ablation.observations import ContactInputEnv
from outputs.protected_force_20261109.contact_ablation.task_reward import TaskRewardEnv


class LedgerEnv(TaskRewardEnv):
    observation_space = gym.spaces.Box(-1., 1., (3,), dtype=np.float32)
    action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)

    def __init__(self):
        pass  # Replace the simulator only; retain the real reward step method.

    def reset(self, **kwargs):
        gym.Env.reset(self, **kwargs)
        self.count = 0
        self.plan_available = True
        self.executed_control_steps, self.horizon_steps = 5, 2200
        self.environment_config = {'evaluation': {'upright_degrees': 10.}}
        self._executed_object_target = np.eye(4)
        self.scene = SimpleNamespace(pose=lambda _: np.eye(4),
            parameters={'carton_size': np.ones(3)}, geometry=SimpleNamespace(kind='cup'))
        self.holding_failure = SimpleNamespace(picked=False, release_started=False)
        return np.zeros(3, np.float32), {}

    def close(self):
        pass


def test_added_reward_and_terminal_penalty_reach_real_ppo_returns(monkeypatch):
    def parent_step(env, action):
        env.count += 1
        done = env.count == 2
        env.holding_failure.picked = done
        reward = -10. if done else .05
        return np.zeros(3, np.float32), reward, done, False, {
            'metrics': {'tilt_degrees': 45.}, 'success': False,
            'reward_terms': {'terminal_failure': -10.} if done else {'shaping': .05},
            # The unused local reward must not replace the task reward.
            'acquisition_credit': {'reward': 999.}}

    monkeypatch.setattr(ContactInputEnv, 'step', parent_step)
    torch.set_num_threads(1)
    vector = VecNormalize(DummyVecEnv([LedgerEnv]), norm_obs=False, norm_reward=False)
    try:
        model = SplitLossPPO('MlpPolicy', vector, n_steps=4, batch_size=4,
            gamma=.998, gae_lambda=1., device='cpu', seed=42,
            policy_kwargs={'net_arch': {'pi': [4], 'vf': [4]}})
        with torch.no_grad():
            for parameter in model.policy.parameters():
                parameter.zero_()
        _, callback = model._setup_learn(4, callback=lambda _locals, _globals: True)
        callback.on_training_start({}, {})
        assert model.collect_rollouts(vector, callback, model.rollout_buffer, n_rollout_steps=4)
        first, last = .05-5/2200*45/55, -10.+5/2200
        np.testing.assert_allclose(model.rollout_buffer.rewards[:, 0], [first, last]*2, atol=1e-6)
        np.testing.assert_allclose(model.rollout_buffer.returns[:, 0],
            [first+.998*last, last]*2, atol=2e-6)
        np.testing.assert_allclose(model.rollout_buffer.advantages, model.rollout_buffer.returns)
        np.testing.assert_array_equal(model.rollout_buffer.episode_starts[:, 0], [1, 0, 1, 0])
        assert not model.policy.optimizer.state  # No optimizer or training run.
    finally:
        vector.close()


def test_executed_target_is_copied_before_parent_advances_target(monkeypatch):
    env = object.__new__(TaskRewardEnv)
    env.target_object = np.eye(4)
    original = env.target_object.copy()

    def advance(instance, command):
        instance.target_object[0, 3] = 1.
        return command

    monkeypatch.setattr(ContactInputEnv, '_advance', advance)
    result = env._advance('command')
    assert result == 'command'
    np.testing.assert_array_equal(env._executed_object_target, original)
