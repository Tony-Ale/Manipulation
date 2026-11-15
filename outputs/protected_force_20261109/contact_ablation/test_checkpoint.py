"""Learned contact projections survive ordinary SB3 checkpoint reconstruction."""

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.ppo import LoggedPPO
from outputs.protected_force_20261109.contact_mechanics.features import ContactFeatures
from outputs.protected_force_20261109.merged_native92 import Native92Policy


class NoRolloutEnv(gym.Env):
    observation_space = gym.spaces.Dict({
        'state': gym.spaces.Box(-np.inf, np.inf, (203,), np.float32),
        'geometry': gym.spaces.Box(-np.inf, np.inf, (8, 3), np.float32),
        'contact_patch': gym.spaces.Box(-np.inf, np.inf, (36,), np.float32)})
    action_space = gym.spaces.Box(-1., 1., (14,), np.float32)

    def reset(self, **kwargs):
        raise AssertionError('Checkpoint contract must not run an environment')

    def step(self, action):
        raise AssertionError('Checkpoint contract must not run an environment')


def test_nonzero_contact_projection_checkpoint_roundtrip(tmp_path):
    torch.set_num_threads(1)
    vector = DummyVecEnv([NoRolloutEnv])
    env = VecNormalize(vector, norm_obs=False, norm_reward=False, norm_obs_keys=['state'])
    loaded_env = None
    try:
        model = LoggedPPO(Native92Policy, env, n_steps=8, batch_size=4, n_epochs=1,
            use_sde=True, seed=43, policy_kwargs=dict(
                native_fingers=dict(lower=[-1.]*7, upper=[1.]*7,
                    gain=[500.]*7, friction=[.3]*7),
                release_progress=.8, mean_scale=[.01]*14, variance_epsilon=1e-12,
                separate_task_features=True, learn_acquisition=True,
                net_arch=dict(pi=[8], vf=[8]), features_extractor_class=ContactFeatures,
                features_extractor_kwargs=dict(point_layers=[8]), optimizer_kwargs={}))
        policy = model.policy
        policy.install_reference()
        with torch.no_grad():
            policy.features_extractor.contact_projection.fill_(.001)
            policy.action_net.weight[7:].fill_(.02)
        inputs = dict(state=torch.randn(4, 203), geometry=torch.randn(4, 8, 3),
                      contact_patch=torch.arange(36).float().expand(4, -1))
        inputs['state'][:, 102] = .1
        inputs['state'][:, 198] = 1.
        inputs['state'][:, 201] = 1.
        zero_patch = {**inputs, 'contact_patch': torch.zeros_like(inputs['contact_patch'])}
        with torch.no_grad():
            expected_distribution = policy.get_distribution(inputs).distribution
            expected_mean = expected_distribution.mean.clone()
            expected_std = expected_distribution.stddev.clone()
            assert not torch.equal(expected_mean, policy.get_distribution(zero_patch).distribution.mean)
            policy.reset_noise(len(inputs['state']))
            actions, expected_values, expected_logp = policy(inputs)
            _, checked, _ = policy.evaluate_actions(inputs, actions)
            torch.testing.assert_close(expected_logp, checked)
        model.save(tmp_path/'policy')
        env.save(tmp_path/'normalization.pkl')
        loaded_env = VecNormalize.load(tmp_path/'normalization.pkl', DummyVecEnv([NoRolloutEnv]))
        restored = LoggedPPO.load(tmp_path/'policy.zip', env=loaded_env, device='cpu')
        loaded = restored.policy
        assert isinstance(loaded, Native92Policy)
        assert isinstance(loaded.features_extractor, ContactFeatures)
        assert loaded.observation_space == policy.observation_space
        assert loaded.features_extractor.contact_projection.requires_grad
        assert not loaded.reference_encoder.contact_projection.requires_grad
        assert torch.count_nonzero(loaded.reference_encoder.contact_projection) == 0
        for key, value in policy.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0., atol=0.)
        with torch.no_grad():
            distribution = loaded.get_distribution(inputs).distribution
            torch.testing.assert_close(distribution.mean, expected_mean, rtol=0., atol=0.)
            torch.testing.assert_close(distribution.stddev, expected_std, rtol=0., atol=0.)
            values, logp, _ = loaded.evaluate_actions(inputs, actions)
            torch.testing.assert_close(values, expected_values, rtol=0., atol=0.)
            torch.testing.assert_close(logp, expected_logp, rtol=0., atol=0.)
            torch.testing.assert_close(loaded.predict_values(inputs), expected_values, rtol=0., atol=0.)
        assert restored.num_timesteps == 0 and not loaded.optimizer.state
    finally:
        env.close()
        if loaded_env is not None:
            loaded_env.close()
