"""PPO resumption restores training state and uses the requested update settings."""

import json
import random

import numpy as np
import pytest
import torch

from environment.config import load_yaml
from environment.cases import prepare_sampling
from rl.callbacks import save_policy_bundle
from rl.checkpoint import policy_checkpoint
from rl.config import load_config
from rl.placement_env import PlacementEnv
from rl.placement_training import initialize_placement_policy
from rl.seated_env import SeatedFeedbackEnv
from rl.training import build_grip_policy, load_agent, restore_training_state


def test_paired_checkpoint_restores_scene_and_exploration_streams(tmp_path):
    config = load_config()
    environment = prepare_sampling(load_yaml("configs/environment.yaml"))
    environment["viewer"]["mode"] = "off"
    controller = load_yaml("configs/controller.yaml")

    def make_env():
        return SeatedFeedbackEnv(environment, controller, config)

    # A short rollout gives the checkpoint real optimizer and exploration state.
    config["ppo"].update(n_steps=8, batch_size=8, n_epochs=1)
    teacher, teacher_env = build_grip_policy(lambda: PlacementEnv(environment, controller, config), config)
    teacher_env.close()
    rng = np.random.default_rng(7)
    shape = teacher.observation_space["state"].shape
    episodes = [dict(family="cup", seed=i, samples=[dict(state=rng.normal(0, .05, shape))])
                for i in range(2)]
    model, env = initialize_placement_policy(make_env, teacher, config, episodes=episodes)
    try:
        model.learn(8)
        observation = model._last_obs
        action = model.predict(observation, deterministic=True)[0]
        raw = env.venv.envs[0].unwrapped
        raw.np_random.random(4)
        raw._episode = 19
        checkpoint = save_policy_bundle(model, env, tmp_path / 'checkpoints' / 'first', 'test')
        saved_step = model.num_timesteps
        saved_adam = next(iter(model.policy.optimizer.state.values()))
        next_scene = raw.np_random.integers(2**32)
        next_draws = random.random(), np.random.random(), torch.rand(3)
    finally:
        env.close()

    config["ppo"].update(n_steps=4, batch_size=2, n_epochs=2, learning_rate=0.00003,
                         gamma=0.97, gae_lambda=0.92, clip_range=0.15, target_kl=None, sde_sample_freq=4)
    model, resumed = load_agent(checkpoint, make_env, training_config=config)
    try:
        np.testing.assert_array_equal(model.predict(observation, deterministic=True)[0], action)
        restore_training_state(checkpoint, resumed)
        raw = resumed.venv.envs[0].unwrapped
        assert raw._episode == 19 and raw.np_random.integers(2**32) == next_scene
        assert random.random() == next_draws[0] and np.random.random() == next_draws[1]
        torch.testing.assert_close(torch.rand(3), next_draws[2], rtol=0, atol=0)
        restored_adam = next(iter(model.policy.optimizer.state.values()))
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(restored_adam[key], saved_adam[key], rtol=0, atol=0)
        assert model.rollout_buffer.buffer_size == 4
        assert model.sde_sample_freq == 4
        assert model.rollout_buffer.gamma == resumed.gamma == 0.97
        assert model.rollout_buffer.gae_lambda == 0.92 and model.clip_range(1.) == 0.15
        rates = []
        hook = model.policy.optimizer.register_step_post_hook(
            lambda optimizer, args, kwargs: rates.append(optimizer.param_groups[0]['lr']))
        try:
            model.learn(4, reset_num_timesteps=False)
        finally:
            hook.remove()
        assert model.num_timesteps == saved_step + 4
        assert rates == [0.00003] * 4  # Two epochs of two minibatches.
        latest = save_policy_bundle(model, resumed, tmp_path / 'checkpoints' / 'second', 'test')
        before, after = (json.loads((path / 'manifest.json').read_text()) for path in (checkpoint, latest))
        assert after['ppo_epochs'] == before['ppo_epochs'] + 2
        assert after['ppo_optimizer_steps'] == before['ppo_optimizer_steps'] + len(rates)
        (tmp_path / 'checkpoints' / 'incomplete').mkdir()
        assert policy_checkpoint(tmp_path) == latest and policy_checkpoint(checkpoint) == checkpoint
    finally:
        resumed.close()

    # Only a training resume should apply edited scales to the saved policy.
    config["policy"]["mean_scale"].update(arm=0.003, fingers=0.04)
    tuned, env = load_agent(checkpoint, make_env, training_config=config)
    try:
        expected = [0.003] * 7 + [0.04] * 7
        assert tuned.policy_kwargs["native_kwargs"]["mean_scale"] == expected
        torch.testing.assert_close(tuned.policy.native.action_net.scale, torch.tensor(expected))
    finally:
        env.close()
    replay, env = load_agent(checkpoint, make_env)
    try:
        np.testing.assert_array_equal(replay.predict(observation, deterministic=True)[0], action)
        # A rollout ending mid-carry must use the same in-hand feedback as a PPO update.
        with torch.no_grad():
            policy = replay.policy
            obs, _ = policy.obs_to_tensor(observation)
            obs['held_pose_delta'] = torch.zeros_like(obs['held_pose_delta'])
            policy.feedback_value.weight[0, 0] = .25
            baseline = policy.predict_values(obs)
            obs['held_pose_delta'][:, 0] = .5
            actions, value, _ = policy(obs, deterministic=True)
            torch.testing.assert_close(value, baseline + .125)
            torch.testing.assert_close(policy.evaluate_actions(obs, actions)[0], value)
            torch.testing.assert_close(policy.predict_values(obs), value)
    finally:
        env.close()

    config['policy']['activation_fn'] = 'relu'
    with pytest.raises(ValueError, match=r'policy\.activation_fn'):
        load_agent(checkpoint, make_env, training_config=config)
