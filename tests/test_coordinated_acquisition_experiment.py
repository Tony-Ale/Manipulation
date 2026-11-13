"""Real PPO updates must reach both arm and force across the old stage boundary."""
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.callbacks import save_policy_bundle
from rl.ppo import LoggedPPO
from rl.training import load_agent
from outputs.coordinated_acquisition_fresh_20261104.policy import CoordinatedPolicy
from test_acquisition_pose_experiment import InputTask
from test_online_grasp_learning import learner
from test_production_integration import policy


def test_coordinated_updates_and_paired_reload(tmp_path):
    base, old_env = policy(learn_acquisition=True)
    kwargs = base.policy_kwargs
    old_env.close()
    env = VecNormalize(DummyVecEnv([InputTask]), norm_obs=False, norm_reward=False)
    model = LoggedPPO(CoordinatedPolicy, env, n_steps=8, batch_size=4, n_epochs=1,
        use_sde=True, sde_sample_freq=2, seed=42, policy_kwargs=kwargs)
    model.force_training_steps = 8
    model.grasp_learner = learner()
    p = model.policy
    try:
        for stage, reset in (('force', True), ('task', False)):
            before_force = {k: v.clone() for k, v in p.force_net.state_dict().items()}
            before_arm = p.arm_delta.weight.detach().clone()
            model.learn(8, reset_num_timesteps=reset)
            assert p.learning_stage == stage
            assert all(v.requires_grad for v in p.force_net.parameters())
            assert any(not torch.equal(before_force[k], v) for k, v in p.force_net.state_dict().items())
            assert not torch.equal(before_arm, p.arm_delta.weight)
        path = tmp_path / 'paired'
        save_policy_bundle(model, env, path, 'final')
        obs = env.reset()
        expected = model.predict(obs, deterministic=True)[0]
        restored, normalizer = load_agent(path, InputTask)
        try:
            assert type(restored.policy) is CoordinatedPolicy
            assert all(v.requires_grad for v in restored.policy.force_net.parameters())
            np.testing.assert_array_equal(expected, restored.predict(obs, deterministic=True)[0])
        finally:
            normalizer.close()
    finally:
        env.close()
