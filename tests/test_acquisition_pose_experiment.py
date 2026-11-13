"""Update and reload contracts for the isolated acquisition-control correction."""
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.callbacks import save_policy_bundle
from rl.ppo import LoggedPPO
from rl.training import load_agent
from outputs.mug_frozen_fresh_20261103.pose_policy import PosePolicy
from outputs.acquisition_units_fresh_20261103.physical_force import PhysicalForcePolicy
from test_production_integration import Task, policy
from test_online_grasp_learning import learner


class InputTask(Task):
    def observation(self):
        result = super().observation()
        result['state'][:14] = np.linspace(.1, .3, 14)
        return result


@pytest.mark.parametrize('policy_class', [PosePolicy, PhysicalForcePolicy])
def test_acquisition_and_grip_update_across_stages_and_reload(tmp_path, policy_class):
    base, old_env = policy(learn_acquisition=True)
    kwargs = base.policy_kwargs
    old_env.close()
    env = VecNormalize(DummyVecEnv([InputTask]), norm_obs=False, norm_reward=False)
    model = LoggedPPO(policy_class, env, n_steps=8, batch_size=4, n_epochs=1,
                      use_sde=True, sde_sample_freq=2, seed=42, policy_kwargs=kwargs)
    model.force_training_steps = 8
    p = model.policy
    arm = p.action_net.weight[:7].detach().clone()
    position = p.position_head.weight.detach().clone()
    model.grasp_learner = learner()
    try:
        obs = env.reset()
        for acquired, ready, progress in ((0, 0, 0), (1, 0, .5), (1, 1, .5), (1, 1, .9)):
            obs['state'][:, 198] = acquired
            obs['state'][:, 201] = ready
            obs['state'][:, 102] = progress
            tensor, _ = p.obs_to_tensor(obs)
            action, _, logprob = p(tensor)
            _, repeated, _ = p.evaluate_actions(tensor, action)
            torch.testing.assert_close(logprob, repeated)
        model.learn(8)
        assert p.learning_stage == 'force'
        assert not torch.equal(position, p.position_head.weight)
        grip = p.action_net.weight[7:].detach().clone()
        model.learn(8, reset_num_timesteps=False)
        assert p.learning_stage == 'task'
        assert not torch.equal(grip, p.action_net.weight[7:])
        torch.testing.assert_close(arm, p.action_net.weight[:7], rtol=0, atol=0)
        # Force-feature freezing is tested on the selected LearningForcePolicy
        # and native production policy, rather than these older acquisition-only variants.
        assert model.optimization_stats['actual'] == model.optimization_stats['planned'] == 2
        path = tmp_path / 'checkpoint'
        save_policy_bundle(model, env, path, 'final')
        obs = env.reset()
        expected = model.predict(obs, deterministic=True)[0]
        restored, normalizer = load_agent(path, InputTask)
        try:
            assert type(restored.policy) is policy_class
            assert restored.policy.learning_stage == 'task'
            assert restored.policy.action_net.weight.requires_grad
            np.testing.assert_array_equal(expected, restored.predict(obs, deterministic=True)[0])
        finally:
            normalizer.close()
    finally:
        env.close()
