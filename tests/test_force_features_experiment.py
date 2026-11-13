"""The force representation learns during force PPO, then stays fixed."""
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.callbacks import save_policy_bundle
from rl.training import load_agent
from outputs.force_features_fresh_20261104.policy import LearningForcePolicy
from outputs.grasp_error_exploration_fresh_20261104.policy import AcquisitionPolicy
from outputs.upright_uncertainty_fresh_20261104.policy import AdaptiveArmPolicy
from outputs.force_features_fresh_20261104 import run as experiment
from test_acquisition_pose_experiment import InputTask
from test_online_grasp_learning import learner
from test_production_integration import policy


@pytest.mark.parametrize('policy_class', [LearningForcePolicy, AcquisitionPolicy, AdaptiveArmPolicy])
def test_force_features_learn_only_in_first_stage_and_reload(tmp_path, monkeypatch, policy_class):
    monkeypatch.setattr(experiment, 'RUN', tmp_path / 'run')
    base, old_env = policy(learn_acquisition=True)
    kwargs = base.policy_kwargs
    old_env.close()
    env = VecNormalize(DummyVecEnv([InputTask]), norm_obs=False, norm_reward=False)
    model = experiment.PhasePPO(policy_class, env, n_steps=8, batch_size=4, n_epochs=1,
                      use_sde=True, sde_sample_freq=2, seed=42, policy_kwargs=kwargs)
    model.force_training_steps = 8
    model.grasp_learner = learner()
    p = model.policy
    try:
        # Match fit_force's final freeze; selecting force again must reactivate it.
        for parameter in p.force_net.parameters():
            parameter.requires_grad_(False)
        p.set_learning_stage('force')
        assert all(v.requires_grad for v in p.force_net.parameters())
        before = {key: value.clone() for key, value in p.force_net.state_dict().items()}
        before_arm = p.arm_delta.weight.detach().clone()
        before_std = p.log_std.detach().clone()
        model.learn(8)
        assert any(not torch.equal(before[key], value) for key, value in p.force_net.state_dict().items())
        if issubclass(policy_class, AcquisitionPolicy):
            assert not torch.equal(before_arm, p.arm_delta.weight)
        if policy_class is AdaptiveArmPolicy:
            assert not torch.equal(before_std[:, :7], p.log_std[:, :7])
            assert torch.equal(before_std[:, 7:], p.log_std[:, 7:])
        assert (experiment.RUN / 'checkpoints/force_step_000000008/manifest.json').exists()
        learned = {key: value.clone() for key, value in p.force_net.state_dict().items()}
        force_std = p.log_std.detach().clone()
        model.learn(8, reset_num_timesteps=False)
        assert p.learning_stage == 'task'
        assert all(not v.requires_grad for v in p.force_net.parameters())
        assert all(torch.equal(learned[key], value) for key, value in p.force_net.state_dict().items())
        if policy_class is AdaptiveArmPolicy:
            assert not torch.equal(force_std[:, :7], p.log_std[:, :7])
            assert torch.equal(force_std[:, 7:], p.log_std[:, 7:])
        path = tmp_path / 'checkpoint'
        save_policy_bundle(model, env, path, 'final')
        obs = env.reset()
        expected = model.predict(obs, deterministic=True)[0]
        restored, normalizer = load_agent(path, InputTask)
        try:
            assert type(restored.policy) is policy_class
            assert not any(v.requires_grad for v in restored.policy.force_net.parameters())
            np.testing.assert_array_equal(expected, restored.predict(obs, deterministic=True)[0])
        finally:
            normalizer.close()
    finally:
        env.close()
