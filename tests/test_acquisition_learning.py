"""PPO can improve acquisition without overwriting learned gripping effort."""
import torch
import pytest

from test_production_integration import policy


def test_acquisition_config_requires_a_boolean():
    from rl.config import load_config, validate_config
    config = load_config()
    config['force_learning']['learn_acquisition'] = True
    validate_config(config)
    config['force_learning']['learn_acquisition'] = 'true'
    with pytest.raises(ValueError, match='must be a boolean'):
        validate_config(config)


def test_task_optimizer_can_correct_arm_and_fingers_before_contact():
    model, env = policy(learn_acquisition=True)
    try:
        p = model.policy
        p.set_learning_stage('task')
        observation = env.reset()
        tensor, _ = p.obs_to_tensor(observation)
        before = p.get_distribution(tensor).distribution.mean.detach().clone()
        # A pre-contact action gradient must reach both acquisition commands.
        loss = -p.get_distribution(tensor).distribution.mean.sum()
        p.optimizer.zero_grad()
        loss.backward()
        assert p.position_head.bias.grad.abs().sum() > 0
        assert p.arm_delta.bias.grad.abs().sum() > 0
        p.optimizer.step()
        after = p.get_distribution(tensor).distribution.mean.detach()
        assert not torch.equal(before[:, :7], after[:, :7])
        assert not torch.equal(before[:, 7:], after[:, 7:])
    finally:
        env.close()


def test_acquisition_update_preserves_active_grip_mean_and_exploration():
    model, env = policy(learn_acquisition=True)
    try:
        p = model.policy
        p.set_learning_stage('task')
        observation = env.reset()
        observation['state'][:, 198] = 1.
        observation['state'][:, 201] = 1.
        observation['state'][:, 102] = .5
        tensor, _ = p.obs_to_tensor(observation)
        grip = p.get_distribution(tensor).distribution.mean[:, 7:].detach().clone()
        noise = p.get_distribution(tensor).distribution.stddev.detach().clone()
        approach = {k:v.clone() for k,v in tensor.items()}
        approach['state'][:, 198] = 0.
        approach['state'][:, 201] = 0.
        p.optimizer.zero_grad()
        (-p.get_distribution(approach).distribution.mean.sum()).backward()
        p.optimizer.step()
        torch.testing.assert_close(p.get_distribution(tensor).distribution.mean[:, 7:], grip, rtol=0, atol=0)
        torch.testing.assert_close(p.get_distribution(tensor).distribution.stddev, noise, rtol=0, atol=0)
    finally:
        env.close()


def test_acquisition_policy_reload_keeps_commands_and_trainable_heads(tmp_path):
    from rl.ppo import LoggedPPO
    model, env = policy(learn_acquisition=True)
    try:
        model.policy.set_learning_stage('task')
        model.policy_kwargs['learning_stage'] = 'task'
        observation = env.reset()
        before = model.predict(observation, deterministic=True)[0]
        path = tmp_path/'policy.zip'
        model.save(path)
        restored = LoggedPPO.load(path, device='cpu')
        assert restored.policy.learn_acquisition
        assert restored.policy.position_head.bias.requires_grad
        torch.testing.assert_close(torch.as_tensor(restored.predict(observation, deterministic=True)[0]),
                                   torch.as_tensor(before), rtol=0, atol=0)
    finally:
        env.close()
