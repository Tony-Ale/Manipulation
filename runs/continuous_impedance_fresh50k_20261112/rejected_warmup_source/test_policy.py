"""Distribution and serialization contracts for the new action representation."""
import numpy as np
import torch
from gymnasium import spaces

from outputs.protected_force_20261109.continuous_impedance.policy import ImpedancePolicy, calibrate_noise
from outputs.protected_force_20261109.contact_mechanics.features import ContactFeatures


def test_all_actions_learn_and_log_probability_matches(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(43)
    observation = spaces.Dict(dict(state=spaces.Box(-np.inf, np.inf, (206,), np.float32),
        geometry=spaces.Box(-np.inf, np.inf, (128,3), np.float32),
        contact_patch=spaces.Box(-np.inf, np.inf, (36,), np.float32)))
    policy = ImpedancePolicy(observation, spaces.Box(-1.,1.,(17,),np.float32), lambda _:1e-4,
        mean_scale=[.002]*7+[.02]*7+[1.]*3, variance_epsilon=1e-14, use_sde=True,
        features_extractor_class=ContactFeatures, features_extractor_kwargs=dict(point_layers=[32,64]),
        net_arch=dict(pi=[128,128],vf=[128,128]), log_std_init=-5.)
    inputs = {key:torch.randn(8,*space.shape) for key,space in observation.spaces.items()}
    calibrate_noise(policy, inputs, [.002]*7+[.02]*7+[.2]*3)
    policy.reset_noise(8)
    action, _, logp = policy(inputs)
    _, checked, _ = policy.evaluate_actions(inputs, action)
    torch.testing.assert_close(logp, checked)
    before = policy.get_distribution(inputs).distribution.mean.detach().clone()
    mean = policy.get_distribution(inputs).distribution.mean
    (mean-.01).square().sum().backward()
    assert torch.all(policy.action_net.weight.grad.abs().sum(1)>0)
    policy.optimizer.step()
    after = policy.get_distribution(inputs).distribution.mean.detach()
    assert torch.all((after-before).abs().sum(0)>0)
    # Zero initial action weights explain the initially zero encoder gradient.
    policy.optimizer.zero_grad()
    policy.get_distribution(inputs).distribution.mean.square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.features_extractor.parameters())
