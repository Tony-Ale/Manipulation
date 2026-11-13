"""One actor for arm targets, continuous finger equilibria and firmness."""
import torch
from stable_baselines3.common.distributions import StateDependentNoiseDistribution
from stable_baselines3.common.policies import MultiInputActorCriticPolicy

from rl.force_policy import ScaledMean


class ImpedancePolicy(MultiInputActorCriticPolicy):
    def __init__(self, *args, mean_scale, variance_epsilon, **kwargs):
        super().__init__(*args, **kwargs)
        if self.action_space.shape != (17,) or not self.use_sde:
            raise ValueError('Continuous impedance requires 17 actions and gSDE')
        self.action_net = ScaledMean(self.action_net, mean_scale)
        # Keep the existing calibrated numerical floor; no phase-dependent units.
        self.action_dist = StateDependentNoiseDistribution(
            17, full_std=True, use_expln=False, squash_output=False,
            learn_features=False, epsilon=variance_epsilon)
        torch.nn.init.zeros_(self.action_net.weight)
        torch.nn.init.zeros_(self.action_net.bias)
        self.reset_noise()


@torch.no_grad()
def calibrate_noise(policy, observation, target):
    features = policy.extract_features(observation)
    latent = policy.mlp_extractor.forward_actor(features)
    variance = latent.square() @ policy.log_std.exp().square()
    before = (variance + policy.action_dist.epsilon).sqrt().median(0).values
    target = torch.as_tensor(target, device=before.device, dtype=before.dtype)
    if not torch.isfinite(before).all() or torch.any(before <= 0):
        raise ValueError('Invalid actor activations for noise calibration')
    policy.log_std.add_((target / before).log()[None, :])
    policy.reset_noise()
    return dict(before=before.tolist(), target=target.tolist())
