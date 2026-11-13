"""Position-only exploration in three closure and four finger-shape coordinates."""
import torch

from rl.force_policy import PhaseNoise
from .merged_native92 import Native92Policy


class CoordinatedNoise(PhaseNoise):
    """Favor closure at fixed variance in normalized native joint-action units.

    The n-joint closure axis receives n times the variance weight of each shape
    axis. This is an experimental structural prior, not an optimality claim.
    An orthonormal basis alone would leave isotropic exploration unchanged.
    The budget is before the asymmetric joint-target map and clipping; it does
    not imply equal joint-angle variance or physical energy.
    """

    def proba_distribution(self, *args, **kwargs):
        super().proba_distribution(*args, **kwargs)
        variance = self.distribution.variance
        gains = [torch.ones_like(variance[:, :7])]
        units = [torch.ones_like(variance[:, :7])]
        for start, end in ((7, 10), (10, 12), (12, 14)):
            block = variance[:, start:end]
            weights = torch.ones_like(block)
            weights[:, 0] = end-start
            gain = (weights*block.sum(dim=1, keepdim=True)
                    /(weights*block).sum(dim=1, keepdim=True)).sqrt()
            # The env uses sqrt(n)*Q so every native Box command is reachable.
            # Convert mean and noise units back; this is not extra exploration.
            unit = torch.full_like(gain, (end-start)**-.5)
            gains.append(torch.where(self.position_active, gain*unit, torch.ones_like(gain)))
            units.append(torch.where(self.position_active, unit, torch.ones_like(unit)))
        self.coordinate_gain = torch.cat(gains, dim=1)
        self.distribution = torch.distributions.Normal(
            self.distribution.mean*torch.cat(units, dim=1),
            self.distribution.stddev*self.coordinate_gain)
        return self

    def get_noise(self, latent_sde):
        return super().get_noise(latent_sde)*self.coordinate_gain


class CoordinatedPolicy(Native92Policy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        previous = self.action_dist
        self.action_dist = CoordinatedNoise(previous.action_dim, full_std=previous.full_std,
            use_expln=previous.use_expln, squash_output=previous.bijector is not None,
            learn_features=previous.learn_features, epsilon=previous.epsilon)
        # Preserve the already sampled gSDE matrices and initialization RNG state.
        for name in ('latent_sde_dim', 'weights_dist', 'exploration_mat', 'exploration_matrices'):
            setattr(self.action_dist, name, getattr(previous, name))

    def set_phase(self, observation):
        super().set_phase(observation)
        self.action_dist.position_active = ~self.acquired
