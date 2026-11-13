"""Standalone scene-conditioned mode and grasp/approach proposal policy."""
import numpy as np
import torch
from torch import nn


class ProposalHead(nn.Module):
    def __init__(self, initial_std, *, input_size=328, mode_count=4,
                 action_size=19, hidden=128, seed=43, mean_multiplier=1.):
        super().__init__()
        deviation = torch.as_tensor(initial_std, dtype=torch.float32)
        if deviation.shape != (action_size,) or not torch.isfinite(deviation).all() or (deviation <= 0).any():
            raise ValueError('Expected one finite positive deviation per continuous coordinate')
        if input_size <= mode_count or mode_count < 1 or action_size < 1:
            raise ValueError('Invalid proposal observation or action dimensions')
        if not np.isfinite(mean_multiplier) or mean_multiplier <= 0.:
            raise ValueError('The mean-output multiplier must be finite and positive')
        self.input_size, self.mode_count = input_size, mode_count
        self.action_size, self.action_width, self.seed = action_size, action_size + 1, seed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.actor = nn.Sequential(nn.Linear(input_size, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU())
            self.mean = nn.Linear(hidden, mode_count * action_size)
            self.mode_residual = nn.Linear(hidden, mode_count)
            self.critic = nn.Sequential(nn.Linear(input_size, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            for layer in (self.mean, self.mode_residual):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
            self.reset_critic()
        self.log_std = nn.Parameter(deviation.log().clone())
        self.register_buffer('mean_units', deviation * float(mean_multiplier))

    def reset_critic(self):
        """Restore a fresh scene-only value network without changing actor parameters."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + 1)
            for layer in self.critic:
                if isinstance(layer, nn.Linear):
                    layer.reset_parameters()
            nn.init.zeros_(self.critic[-1].weight)
            nn.init.zeros_(self.critic[-1].bias)

    def distributions(self, observations):
        if observations.ndim != 2 or observations.shape[1] != self.input_size:
            raise ValueError('Unexpected proposal observation dimensions')
        features = self.actor(observations)
        prior = observations[:, -self.mode_count:].detach()
        modes = torch.distributions.Categorical(logits=prior + self.mode_residual(features))
        raw_means = self.mean(features).reshape(-1, self.mode_count, self.action_size)
        means = raw_means * self.mean_units
        normals = torch.distributions.Normal(means, self.log_std.exp())
        return modes, normals

    def evaluate(self, observations, actions):
        if actions.shape != (len(observations), self.action_width):
            raise ValueError('Expected one mode and raw continuous action per proposal')
        mode = actions[:, 0]
        if (not torch.isfinite(actions).all() or not torch.equal(mode, mode.round())
                or (mode < 0).any() or (mode >= self.mode_count).any()):
            raise ValueError('Expected a valid integer mode and finite raw continuous actions')
        modes, normals = self.distributions(observations)
        indices = torch.arange(len(observations), device=observations.device)
        chosen = mode.long()
        normal = torch.distributions.Normal(normals.loc[indices, chosen], normals.scale[indices, chosen])
        log_prob = modes.log_prob(chosen) + normal.log_prob(actions[:, 1:]).sum(-1)
        # The continuous deviation is shared, so its entropy is independent of mode.
        entropy = modes.entropy() + normal.entropy().sum(-1)
        return self.critic(observations).flatten(), log_prob, entropy

    @torch.no_grad()
    def sample(self, observation, deterministic=False, generator=None):
        tensor = torch.as_tensor(observation, dtype=torch.float32,
                                 device=self.log_std.device)[None]
        modes, normals = self.distributions(tensor)
        if deterministic:
            mode = modes.logits.argmax(-1)
        else:
            mode = torch.multinomial(modes.probs, 1, generator=generator).flatten()
        mean, std = normals.loc[0, mode.item()], normals.scale[0, mode.item()]
        continuous = mean if deterministic else mean + std * torch.randn(
            mean.shape, device=mean.device, generator=generator)
        action = torch.cat((mode.to(continuous.dtype), continuous))
        value, log_prob, _ = self.evaluate(tensor, action[None])
        return dict(observation=np.asarray(observation, dtype=np.float32).copy(),
            action=action.cpu().numpy().copy(), mode=int(mode.item()),
            mean=mean.cpu().numpy().tolist(), std=std.cpu().numpy().tolist(),
            mode_probs=modes.probs[0].cpu().numpy().tolist(),
            log_prob=float(log_prob.item()), value=float(value.item()))
