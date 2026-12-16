"""Protected gripping effort and a carry-only horizontal target in one PPO policy."""

from gymnasium import spaces
import numpy as np
import torch
from stable_baselines3.common.distributions import StateDependentNoiseDistribution
from stable_baselines3.common.policies import BasePolicy

from .force_policy import ArmHandPolicy
from .placement_policy import ActionPair, PlacementReadout


class SeatedFeedbackPolicy(BasePolicy):
    """One numerical actor with a frozen grip reference and carry-only placement head."""
    def __init__(self, observation_space, action_space, lr_schedule, *, native_kwargs,
                 offset_std=.33, use_sde=True):
        super().__init__(observation_space, action_space)
        state = observation_space['state']
        if not use_sde or state.shape != (ArmHandPolicy.state_size + 12,) or action_space.shape != (16,):
            raise ValueError('Placement offsets require the 217-state, 16-action gSDE layout')
        native_size = ArmHandPolicy.state_size
        native_space = spaces.Dict(state=spaces.Box(
            state.low[:native_size], state.high[:native_size], dtype=state.dtype))
        action14 = spaces.Box(action_space.low[:14], action_space.high[:14], dtype=action_space.dtype)
        self.native = ArmHandPolicy(native_space, action14, lr_schedule, use_sde=True, **native_kwargs)
        self.native.store_grip_reference()
        width = self.native.mlp_extractor.latent_dim_pi + 11
        self.offset_dist = StateDependentNoiseDistribution(2, epsilon=1e-12)
        # Unit-length noise features yield this normalized std on each active state.
        # 0.33 x aperture half-width is about 34 mm for the reference container.
        _, self.offset_log_std = self.offset_dist.proba_distribution_net(
            width, latent_sde_dim=width + 1, log_std_init=float(np.log(offset_std)))
        # Keep the seed's initialization order and the checkpoint's optimizer order.
        offset_value = torch.nn.Linear(12, 1)
        self.placement_head = PlacementReadout(width)
        self.offset_value = offset_value
        self.grip_feedback = torch.nn.Linear(6, 7, bias=False)
        self.feedback_value = torch.nn.Linear(6, 1, bias=False)
        for layer in (self.placement_head, self.placement_head.geometry[-1], self.offset_value,
                      self.grip_feedback, self.feedback_value):
            torch.nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)
        self.optimizer = self.native.optimizer_class(
            [p for p in self.parameters() if p.requires_grad], lr=lr_schedule(1.),
            **self.native.optimizer_kwargs)
        self.reset_noise()

    @staticmethod
    def _inputs(obs):
        state = obs['state']
        native_obs = dict(state=state[:, :ArmHandPolicy.state_size])
        # Four side clearances (twice), bottom height, and two applied offsets.
        # Express lengths in units of the corresponding opening half-extent.
        half = .5 * state[:, 96:99].clamp_min(1e-6)
        units = half[:, [0, 0, 1, 1, 0, 0, 1, 1, 2, 0, 1]]
        placement = state[:, ArmHandPolicy.state_size:-1] / units
        active = state[:, -1] > .5
        return native_obs, placement, active

    def _critic_value(self, native_value, placement, active, delta):
        geometry = torch.cat((placement, active[:, None]), dim=1)
        return native_value + self.offset_value(geometry) + self.feedback_value(delta)

    def _distribution_value(self, obs, *, with_value=True):
        native_obs, placement, active = self._inputs(obs)
        self.native.set_phase(native_obs)
        encoded = self.native.extract_features(native_obs, phase_known=True)
        actor = self.native.mlp_extractor.forward_actor(encoded)
        native = self.native._get_action_dist_from_latent(actor)
        delta = obs['held_pose_delta']
        normal = native.distribution
        correction = (self.grip_feedback(delta) * self.native.action_net.scale[7:]
                      * self.native.force_mean_gain * self.native.active_grip)
        means = torch.cat((normal.mean[:, :7], normal.mean[:, 7:] + correction), dim=1)
        native.distribution = torch.distributions.Normal(means, normal.stddev)

        features = torch.cat((actor, placement), dim=1)
        noise = torch.nn.functional.normalize(torch.cat((features, torch.ones_like(features[:, :1])), dim=1))
        offset = self.offset_dist.proba_distribution(self.placement_head(features), self.offset_log_std, noise)
        value = None
        if with_value:
            critic = self.native.mlp_extractor.forward_critic(encoded)
            value = self._critic_value(self.native.value_net(critic), placement, active, delta)
        return ActionPair(native, offset, active), value

    def forward(self, obs, deterministic=False):
        dist, value = self._distribution_value(obs)
        actions = dist.get_actions(deterministic)
        return actions, value, dist.log_prob(actions)

    def get_distribution(self, obs):
        return self._distribution_value(obs, with_value=False)[0]

    def _predict(self, obs, deterministic=False):
        return self.get_distribution(obs).get_actions(deterministic)

    def evaluate_actions(self, obs, actions):
        dist, value = self._distribution_value(obs)
        return value, dist.log_prob(actions), dist.entropy()

    def predict_values(self, obs):
        native_obs, placement, active = self._inputs(obs)
        return self._critic_value(self.native.predict_values(native_obs), placement, active, obs['held_pose_delta'])

    def reset_noise(self, n_envs=1):
        self.native.reset_noise(n_envs)
        self.offset_dist.sample_weights(self.offset_log_std, n_envs)

    @property
    def log_std(self):
        # SB3's train/std stays comparable to the original 14-action diagnostic.
        return self.native.log_std
