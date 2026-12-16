"""One 14-action actor: arm positions, contact acquisition and learned grip effort."""
from copy import deepcopy
import numpy as np
import torch
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.distributions import StateDependentNoiseDistribution

from controller.demonstration.reference import prepare_demonstration


# Numerical floor for the state-dependent exploration variance.
VARIANCE_EPSILON = 5.412092621932471e-14


def action_scales(policy):
    """Expand the two configured scales in native action order."""
    scales = policy["mean_scale"]
    return [scales["arm"]] * 7 + [scales["fingers"]] * 7


def native_policy_kwargs(env, policy, calibration):
    """Combine the policy settings with the hand's measured effort gains."""
    demo = prepare_demonstration(env.controller_config)
    # The nominal command is already prepared one controller tick ahead.
    release = (demo.events['release']['start_seconds'] - demo.times[0] - env.dt) / np.ptp(demo.times)
    activations = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU, "elu": torch.nn.ELU}
    return dict(
        net_arch=dict(pi=policy["actor_layers"], vf=policy["critic_layers"]),
        release_progress=float(release),
        mean_scale=action_scales(policy), variance_epsilon=VARIANCE_EPSILON,
        force_mean_gain=calibration['grip_gain'], force_noise_gain=calibration['grip_gain'],
        release_gain=calibration['release_gain'],
        activation_fn=activations[policy["activation_fn"]],
        log_std_init=policy["log_std_init"]["fingers"], ortho_init=policy["ortho_init"],
        optimizer_class=torch.optim.Adam, optimizer_kwargs={})


class ScaledMean(torch.nn.Module):
    def __init__(self, linear, scale):
        super().__init__()
        self.weight, self.bias = linear.weight, linear.bias
        self.register_buffer('scale', torch.as_tensor(scale, dtype=linear.weight.dtype, device=linear.weight.device))

    def forward(self, features):
        return torch.nn.functional.linear(features, self.weight, self.bias)*self.scale


class PhaseNoise(StateDependentNoiseDistribution):
    """Apply the same state-dependent units to samples and their likelihoods."""
    def proba_distribution(self, *args, **kwargs):
        super().proba_distribution(*args, **kwargs)
        self.distribution = torch.distributions.Normal(self.distribution.mean,
            self.distribution.stddev*self.phase_gain)
        return self

    def get_noise(self, latent_sde):
        return super().get_noise(latent_sde)*self.phase_gain


class GripFeatures(torch.nn.Module):
    """Exclude the previous finger action from the grip teacher's inputs."""
    def __init__(self, base):
        super().__init__()
        first = base[0]
        replacement = torch.nn.Linear(first.in_features - 7, first.out_features,
                                      device=first.weight.device, dtype=first.weight.dtype)
        with torch.no_grad():
            replacement.weight.copy_(self.without_previous_fingers(first.weight))
            replacement.bias.copy_(first.bias)
        self.base = torch.nn.Sequential(replacement, *list(base)[1:])

    @staticmethod
    def without_previous_fingers(features):
        return torch.cat((features[:, :112], features[:, 119:]), dim=1)

    def forward(self, features):
        return self.base(self.without_previous_fingers(features))


class ArmHandPolicy(MultiInputActorCriticPolicy):
    """Native arm and finger heads, including the frozen grip reference."""
    state_size = 205

    def __init__(self, *args, release_progress, mean_scale,
                 variance_epsilon, force_noise_gain=None, force_mean_gain=None,
                 release_gain=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.observation_space['state'].shape != (self.state_size,):
            raise ValueError(f'Learned-force control requires the complete {self.state_size}-feature state layout')
        if not self.use_sde:
            raise ValueError('The learned-force policy requires gSDE')
        self.action_net = ScaledMean(self.action_net, mean_scale)
        self.action_dist = PhaseNoise(14, full_std=True, use_expln=False,
                                     squash_output=False, learn_features=False,
                                     epsilon=variance_epsilon)
        self.reset_noise()
        dtype = self.action_net.weight.dtype
        def buffer(name, value):
            self.register_buffer(name, torch.as_tensor(value, dtype=dtype, device=self.device))
        buffer('release_progress', release_progress)
        buffer('force_noise_gain', [1.]*7 if force_noise_gain is None else force_noise_gain)
        buffer('force_mean_gain', [1.]*7 if force_mean_gain is None else force_mean_gain)
        buffer('release_gain', [1.]*7 if release_gain is None else release_gain)
        self.force_net = deepcopy(self.mlp_extractor.policy_net)
        width = self.mlp_extractor.latent_dim_pi
        self.acquisition_head = torch.nn.Linear(width, 7).to(self.device)
        reference = torch.nn.Linear(width, 7).to(self.device)
        self.release_head = torch.nn.Linear(width, 7).to(self.device)
        for head in (self.acquisition_head, reference, self.release_head):
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
        self.force_log_noise_adjustment = torch.nn.Parameter(torch.zeros(7, dtype=dtype, device=self.device))
        self.register_buffer('reference_weight', reference.weight.detach())
        self.register_buffer('reference_bias', reference.bias.detach())
        self.force_net = GripFeatures(self.force_net).requires_grad_(False)

    def set_phase(self, observation):
        state = observation['state']
        self.acquired = state[:,198:199]>.5
        self.active_grip = self.acquired & (state[:,102:103]<self.release_progress)
        # Before contact the residual is in the configured position-action units,
        # not the much smaller motor-friction-equivalent effort displacement.
        self.position_scale = self.action_net.scale[7:].expand(state.shape[0], -1)
        gain = torch.where(self.acquired, self.force_noise_gain, torch.ones_like(self.position_scale))
        gain = gain*torch.where(self.acquired, self.force_log_noise_adjustment.exp(), torch.ones_like(gain))
        gain = torch.where(self.acquired & ~self.active_grip, self.release_gain, gain)
        self.action_dist.phase_gain = torch.cat((torch.ones_like(gain), gain), dim=1)

    def native_action_mean(self, actor):
        """One actor supplies arm, acquisition, grip and release corrections."""
        head = self.action_net
        arm = torch.nn.functional.linear(actor, head.weight[:7], head.bias[:7]) * head.scale[:7]
        grip_correction = (torch.nn.functional.linear(actor, head.weight[7:], head.bias[7:])
                           * head.scale[7:] * self.force_mean_gain)
        release = self.release_head(actor) * self.release_gain * head.scale[7:]
        effort = torch.where(self.active_grip, grip_correction, release)
        acquisition = self.acquisition_head(actor) * self.position_scale
        fingers = torch.where(self.acquired, effort, acquisition)
        return arm, fingers

    def extract_features(self, observation, *args, phase_known=False, **kwargs):
        features = super().extract_features(observation, *args, **kwargs)
        with torch.no_grad():
            self.force_latent = None
            if not phase_known or observation['state'].shape[0] != 1 or self.active_grip.item():
                self.force_latent = self.force_net(features)
        return features

    @torch.no_grad()
    def store_grip_reference(self):
        """Freeze the fitted effort readout and start PPO's grip corrections at zero."""
        self.reference_weight.copy_(self.action_net.weight[7:])
        self.reference_bias.copy_(self.action_net.bias[7:])
        self.action_net.weight[7:].zero_()
        self.action_net.bias[7:].zero_()
        # PPO creates one optimizer for the entire policy, including the placement head.
        del self.optimizer

    def _get_action_dist_from_latent(self, latent_pi):
        arm, fingers = self.native_action_mean(latent_pi)
        if self.force_latent is not None:
            grip_reference = torch.nn.functional.linear(self.force_latent, self.reference_weight, self.reference_bias)
            grip_reference = grip_reference * self.action_net.scale[7:] * self.force_mean_gain
            fingers = torch.where(self.active_grip, fingers + grip_reference, fingers)
        return self.action_dist.proba_distribution(torch.cat((arm, fingers), dim=1), self.log_std, latent_pi)

    def forward(self, observation, deterministic=False):
        self.set_phase(observation)
        return super().forward(observation, deterministic)

    def evaluate_actions(self, observation, actions):
        self.set_phase(observation)
        return super().evaluate_actions(observation, actions)

    def get_distribution(self, observation):
        self.set_phase(observation)
        features = self.extract_features(observation)
        return self._get_action_dist_from_latent(self.mlp_extractor.forward_actor(features))
