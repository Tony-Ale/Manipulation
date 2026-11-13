"""One 14-action actor: arm positions, contact acquisition and learned grip effort."""
from copy import deepcopy
import torch
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.distributions import StateDependentNoiseDistribution


def position_units(command, lower, upper, gain, effort):
    center = command.clip(lower, upper)
    room = (.5*((upper-center)**2+(center-lower)**2))**.5
    return effort/(gain*room)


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


class ForcePolicy(MultiInputActorCriticPolicy):
    """Production form of the tested actor, without experimental inheritance.

    Finger effort begins at measured or scheduled acquisition (state198).
    Verification is configurable. All heads belong to one PPO distribution.
    """
    def __init__(self, *args, native_fingers, release_progress, mean_scale,
                 variance_epsilon, force_noise_gain=None, force_mean_gain=None,
                 release_gain=None, original_fingers=None, learning_stage='joint',
                 separate_task_features=False, learn_acquisition=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.learn_acquisition = learn_acquisition
        if self.observation_space['state'].shape != (203,):
            raise ValueError('Learned-force control requires the complete 203-feature state layout')
        if not self.use_sde:
            raise ValueError('The learned-force policy requires gSDE')
        self.action_net = ScaledMean(self.action_net, mean_scale)
        # Use a regular constructed distribution, rather than runtime class mutation.
        self.action_dist = PhaseNoise(14, full_std=True, use_expln=False,
                                     squash_output=False, learn_features=False,
                                     epsilon=variance_epsilon)
        self.reset_noise()
        dtype = self.action_net.weight.dtype
        def buffer(name, value):
            self.register_buffer(name, torch.as_tensor(value, dtype=dtype, device=self.device))
        for name, value in native_fingers.items():
            buffer('native_'+name, value)
        buffer('release_progress', release_progress)
        buffer('force_noise_gain', [1.]*7 if force_noise_gain is None else force_noise_gain)
        buffer('force_mean_gain', [1.]*7 if force_mean_gain is None else force_mean_gain)
        buffer('release_gain', [1.]*7 if release_gain is None else release_gain)
        self.force_net = deepcopy(self.mlp_extractor.policy_net)
        self.task_net = deepcopy(self.mlp_extractor.policy_net) if separate_task_features else None
        width = self.mlp_extractor.latent_dim_pi
        self.position_head = torch.nn.Linear(width, 7).to(self.device)
        self.arm_delta = torch.nn.Linear(width, 7).to(self.device)
        self.release_delta = torch.nn.Linear(width, 7).to(self.device)
        for head in (self.position_head, self.arm_delta, self.release_delta):
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
        self.force_log_noise_adjustment = torch.nn.Parameter(torch.zeros(7, dtype=dtype, device=self.device))
        original_fingers = original_fingers or dict(weight=torch.zeros(7,width),bias=torch.zeros(7),scale=mean_scale[7:])
        for name, value in original_fingers.items():
            buffer('original_finger_'+name, value)
        # Include every head before the selected stage explicitly freezes skills
        # and rebuilds the optimizer with only that stage's trainable parameters.
        self.optimizer = self.optimizer_class(self.parameters(), lr=self.optimizer.param_groups[0]['lr'], **self.optimizer_kwargs)
        self.set_learning_stage(learning_stage)

    def set_learning_stage(self, stage):
        """Preserve learned acquisition while refining task movement and release.

        Changing trainable parameters does not change samples or likelihoods.
        Rebuild Adam at stage changes so momentum cannot move frozen weights.
        """
        if stage not in {'joint', 'force', 'task'}:
            raise ValueError('Expected joint, force or task learning stage')
        if getattr(self, 'learning_stage', None) == stage:
            # Supervised warm-up freezes this branch before returning. Selecting
            # force again must reactivate it without changing any learned weight.
            if stage == 'force' and any(not p.requires_grad for p in self.force_net.parameters()):
                for parameter in self.force_net.parameters():
                    parameter.requires_grad_(True)
                self.optimizer = self.optimizer_class([p for p in self.parameters() if p.requires_grad],
                    lr=self.optimizer.param_groups[0]['lr'], **self.optimizer_kwargs)
            return
        for handle in getattr(self, '_stage_hooks', []):
            handle.remove()
        self._stage_hooks = []
        for parameter in self.parameters():
            parameter.requires_grad_(stage == 'joint')
        if stage != 'joint':
            modules = [self.mlp_extractor.value_net, self.value_net]
            # Grip output keeps learning in both stages. Only its representation
            # freezes at the task handoff; the original arm readout stays fixed.
            modules.append(self.action_net)
            if stage == 'force':
                modules.append(self.force_net)
            else:
                modules += [self.task_net if self.task_net is not None else self.mlp_extractor.policy_net,
                            self.arm_delta, self.release_delta]
            if self.learn_acquisition:
                modules.append(self.position_head)
            for module in modules:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
            self.force_log_noise_adjustment.requires_grad_(True)
            for parameter in (self.action_net.weight, self.action_net.bias):
                def fingers_only(gradient):
                    gradient = gradient.clone()
                    gradient[:7] = 0.
                    return gradient
                self._stage_hooks.append(parameter.register_hook(fingers_only))
        self.learning_stage = stage
        self.optimizer = self.optimizer_class([p for p in self.parameters() if p.requires_grad],
            lr=self.optimizer.param_groups[0]['lr'], **self.optimizer_kwargs)

    def set_phase(self, observation):
        state = observation['state']
        self.acquired = state[:,198:199]>.5
        self.arm_active = state[:,201:202]>.5
        self.active_grip = self.acquired & (state[:,102:103]<self.release_progress)
        # Before contact the residual is in the configured position-action units,
        # not the much smaller motor-friction-equivalent effort displacement.
        self.position_scale = self.action_net.scale[7:].expand(state.shape[0], -1)
        gain = torch.where(self.acquired, self.force_noise_gain, torch.ones_like(self.position_scale))
        gain = gain*torch.where(self.acquired, self.force_log_noise_adjustment.exp(), torch.ones_like(gain))
        gain = torch.where(self.acquired & ~self.active_grip, self.release_gain, gain)
        self.action_dist.phase_gain = torch.cat((torch.ones_like(gain), gain), dim=1)

    def extract_features(self, observation, *args, **kwargs):
        features = super().extract_features(observation, *args, **kwargs)
        self.force_latent = self.force_net(features)
        self.task_latent = self.task_net(features) if self.task_net is not None else None
        return features

    def _get_action_dist_from_latent(self, latent_pi):
        mean = self.action_net(latent_pi)
        task = latent_pi if self.task_latent is None else self.task_latent
        arm = mean[:,:7]+torch.where(self.arm_active | self.learn_acquisition,
            self.arm_delta(task)*self.action_net.scale[:7], torch.zeros_like(mean[:,:7]))
        grip = torch.nn.functional.linear(self.force_latent, self.action_net.weight[7:],
            self.action_net.bias[7:])*self.action_net.scale[7:]*self.force_mean_gain
        release = (torch.nn.functional.linear(latent_pi, self.original_finger_weight,
            self.original_finger_bias)+self.release_delta(task)*self.release_gain)*self.original_finger_scale
        force = torch.where(self.active_grip, grip, release)
        position = self.position_head(task if self.learn_acquisition else latent_pi)*self.position_scale
        fingers = torch.where(self.acquired, force, position)
        return self.action_dist.proba_distribution(torch.cat((arm,fingers),dim=1),self.log_std,latent_pi)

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
