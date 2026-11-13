"""Private PPO experiment: fixed learned holding reference plus learned correction."""
import torch
from rl.force_policy import ForcePolicy


class ProtectedForcePolicy(ForcePolicy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('reference_weight',torch.zeros_like(self.action_net.weight[7:]))
        self.register_buffer('reference_bias',torch.zeros_like(self.action_net.bias[7:]))
        self.disable_grip_correction=False

    def set_learning_stage(self,stage):
        super().set_learning_stage(stage)
        # Reuse the task features for the correction; the force MLP is the reference.
        self.force_net.requires_grad_(False)
        self.features_extractor.requires_grad_(False)
        if self.task_net is None:raise ValueError('Protected-force experiment needs task features')
        self.task_net.requires_grad_(True)
        self.optimizer=self.optimizer_class([p for p in self.parameters() if p.requires_grad],
            lr=self.optimizer.param_groups[0]['lr'],**self.optimizer_kwargs)

    @torch.no_grad()
    def install_reference(self):
        self.reference_weight.copy_(self.action_net.weight[7:])
        self.reference_bias.copy_(self.action_net.bias[7:])
        self.action_net.weight[7:].zero_()
        self.action_net.bias[7:].zero_()
        self.optimizer.state.clear()

    def _get_action_dist_from_latent(self,latent_pi):
        reference_latent=self.force_latent
        self.force_latent=self.task_latent
        try:distribution=super()._get_action_dist_from_latent(latent_pi)
        finally:self.force_latent=reference_latent
        reference=torch.nn.functional.linear(reference_latent,self.reference_weight,self.reference_bias)
        reference=reference*self.action_net.scale[7:]*self.force_mean_gain
        mean=distribution.distribution.mean
        holding=reference if self.disable_grip_correction else mean[:,7:]+reference
        fingers=torch.where(self.active_grip,holding,mean[:,7:])
        # Retain the production variance/noise path and use the composed mean in
        # both sampling and log probabilities. Native execution mapping is unchanged.
        distribution.distribution=torch.distributions.Normal(torch.cat((mean[:,:7],fingers),dim=1),
            distribution.distribution.stddev)
        return distribution
