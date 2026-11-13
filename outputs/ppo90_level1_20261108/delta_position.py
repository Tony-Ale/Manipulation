"""Learn joint-target increments from current finger positions (G2A III-C2).

The learned readout predicts a fraction of each native joint's full range.
Convert its target to the existing NativeResidual coordinates before sampling
or computing likelihoods. No additional actuator bounds, grasp or force rule.
"""
import torch
from .position_grip import PositionGripPolicy


class DeltaPositionPolicy(PositionGripPolicy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('delta_scale',self.native_friction/(
            self.native_gain*(self.native_upper-self.native_lower)))
        self.force_mean_gain.copy_(self.delta_scale/self.action_net.scale[7:])

    def set_phase(self,observation):
        super().set_phase(observation)
        self.current_fingers=observation['state'][:,7:14].clamp(self.native_lower,self.native_upper)
        self.nominal_fingers=observation['state'][:,68:75]

    def native_mean(self,mean):
        desired=(self.current_fingers+mean[:,7:].clamp(-1.,1.)*(
            self.native_upper-self.native_lower)).clamp(self.native_lower,self.native_upper)
        centre=self.nominal_fingers.clamp(self.native_lower,self.native_upper)
        delta=desired-centre
        span=torch.where(delta>=0.,self.native_upper-centre,centre-self.native_lower)
        safe_span=torch.where(span>0.,span,torch.ones_like(span))
        action=torch.where(span>0.,delta/safe_span,torch.zeros_like(delta))
        return torch.cat((mean[:,:7],torch.where(self.active_grip,action,mean[:,7:])),dim=1)

    def _get_action_dist_from_latent(self,latent_pi):
        distribution=super()._get_action_dist_from_latent(latent_pi)
        mean=self.native_mean(distribution.distribution.mean)
        # Shapes/covariance stay identical. Both sample and log_prob read these
        # same distribution locations; no second network or distribution fit.
        distribution.distribution.loc=mean
        distribution.fingers.loc=mean[:,7:]
        return distribution
