"""Learn finger position targets through native PD servos; analytical baseline unchanged."""
import torch
from rl.actions import NativeResidual
from rl.force_policy import position_units
from .balanced import BalancedEnv
from .force_state_policy import ForceStatePolicy
from .force_state_run import build as force_build


class PositionGripPolicy(ForceStatePolicy):
    def __init__(self,*args,**kwargs):
        kwargs.update(force_mean_gain=[1.]*7,force_noise_gain=[1.]*7,release_gain=[1.]*7)
        super().__init__(*args,**kwargs)
        if torch.any(self.native_friction<=0):
            raise ValueError('Position action units require positive native finger friction')
        middle=(self.native_lower+self.native_upper)/2
        unit=position_units(middle,self.native_lower,self.native_upper,self.native_gain,self.native_friction)
        with torch.no_grad():
            self.action_net.scale[7:].copy_(unit)
            self.original_finger_scale.copy_(unit)

    def set_phase(self,observation):
        super().set_phase(observation)
        # Same physical action units on both sides of the timed handoff. Native
        # friction sets an exploration unit, never a commanded gripping force.
        self.position_scale=self.action_net.scale[7:].expand(observation['state'].shape[0],-1)
        unit=position_units(observation['state'][:,68:75],self.native_lower,self.native_upper,
                            self.native_gain,self.native_friction)
        adjustment=torch.where(self.active_grip,self.force_log_noise_adjustment.exp(),torch.ones_like(unit))
        self.action_dist.phase_gain[:,7:]=unit/self.action_net.scale[7:]*adjustment


class PositionGripEnv(BalancedEnv):
    def reset(self,**kwargs):
        result=super().reset(**kwargs)
        if self.plan_available:self.residual=NativeResidual(self.scene)
        return result


def build(*args,**kwargs):
    model,env=force_build(*args,**kwargs)
    with torch.no_grad():
        unit=model.policy.action_net.scale[7:]
        old=torch.as_tensor(model.force_initial_std[7:],device=model.device)
        model.policy.log_std[:,7:].add_((unit/old).log())
        model.force_initial_std[7:]=unit.tolist()
        model.policy.reset_noise()
    return model,env
