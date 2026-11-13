"""Full-native-range gripping coordinates; retain nominal residual execution.

The Gaussian describes the physical target at the first controller tick. Its
relative residual is then held as before while the nominal controller advances.
This changes learning coordinates, not the grasp planner or native actuator.
"""
import numpy as np
import torch
from rl.actions import NativeResidual,PhaseResidual
from .delta_position import DeltaPositionPolicy
from .position_grip import PositionGripEnv


class FullRangeGripPolicy(DeltaPositionPolicy):
    def set_phase(self,observation):
        super().set_phase(observation)
        # Physical exploration unit = native joint friction / native servo gain.
        # Whole-range coordinates avoid the one-sided nominal-endpoint spans.
        gain=2*self.delta_scale/self.action_net.scale[7:]*self.force_log_noise_adjustment.exp()
        self.action_dist.phase_gain[:,7:]=torch.where(self.active_grip,gain,self.action_dist.phase_gain[:,7:])

    def native_mean(self,mean):
        extent=self.native_upper-self.native_lower
        target=(self.current_fingers+mean[:,7:].clamp(-1.,1.)*extent).clamp(self.native_lower,self.native_upper)
        absolute=2*(target-self.native_lower)/extent-1
        return torch.cat((mean[:,:7],torch.where(self.active_grip,absolute,mean[:,7:])),dim=1)


class GripCoordinates(PhaseResidual):
    def __init__(self,scene,acquired,gripping):
        self.gripping=gripping
        super().__init__(scene,acquired)

    def begin_action(self):
        self.absolute_active=bool(self.gripping())
        self.relative_fingers=None

    def apply(self,baseline,action):
        if not self.absolute_active:
            return NativeResidual.apply(self,baseline,action)
        if self.relative_fingers is None:
            NativeResidual.apply(self,baseline,action)  # Reuse native validation.
            a=np.asarray(action)[7:]
            target=self.lower[7:]+(a+1)*.5*(self.upper[7:]-self.lower[7:])
            centre=np.asarray(baseline)[self.actuators[7:]].clip(self.lower[7:],self.upper[7:])
            delta=target-centre
            span=np.where(delta>=0.,self.upper[7:]-centre,centre-self.lower[7:])
            self.relative_fingers=np.divide(delta,span,out=np.zeros(7),where=span>0.).clip(-1,1)
        relative=np.asarray(action).copy();relative[7:]=self.relative_fingers
        return NativeResidual.apply(self,baseline,relative)

    def requires_feedback(self,action):return False


class FullRangeGripEnv(PositionGripEnv):
    coordinate_type=GripCoordinates

    def reset(self,**kwargs):
        result=super().reset(**kwargs)
        if self.plan_available:
            release=self.controller.plan.demonstration.events['release']['start_seconds']
            self.residual=self.coordinate_type(self.scene,
                lambda:self.controller.acquisition.started is not None,
                lambda:self.controller.acquisition.started is not None and self.command_time<release)
        return result
