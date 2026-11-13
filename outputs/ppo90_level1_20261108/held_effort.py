"""Convert learned effort once per decision, then hold the native servo target.

This preserves native PD response between decisions instead of continuously
moving its equilibrium to maintain a requested torque. Initial native torque
and all limits match the original effort map. Zero action uses its exact path.
G2A uses position-target residuals with native servos (arxiv2602.20466,III-C2).
"""
import numpy as np
from rl.actions import PhaseResidual,NativeResidual
from rl.env import ResidualEnv


class HeldEffortResidual(PhaseResidual):
    def begin_action(self):
        super().begin_action()
        self.held_target=None

    def apply(self,baseline,action):
        active=np.asarray(action)[7:]!=0.
        if not self.effort_active or not np.any(active):
            return super().apply(baseline,action)
        if self.held_target is None:
            command=super().apply(baseline,action)
            self.held_target=command[self.actuators[7:]].copy()
        else:
            # Arm residuals still follow each next nominal arm command.
            command=NativeResidual.apply(self,baseline,np.r_[np.asarray(action)[:7],np.zeros(7)])
            command[self.actuators[7:][active]]=self.held_target[active]
        return command

    def requires_feedback(self,action):
        return False


class HeldEffortEnv(ResidualEnv):
    def reset(self,**kwargs):
        result=super().reset(**kwargs)
        if self.plan_available:
            self.residual=HeldEffortResidual(self.scene,
                lambda:self.controller.acquisition.started is not None)
        return result
