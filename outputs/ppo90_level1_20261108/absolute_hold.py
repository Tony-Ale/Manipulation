"""Execute the policy's decoded native target throughout its held decision.

Experimental learner interface only: native servos, bounds, arm residuals,
nominal planning and release are unchanged. No grip force or grasp is chosen.
"""
import numpy as np
from rl.actions import NativeResidual
from .grip_coordinates import GripCoordinates,FullRangeGripEnv


class AbsoluteHoldCoordinates(GripCoordinates):
    def apply(self,baseline,action):
        command=NativeResidual.apply(self,baseline,action)
        if self.absolute_active:
            command[self.actuators[7:]]=self.lower[7:]+(np.asarray(action)[7:]+1)*.5*(self.upper[7:]-self.lower[7:])
        return command


class AbsoluteHoldEnv(FullRangeGripEnv):
    coordinate_type=AbsoluteHoldCoordinates
