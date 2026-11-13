"""Continuous finger equilibrium and firmness through the native servo interface."""
import numpy as np

from rl.actions import FingerEffortResidual, NativeResidual


FINGER_JOINTS = np.array([0, 0, 0, 1, 1, 2, 2])


class ContinuousImpedanceResidual(FingerEffortResidual):
    """17 actions: native arm targets, finger equilibria and three stiffnesses.

    The optional provider returns seven equilibrium angles without gravity or
    preload offsets. Gains alter the command law, never the simulator model.
    A held action uses current joint state and native bias compensation at every
    physics step. Native velocity damping and all native limits remain active.
    """

    def __init__(self, scene, equilibrium=None, *, minimum_stiffness=.25):
        super().__init__(scene)
        if (not np.isfinite(minimum_stiffness)
                or not 0. < minimum_stiffness < 1.):
            raise ValueError('Minimum stiffness fraction must be between zero and one')
        self.equilibrium = equilibrium
        self.minimum_stiffness = float(minimum_stiffness)
        self.log_minimum_stiffness = float(np.log(minimum_stiffness))
        self.stiffness = -self.bias[:, 1]
        if np.any(self.stiffness <= 0.) or np.any(self.bias[:, 2] > 0.):
            raise ValueError('Continuous impedance requires restoring native PD servos')

    @staticmethod
    def _action(action):
        action = np.asarray(action, dtype=float)
        if (action.shape != (17,) or not np.isfinite(action).all()
                or np.any(np.abs(action) > 1.)):
            raise ValueError('Expected 17 finite residual actions in [-1, 1]')
        return action

    def stiffness_scales(self, action):
        """Log interpolation: default endpoints .25 and 1, neutral action .5.

        The positive lower fraction is an experiment setting, not a robot limit.
        Separate finger scales allow one contacting finger to yield independently.
        """
        return self._scales(self._action(action))

    def _scales(self, action):
        return np.exp(.5*(1.-action[14:])*self.log_minimum_stiffness)

    def _targets(self, baseline, action):
        nominal = baseline
        if self.equilibrium is not None:
            equilibrium = np.asarray(self.equilibrium(), dtype=float)
            if equilibrium.shape != (7,) or not np.isfinite(equilibrium).all():
                raise ValueError('Equilibrium provider must return seven finite angles')
            nominal = np.asarray(baseline, dtype=float).copy()
            nominal[self.actuators[7:]] = equilibrium
        return NativeResidual.apply(self, nominal, action[:14])

    def equilibrium_targets(self, baseline, action):
        return self._targets(baseline, self._action(action))[self.actuators[7:]]

    def _desired(self, targets, scales):
        # qfrc_bias is the native gravity/Coriolis bias, not an extra force model.
        return (self.data.qfrc_bias[self.qvel]
                + self.stiffness*scales[FINGER_JOINTS]
                * (targets-self.data.qpos[self.qpos])
                + self.bias[:, 2]*self.data.qvel[self.qvel])

    def desired_effort(self, baseline, action):
        """Unclipped request for diagnostics; apply() enforces native limits."""
        action = self._action(action)
        return self._desired(self._targets(baseline, action)[self.actuators[7:]],
                             self._scales(action))

    def apply(self, baseline, action):
        action = self._action(action)
        command = self._targets(baseline, action)
        desired = self._desired(command[self.actuators[7:]], self._scales(action))
        desired = np.clip(desired, self.force_lower, self.force_upper)
        command[self.actuators[7:]] = np.clip((desired-self._bias())/self.gain,
                                            self.lower[7:], self.upper[7:])
        return command

    def requires_feedback(self, action):
        self._action(action)
        return True
