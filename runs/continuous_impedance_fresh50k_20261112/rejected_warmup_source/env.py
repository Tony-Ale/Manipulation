"""Isolated continuous finger targets and firmness; reuse task and arm control."""
import numpy as np
from gymnasium import spaces

from controller.acquisition import FINGERS
from controller.finger_pads import closure_position
from rl.observations import observe
from outputs.protected_force_20261109.contact_ablation.run import ContactMeasuredEnv
from .actions import ContinuousImpedanceResidual


def closing_equilibrium(acquisition, time):
    """The existing planned closure, without contact freezing or force offsets."""
    start = acquisition.plan.demonstration.events['grasp']['start_seconds']
    elapsed = (time-start)/acquisition.duration
    fraction = float(np.clip(elapsed, 0., 1.))
    fraction = fraction*fraction*(3.-2.*fraction)
    target = acquisition.opening.copy()
    for _, joints in FINGERS:
        target[joints] = closure_position(acquisition.opening[joints],
            acquisition.touch_waypoint[joints], acquisition.touch[joints], fraction)
    extra = float(np.clip(elapsed-1., 0., 1.))
    target += extra*extra*(3.-2.*extra)*(acquisition.closing-acquisition.touch)
    return target


class ContinuousImpedanceEnv(ContactMeasuredEnv):
    """One 17-action interface throughout acquisition, transport and release.

    The existing controller still determines arm motion and phase timing. Its
    hand force target is replaced with the planned equilibrium seen by PPO.
    The impedance adapter alone refreshes finger force at physics frequency.
    """

    def __init__(self, *args, minimum_stiffness=.25, **kwargs):
        if kwargs.get('learned_force') is False:
            raise ValueError('Continuous impedance replaces analytical gripping effort')
        kwargs['learned_force'] = True
        super().__init__(*args, **kwargs)
        if self.controller_config['acquisition'].get('verification', True):
            raise ValueError('This experiment requires acquisition verification disabled')
        if self.observation_space['state'].shape != (203,):
            raise ValueError('Expected the reference 203-feature observation layout')
        self.minimum_stiffness = minimum_stiffness
        self.action_space = spaces.Box(-1., 1., (17,), dtype=np.float32)
        self.observation_space = spaces.Dict({**self.observation_space.spaces,
            'state': spaces.Box(-np.inf, np.inf, (206,), dtype=np.float32)})

    def reset(self, **kwargs):
        _, info = super().reset(**kwargs)
        # Base reset installs its historical 14-action adapter, even on failures.
        self.residual = ContinuousImpedanceResidual(self.scene,
            equilibrium=lambda: self.nominal_command[self.scene.hand_u],
            minimum_stiffness=self.minimum_stiffness)
        if self.controller is not None:
            # Keep original physics-rate phase bookkeeping; discard its replaced
            # pressure target so only the impedance adapter controls the fingers.
            original_feedback = self.controller.feedback

            def feedback(command):
                original_feedback(command)
                return command

            self.controller.feedback = feedback
        self.previous_action = np.zeros(17)
        return self._augment(observe(self)), info

    def _prepare_command(self):
        super()._prepare_command()
        controller = self.controller
        if (controller.release is None and controller.source_time >=
                controller.plan.demonstration.events['grasp']['start_seconds']):
            self.nominal_command[self.scene.hand_u] = closing_equilibrium(
                controller.acquisition, controller.source_time)

