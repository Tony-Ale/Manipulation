"""Joint-target residuals bounded only by the native position-actuator model."""

import mujoco
import numpy as np

from environment.model import ARM_NAMES, HAND_NAMES, native_position_bounds


class NativeResidual:
    """Map normalized arm/finger corrections around the controller's command.

    Zero preserves the command applied by Scene; +/-1 reaches the intersection
    of native joint and actuator ranges. These are not collision-free bounds.
    """

    def __init__(self, scene):
        names = ARM_NAMES + HAND_NAMES
        self.actuators = np.array([scene.model.actuator(name).id for name in names])
        self.lower, self.upper = native_position_bounds(scene.model, names)

    def apply(self, baseline, action):
        """Scale each residual toward its native endpoint, never a hand-tuned cap."""
        return self._position_command(baseline, self._validated(action), slice(None))

    def _validated(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != self.lower.shape or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("Expected 14 finite residual actions in [-1, 1]")
        return action

    def _position_command(self, baseline, action, joints):
        ids, lower, upper = self.actuators[joints], self.lower[joints], self.upper[joints]
        action = action[joints]
        command = np.asarray(baseline, dtype=float).copy()
        # Native clipping also removes round-off at a joint endpoint, as Scene does.
        centre = np.clip(command[ids], lower, upper)
        scale = np.where(action >= 0, upper - centre, centre - lower)
        command[ids] = np.clip(centre + action * scale, lower, upper)
        return command

    def requires_feedback(self, action):
        """Position residuals need no extra physics-rate effort refresh."""
        return False


class FingerEffortResidual(NativeResidual):
    """Invert native affine finger servos; preserve arm mapping and zero commands.

    MuJoCo force generation: https://mujoco.readthedocs.io/en/stable/computation/index.html#force-generation
    Effort is refreshed at physics rate by ResidualEnv; native gains and force
    limits are unchanged. This is our residual interface, not an ORION method.
    """

    def __init__(self, scene):
        super().__init__(scene)
        self.data = scene.data
        self.hand = slice(len(ARM_NAMES), None)
        model = scene.model
        ids = self.actuators[self.hand]
        joints = model.actuator_trnid[ids, 0]
        unit_gears = np.zeros((len(ids), 6))
        unit_gears[:, 0] = 1
        # This inversion is deliberately limited to the native one-servo-per-joint hand.
        if (np.any(model.actuator_trntype[ids] != mujoco.mjtTrn.mjTRN_JOINT)
                or np.any(model.actuator_gaintype[ids] != mujoco.mjtGain.mjGAIN_FIXED)
                or np.any(model.actuator_biastype[ids] != mujoco.mjtBias.mjBIAS_AFFINE)
                or np.any(model.actuator_dyntype[ids] != mujoco.mjtDyn.mjDYN_NONE)
                or not np.array_equal(model.actuator_gear[ids], unit_gears)
                or any(np.count_nonzero(model.actuator_trnid[:, 0] == j) != 1 for j in joints)):
            raise ValueError("Effort adapter requires independent unit-gear affine joint servos")
        self.qpos = model.jnt_qposadr[joints]
        self.qvel = model.jnt_dofadr[joints]
        self.gain = model.actuator_gainprm[ids, 0].copy()
        self.bias = model.actuator_biasprm[ids, :3].copy()
        if np.any(self.gain <= 0):
            raise ValueError("Effort adapter requires positive native gains")
        self.force_lower = np.full(len(ids), -np.inf)
        self.force_upper = np.full(len(ids), np.inf)
        for limited, ranges in ((model.actuator_forcelimited[ids], model.actuator_forcerange[ids]),
                                (model.jnt_actfrclimited[joints], model.jnt_actfrcrange[joints])):
            mask = limited.astype(bool)
            self.force_lower[mask] = np.maximum(self.force_lower[mask], ranges[mask, 0])
            self.force_upper[mask] = np.minimum(self.force_upper[mask], ranges[mask, 1])
        if (not np.isfinite([self.force_lower, self.force_upper]).all()
                or np.any(self.force_lower >= self.force_upper)):
            raise ValueError("Effort adapter requires finite native force ranges")

    def effort(self, command):
        """Predict joint actuator effort at the current state, before dynamics evolve."""
        return self._effort(np.asarray(command)[self.actuators[self.hand]], self._bias())

    def _effort(self, targets, bias):
        return np.clip(self.gain * targets + bias, self.force_lower, self.force_upper)

    def _bias(self):
        return (self.bias[:, 0] + self.bias[:, 1] * self.data.qpos[self.qpos]
                + self.bias[:, 2] * self.data.qvel[self.qvel])

    def effort_label(self, nominal, desired):
        """Return the teacher action and the available effort change in each direction."""
        ids = self.actuators[self.hand]
        lower, upper = self.lower[self.hand], self.upper[self.hand]
        bias = self._bias()
        center = self._effort(np.clip(nominal[ids], lower, upper), bias)
        negative = center - self._effort(lower, bias)
        positive = self._effort(upper, bias) - center
        delta = self._effort(desired[ids], bias) - center
        span = np.where(delta >= 0., positive, negative)
        action = np.divide(delta, span, out=np.zeros_like(delta), where=span > 0.)
        return np.clip(action, -1., 1.), negative, positive

    def apply(self, baseline, action):
        action = self._validated(action)
        command = self._position_command(baseline, action, slice(0, self.hand.start))
        action = action[self.hand]
        active = action != 0
        lower, upper = self.lower[self.hand], self.upper[self.hand]
        centre = np.clip(np.asarray(baseline)[self.actuators[self.hand]], lower, upper)
        command[self.actuators[self.hand]] = centre
        if not np.any(active):
            return command
        bias = self._bias()
        nominal = self._effort(centre, bias)
        lo = self._effort(lower, bias)
        hi = self._effort(upper, bias)
        desired = nominal + action * np.where(action >= 0, hi - nominal, nominal - lo)
        targets = np.clip((desired - bias) / self.gain, lower, upper)
        # If effort cannot change in this direction, retain the saturated command.
        # Recentring it gratuitously would alter its later response during the hold.
        changed = active & (desired != nominal)
        ids = self.actuators[self.hand][changed]
        command[ids] = targets[changed]
        return command

    def requires_feedback(self, action):
        """Recompute nonzero finger-effort targets as the native servo state changes."""
        return bool(np.any(np.asarray(action)[self.hand]))


class PhaseResidual(FingerEffortResidual):
    """Position acquisition, then learned effort; latch units for a whole action."""

    def __init__(self, scene, acquired):
        super().__init__(scene)
        self.acquired = acquired
        self.begin_action()

    def begin_action(self):
        self.effort_active = bool(self.acquired())

    def apply(self, baseline, action):
        if self.effort_active:
            return super().apply(baseline, action)
        return NativeResidual.apply(self, baseline, action)

    def requires_feedback(self, action):
        return self.effort_active and super().requires_feedback(action)
