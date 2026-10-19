"""Joint-target residuals bounded only by the native position-actuator model."""

import numpy as np

from environment.model import ARM_NAMES, HAND_NAMES


class NativeResidual:
    """Map normalized arm/finger corrections around the controller's command.

    Zero preserves the command applied by Scene; +/-1 reaches the intersection
    of native joint and actuator ranges. These are not collision-free bounds.
    """

    def __init__(self, scene):
        names = ARM_NAMES + HAND_NAMES
        self.actuators = np.array([scene.model.actuator(name).id for name in names])
        joints = [scene.model.joint(name) for name in names]
        actuators = [scene.model.actuator(name) for name in names]
        if not all(j.limited[0] and a.ctrllimited[0] for j, a in zip(joints, actuators)):
            raise ValueError("Residual targets require native joint and control ranges")
        self.lower = np.maximum([j.range[0] for j in joints], [a.ctrlrange[0] for a in actuators])
        self.upper = np.minimum([j.range[1] for j in joints], [a.ctrlrange[1] for a in actuators])
        if np.any(self.lower >= self.upper):
            raise ValueError("Native joint/control ranges have no usable intersection")

    def apply(self, baseline, action):
        """Scale each residual toward its native endpoint, never a hand-tuned cap."""
        action = np.asarray(action, dtype=float)
        if action.shape != self.lower.shape or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("Expected 14 finite residual actions in [-1, 1]")
        command = np.asarray(baseline, dtype=float).copy()
        # Native clipping also removes round-off at a joint endpoint, as Scene does.
        centre = np.clip(command[self.actuators], self.lower, self.upper)
        scale = np.where(action >= 0, self.upper - centre, centre - self.lower)
        command[self.actuators] = np.clip(centre + action * scale, self.lower, self.upper)
        return command
