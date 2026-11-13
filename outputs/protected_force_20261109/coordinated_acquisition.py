"""Private full-rank finger coordinates derived from the selected grasp."""
import numpy as np

from rl.actions import PhaseResidual
from .terminal_failure50k import TerminalEnv


FINGER_JOINTS = (slice(0, 3), slice(3, 5), slice(5, 7))
CLOSURE_COORDINATES = (0, 3, 5)
COORDINATE_SCALE = np.sqrt([3., 3., 3., 2., 2., 2., 2.])


def finger_basis(direction):
    """Three closure axes and four orthogonal shape axes in seven coordinates."""
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (7,) or not np.isfinite(direction).all():
        raise ValueError('Expected seven finite closing-direction coordinates')
    basis = np.eye(7)
    for joints in FINGER_JOINTS:
        vector = direction[joints]
        length = np.linalg.norm(vector)
        if length <= np.finfo(float).eps:
            continue
        closing = vector/length
        if len(vector) == 2:
            block = np.column_stack((closing, [-closing[1], closing[0]]))
        else:
            canonical = np.eye(3)[np.argmin(np.abs(closing))]
            shape = canonical-closing*np.dot(closing, canonical)
            shape /= np.linalg.norm(shape)
            block = np.column_stack((closing, shape, np.cross(closing, shape)))
        basis[joints, joints] = block
    return basis


class CoordinatedResidual(PhaseResidual):
    def __init__(self, scene, acquisition, nominal):
        self.nominal = nominal
        self.closing = np.asarray(acquisition.closing, dtype=float).copy()
        self.basis = np.eye(7)
        self.closing_action = np.zeros(7)
        # Cover the entire original joint-action box in rotated coordinates.
        # Policy position means/noise use the reciprocal scale, preserving
        # normalized native-action units before the asymmetric joint map.
        self.coordinate_scale = COORDINATE_SCALE.copy()
        super().__init__(scene, acquired=lambda: acquisition.started is not None)

    def begin_action(self):
        super().begin_action()
        if not self.effort_active:
            center = np.clip(self.nominal()[self.actuators[7:]], self.lower[7:], self.upper[7:])
            delta = np.clip(self.closing, self.lower[7:], self.upper[7:])-center
            room = np.where(delta >= 0., self.upper[7:]-center, center-self.lower[7:])
            # Invert the existing asymmetric native map. A positive closure
            # coordinate then moves directly toward the generated closing pose.
            self.closing_action = np.divide(delta, room, out=np.zeros(7), where=room > 0.)
            self.basis = finger_basis(self.closing_action)

    def _action(self, action):
        value = np.asarray(action, dtype=float)
        if value.shape != (14,) or not np.isfinite(value).all() or np.any(np.abs(value) > 1.):
            raise ValueError('Expected 14 finite residual actions in [-1, 1]')
        return value.copy()

    def coordinates_to_joint(self, action):
        mapped = self._action(action)
        if not self.effort_active:
            mapped[7:] = np.clip(self.basis @ (self.coordinate_scale * mapped[7:]), -1., 1.)
        return mapped

    def joint_to_coordinates(self, action):
        """Represent any native joint action within the coordinate-action box."""
        mapped = self._action(action)
        if not self.effort_active:
            mapped[7:] = np.clip((self.basis.T @ mapped[7:]) / self.coordinate_scale, -1., 1.)
        return mapped

    def apply(self, baseline, action):
        return super().apply(baseline, self.coordinates_to_joint(action))


class CoordinatedEnv(TerminalEnv):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        if self.plan_available:
            self.residual = CoordinatedResidual(self.scene, self.controller.acquisition,
                                                lambda: self.nominal_command)
        return result

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        if isinstance(self.residual, CoordinatedResidual):
            # Keep the protected force policy's input units at the handoff.
            # Internal held actions remain coordinates for servo refreshes.
            observation['state'][105:119] = self.residual.coordinates_to_joint(self.previous_action)
        return observation, reward, terminated, truncated, info
