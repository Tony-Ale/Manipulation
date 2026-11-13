"""Isolated acquisition/transport objective; no controller or task changes.

Each new term has a unit whole-episode budget, an experimental weight rather
than a literature constant. Sample completed policy intervals, including short
terminal intervals. Existing grasp, slip, collision and terminal terms remain.
"""
import numpy as np

from controller.warp import pose_similarity
from .observations import ContactInputEnv


REWARD_KEYS = ('acquisition_upright', 'direct_transport')


def task_terms(*, tilt_degrees, upright_degrees, transport, picked,
               released, fraction):
    values = (tilt_degrees, upright_degrees, transport, fraction)
    if not np.isfinite(values).all() or upright_degrees <= 0 or fraction < 0:
        raise ValueError('Invalid physical reward measurements')
    if not 0 <= transport <= 1 or tilt_degrees < 0:
        raise ValueError('Reward measurements outside their physical bounds')
    # Current tilt, not angular speed or maximum-ever tilt: recovery removes
    # the cost, and upright upward translation never incurs a tilt penalty.
    tilt = tilt_degrees / (upright_degrees + tilt_degrees)
    return dict(acquisition_upright=-fraction*tilt if not picked and not released else 0.,
                direct_transport=fraction*transport if picked and not released else 0.)


class TaskRewardEnv(ContactInputEnv):
    def _advance(self, command):
        # _prepare_command advances the cached target before step() returns.
        # Retain the target belonging to the last executed tick, not the next.
        self._executed_object_target = self.target_object.copy()
        return super()._advance(command)

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        terms = dict.fromkeys(REWARD_KEYS, 0.)
        if self.plan_available and self.executed_control_steps:
            terms = task_terms(
                tilt_degrees=info['metrics']['tilt_degrees'],
                upright_degrees=self.environment_config['evaluation']['upright_degrees'],
                transport=pose_similarity(self.scene.pose('carton'), self._executed_object_target,
                    np.linalg.norm(self.scene.parameters['carton_size']),
                    ignore_rotation=self.scene.geometry.kind == 'ball'),
                picked=self.holding_failure.picked,
                released=self.holding_failure.release_started,
                fraction=self.executed_control_steps/self.horizon_steps)
        assert not set(terms).intersection(info['reward_terms'])
        return observation, reward+sum(terms.values()), terminated, truncated, {
            **info, 'reward_terms': {**info['reward_terms'], **terms}}
