"""Measured-contact input ablation with the unchanged task reward and actions."""

from gymnasium import spaces
import numpy as np

from outputs.protected_force_20261109.contact_mechanics.metrics import (
    PATCH_DIM, measure_patch_features,
)
from outputs.protected_force_20261109.ik_continuity.train200k import TrainingEnv


class ContactInputEnv(TrainingEnv):
    """Append native contact measurements once per returned policy observation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Dict({**self.observation_space.spaces,
            'contact_patch': spaces.Box(-np.inf, np.inf, (PATCH_DIM,), dtype=np.float32)})

    def _augment(self, observation):
        features = (measure_patch_features(self.scene, self.controller.plan.grasp,
                        self.controller_config['ik']['position_tolerance'])
                    if self.plan_available else np.zeros(PATCH_DIM))
        return {**observation, 'contact_patch': np.asarray(features, dtype=np.float32)}

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        return self._augment(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        return self._augment(observation), reward, terminated, truncated, info
