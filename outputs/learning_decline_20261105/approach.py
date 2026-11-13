"""Preserve neural grasps; avoid the object on feasible open-hand approaches."""
from unittest.mock import patch

import controller.reaching as reaching
from rl.env import ResidualEnv


class SafeApproachEnv(ResidualEnv):
    def reset(self, **kwargs):
        self.approach_checks = []
        original_connect = reaching.connect_path

        def connect(start, goal, geometry, settings):
            # Free-space segments already include the object. Only the unchecked
            # final segment needs this check; an intended-contact endpoint keeps
            # its original handling rather than changing grasp-quality criteria.
            if not geometry.obstacles.intersection(geometry.scene.object_geoms):
                strict = reaching.ReachGeometry(geometry.scene, geometry.resolution)
                clear_endpoints = strict.valid(start) and strict.valid(goal)
                self.approach_checks.append(dict(clear_endpoints=clear_endpoints))
                if clear_endpoints:
                    path = original_connect(start, goal, strict, settings)
                    self.approach_checks[-1]['waypoints'] = len(path)
                    return path
            return original_connect(start, goal, geometry, settings)

        with patch.object(reaching, 'connect_path', connect):
            return super().reset(**kwargs)

    def _info(self, *args, **kwargs):
        info = super()._info(*args, **kwargs)
        info['approach_checks'] = self.approach_checks
        return info
