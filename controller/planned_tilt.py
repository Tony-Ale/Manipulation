"""Track the carried object centre and planned tilt during execution."""
import numpy as np
from mink.tasks.task import Task


def skew(vector):
    x, y, z = vector
    return np.array(((0., -z, y), (z, 0., -x), (-y, x, 0.)))


class PlannedTiltTask(Task):
    def __init__(self, wrist, object_pose, settings):
        super().__init__(cost=np.repeat((settings["position_cost"], settings["orientation_cost"]), 3))
        rotation = wrist[:3, :3]
        self.centre = rotation.T @ (object_pose[:3, 3] - wrist[:3, 3])
        self.up = rotation.T @ object_pose[:3, 2]
        self.target_up = object_pose[:3, 2].copy()
        self.target_centre = None

    def set_target(self, wrist):
        rotation = wrist.rotation().as_matrix()
        self.target_up = rotation @ self.up
        self.target_centre = wrist.translation() + rotation @ self.centre

    def _frame(self, configuration):
        frame = configuration.get_transform_frame_to_world("grasp", "site")
        return frame.rotation().as_matrix(), frame.translation()

    def compute_error(self, configuration):
        rotation, translation = self._frame(configuration)
        centre_error = translation + rotation @ self.centre - self.target_centre
        return np.r_[centre_error, rotation @ self.up - self.target_up]

    def compute_jacobian(self, configuration):
        rotation, _ = self._frame(configuration)
        linear, angular = np.split(configuration.get_frame_jacobian("grasp", "site"), 2)
        centre = rotation @ (linear - skew(self.centre) @ angular)
        up = -rotation @ skew(self.up) @ angular
        return np.vstack((centre, up))
