"""Check the camera fit against known dimensions and independent views."""

from pathlib import Path

import numpy as np

from controller.demonstration.calibration.calibration import Camera, project
from controller.demonstration.calibration.geometry import View
from controller.demonstration.calibration.multiface import evaluate_multiface, fit_joint


def test_camera_fit_predicts_held_out_corners():
    expected = Camera(np.array([[600., 0., 320.], [0., 590., 240.], [0., 0., 1.]]),
                      np.zeros(5), 0., "synthetic")
    corners = np.array([[0, 0, 0], [.128, 0, 0], [.128, .089, 0], [0, .089, 0],
                        [0, 0, .04], [.128, 0, .04], [.128, .089, .04], [0, .089, .04]])
    rng = np.random.default_rng(19)
    views = []
    for index in range(10):
        rotation = rng.uniform(-.65, .65, 3)
        translation = np.array([rng.uniform(-.1, .02), rng.uniform(-.1, .01), rng.uniform(.45, .8)])
        pixels = project(corners, rotation, translation, expected)
        views.append(View(f"frame_{index}", "train" if index < 7 else "validation", Path(f"{index}.png"),
                          corners[:6], pixels[:6], corners[6:], pixels[6:]))

    camera, _ = fit_joint(views[:7], (640, 480), 500.)
    np.testing.assert_allclose(camera.matrix, expected.matrix, atol=.01)
    for view in views[7:]:
        assert max(evaluate_multiface(view, camera)["check_errors_px"]) < .01
