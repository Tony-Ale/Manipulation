"""Recover the carton pose when one tracked corner is wrong."""

from pathlib import Path

import numpy as np
import pytest

from controller.demonstration.reconstruction.pose import cuboid, project, solve, transform
from controller.demonstration.reconstruction.run import run


def test_pose_recovery_rejects_mistracked_corner():
    camera = (np.array([[1100., 0, 640], [0, 1120, 360], [0, 0, 1]]), np.zeros(5))
    expected = transform(np.array([0.4, -0.3, 0.1]), np.array([-0.05, -0.03, 0.8]))
    corners = cuboid([0.128, 0.089, 0.04])[[0, 1, 2, 3, 7, 6]]
    pixels = project(expected, corners, camera)
    pixels[-1] += [90, -80]

    fit = solve(corners, pixels, camera)
    assert fit["valid"]
    assert fit["inliers"] == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(fit["matrix"], expected, atol=1e-5)


def test_render_checks_original_video_and_numerical_run_checks_measured_inputs(tmp_path):
    data = Path(__file__).resolve().parents[1] / "data"
    observations = data / "demonstration/tracking/observations.json"
    camera = data / "demonstration/calibration/camera.json"
    reference = data / "annotations/container.json"
    labels = tmp_path / "data/annotations/tracking.json"
    labels.parent.mkdir(parents=True)
    original = (data / "annotations/tracking.json").read_bytes()
    labels.write_bytes(original)
    video = tmp_path / "Humaniod project/pilot.mp4"
    video.parent.mkdir()
    video.write_bytes(b"different pilot")
    output = tmp_path / "reconstruction"

    with pytest.raises(ValueError, match="Video changed"):
        run(observations, camera, labels, reference, output)
    labels.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="Tracked points do not match"):
        run(observations, camera, labels, reference, output, render=False)
    assert not output.exists()
