"""Optical tracking of a known image displacement."""

import cv2
import numpy as np

from controller.demonstration.tracking.optical_flow import flow_step


def test_tracking_recovers_translation_and_flags_texture_loss():
    frame = np.random.default_rng(3).integers(0, 255, (120, 160), dtype=np.uint8)
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, 2], [0, 1, 1]]), (160, 120))
    point = np.array([[70, 60]], dtype=np.float32)
    location, visible, _, _ = flow_step(frame, shifted, point)
    assert visible[0]
    np.testing.assert_allclose(location[0], [72, 61], atol=0.15)

    blank = np.zeros_like(frame)
    _, visible, _, _ = flow_step(blank, blank, point)
    assert not visible[0]
