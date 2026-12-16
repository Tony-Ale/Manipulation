"""Finger contact geometry, grip effort and grasp generation."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from controller.acquisition import effort_bounds
from controller.finger_pads import FingerPads
from controller.grasp import pad_contacts_valid
from environment.config import load_yaml
from environment.model import HAND_NAMES, native_position_bounds
from environment.scene import Scene


def test_flat_native_pad_passes_but_45_degree_roll_and_back_contact_fail():
    scene = Scene(load_yaml('configs/environment.yaml'))
    pads = FingerPads(scene)
    settings = load_yaml('configs/controller.yaml')['ik']
    checks = []
    for finger, pad in enumerate(pads.pads):
        point, normal = pads.world(scene.data, finger)
        checks.append(pads.measure(scene.data, finger, point, pad['geom'], normal))
    assert pad_contacts_valid({'pad_contacts': checks}, settings)
    finger = 2
    point, normal = pads.world(scene.data, finger)
    axis = scene.data.xmat[pads.pads[finger]['body']].reshape(3, 3) @ pads.pads[finger]['tangent'][:, 0]
    for angle in (np.pi/4, np.pi):
        inward = Rotation.from_rotvec(axis*angle).apply(normal)
        changed = pads.measure(scene.data, finger, point, pads.pads[finger]['geom'], inward)
        assert not pad_contacts_valid({'pad_contacts': [*checks[:2], changed]}, settings)


def test_native_position_servo_conversion_matches_actual_actuator_force():
    scene = Scene(load_yaml("configs/environment.yaml"))
    low, high = native_position_bounds(scene.model, HAND_NAMES)
    scene.data.qpos[scene.hand_q] = (low + high) / 2
    mujoco.mj_forward(scene.model, scene.data)
    *_, gain, offset, lower, upper = effort_bounds(scene)
    target_effort = np.full(7, .1)
    command = (target_effort-offset)/gain
    assert np.all((command >= lower) & (command <= upper))
    scene.data.ctrl[scene.hand_u] = command
    mujoco.mj_forward(scene.model, scene.data)
    np.testing.assert_allclose(scene.data.actuator_force[scene.hand_u], target_effort, atol=1e-8)


def test_open_hand_screen_matches_swept_aperture():
    from controller.grasp import open_hand_aperture, sample_hand_geometry
    scene = Scene(load_yaml("configs/environment.yaml"))
    width = open_hand_aperture(scene)
    for angle in np.linspace(*scene.model.joint(HAND_NAMES[0]).range, 5):
        shapes, _, _ = sample_hand_geometry(scene, {'closure_samples': 2}, angle)
        assert width(angle) == shapes[0][3]


def test_ball_still_generates_grasps_for_opposing_surface_samples():
    from controller.grasp import sample_grasp_candidates
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["ball"]
    scene = Scene(config)
    settings = load_yaml("configs/controller.yaml")
    # Include nearly antipodal pairs in the finite-face branch's angular window.
    settings["ik"]["orientation_tolerance"] = .2
    candidates = list(sample_grasp_candidates(scene, settings))
    assert candidates and all("pad_fit" not in candidate for candidate in candidates)
    assert all(np.isfinite(candidate['pose']).all() for candidate in candidates)
