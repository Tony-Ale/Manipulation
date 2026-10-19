"""Physical progress and exact discounted reward contracts, without policy training."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rl.reward import (potential, potential_terms, pose_similarity, shaped_reward,
                       stage_scores, thumb_and_finger_contact, validate_reward_settings)


@pytest.fixture
def settings():
    return {"success": 1., "shaping_scale": .1, "reach_weight": .1,
            "grasp_weight": .35, "transport_weight": .7, "placement_weight": 1.}


@pytest.fixture
def geometry():
    """Synthetic poses isolate reward semantics; these are not simulated trials."""
    poses = {name: np.eye(4) for name in ("carton", "container", "grasp")}
    poses["carton"][:3, 3] = [.2, 0, .02]
    poses["grasp"] = poses["carton"].copy()
    poses["grasp"][0, 3] += .2
    target = poses["carton"].copy()
    target[2, 3] += .1
    forces = {}
    metrics = {"inside": False, "supported": False, "released": True,
               "linear_speed": 0., "angular_speed": 0., "tilt_degrees": 0.}
    scene = SimpleNamespace(
        parameters={"carton_size": [.128, .089, .04]},
        config={"evaluation": {"linear_speed": .01, "angular_speed": .05,
                                "upright_degrees": 10., "stable_seconds": 1.}},
        observe=lambda: {**poses, "forces": forces}, metrics=lambda: metrics)
    plan = SimpleNamespace(grasp={"object_to_hand": np.eye(4)},
                           demonstration=SimpleNamespace(times=np.array([0., 5., 10.])),
                           object_poses=np.array([poses["carton"].copy(), target, target]))
    return scene, plan, poses, forces, metrics


def make_contact(forces):
    forces.update(right_hand_thumb_2_link_collision=1., right_hand_index_1_link_collision=1.)


def test_approach_has_feedback_before_any_grasp_window(geometry, settings):
    scene, plan, poses, _, _ = geometry
    before = potential(scene, plan, 0., settings)
    poses["grasp"][0, 3] -= .1
    after = potential(scene, plan, 0., settings)
    assert after > before > 0
    assert shaped_reward(before, after, False, False, .998, settings)[0] > 0


@pytest.mark.parametrize("forces,expected", [
    ({}, False), ({"right_hand_palm_collision": 2.}, False),
    ({"right_hand_index_1_link_collision": 1.}, False),
    ({"right_hand_thumb_2_link_collision": 0., "right_hand_middle_1_link_collision": 1.}, False),
    ({"right_hand_thumb_2_link_collision": 1., "right_hand_middle_1_link_collision": 1.}, True),
])
def test_contact_proxy_requires_thumb_and_finger_force(forces, expected):
    assert thumb_and_finger_contact({"forces": forces}) is expected


def test_acquisition_and_loss_have_opposite_reward_signs(geometry, settings):
    scene, plan, _, forces, _ = geometry
    before = potential(scene, plan, 0., settings)
    make_contact(forces)
    after = potential(scene, plan, 0., settings)
    assert after > before
    assert shaped_reward(before, after, False, False, .998, settings)[0] > 0
    assert shaped_reward(after, before, False, False, .998, settings)[0] < 0


def test_demonstrated_lift_is_preferred_to_staying_on_table(geometry, settings):
    scene, plan, poses, forces, _ = geometry
    make_contact(forces)
    on_table = potential(scene, plan, 5., settings)
    poses["carton"][2, 3] += .1
    poses["grasp"][2, 3] += .1
    lifted = potential(scene, plan, 5., settings)
    assert lifted > on_table
    assert lifted == pytest.approx(settings["transport_weight"])


def test_support_release_and_stability_outrank_demo_hover(geometry, settings):
    scene, plan, _, forces, metrics = geometry
    make_contact(forces)
    hovering = potential(scene, plan, 10., settings)
    metrics.update(inside=True, supported=True, released=False)
    supported = potential(scene, plan, 10., settings)
    assert supported > hovering
    forces.clear()
    metrics["released"] = True
    released = potential(scene, plan, 10., settings)
    stable = potential(scene, plan, 10., settings, stable_seconds=1.)
    assert supported < released < stable
    assert stable == pytest.approx(settings["placement_weight"])
    # No bonus from a scheduled release; unchanged state/clamped demo give the same score.
    assert potential(scene, plan, 20., settings) == released


def test_hover_or_outside_cannot_activate_placement(geometry, settings):
    scene, plan, _, _, metrics = geometry
    for inside, supported in ((True, False), (False, True), (False, False)):
        metrics.update(inside=inside, supported=supported)
        terms = potential_terms(scene, plan, 10., stable_seconds=1.)
        assert stage_scores(terms, settings)["placement"] == 0


def test_motion_and_tilt_reduce_settling_progress(geometry, settings):
    scene, plan, _, _, metrics = geometry
    metrics.update(inside=True, supported=True)
    still = potential(scene, plan, 10., settings)
    for name in ("linear_speed", "angular_speed", "tilt_degrees"):
        metrics[name] = 1.
        assert potential(scene, plan, 10., settings) < still
        metrics[name] = 0.


def test_pose_similarity_is_bounded_and_frame_invariant():
    actual, desired = np.eye(4), np.eye(4)
    assert pose_similarity(actual, desired, .1) == pytest.approx(1.)
    actual[0, 3] = .2
    actual[:3, :3] = Rotation.from_euler("z", .5).as_matrix()
    before = pose_similarity(actual, desired, .1)
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", [.3, -.2, .8]).as_matrix()
    transform[:3, 3] = [1., 2., 3.]
    assert 0 < before < 1
    assert pose_similarity(transform @ actual, transform @ desired, .1) == pytest.approx(before)


@pytest.mark.parametrize("gamma", [.99, .998, 1.])
@pytest.mark.parametrize("success", [False, True])
def test_discounted_return_preserves_terminal_objective(gamma, success, settings):
    rng = np.random.default_rng(8)
    paths = [np.r_[.05, rng.uniform(0, 1, 1609)], np.full(1610, .05)]
    returns = []
    for path in paths:
        rewards = [shaped_reward(path[i], path[i + 1], success, i == len(path) - 2,
                                 gamma, settings)[0] for i in range(len(path) - 1)]
        returns.append(np.dot(gamma ** np.arange(len(rewards)), rewards))
    expected = -settings["shaping_scale"] * .05 + gamma ** 1608 * success
    np.testing.assert_allclose(returns, expected, atol=1e-12, rtol=0)


def test_only_actual_terminal_success_receives_success_bonus(settings):
    for terminated, success, expected in ((False, True, 0.), (True, False, 0.), (True, True, 1.)):
        _, terms = shaped_reward(.8, 1., success, terminated, .998, settings)
        assert terms["success"] == expected
        assert terms["effective_next_potential"] == (0 if terminated else 1.)
    settings["shaping_scale"] = 0.
    assert shaped_reward(.8, 1., False, True, .998, settings)[0] == 0


def test_invalid_progress_settings_are_rejected(settings):
    validate_reward_settings(settings)
    for value in (-1, float("nan"), True, settings["reach_weight"]):
        with pytest.raises(ValueError):
            validate_reward_settings({**settings, "grasp_weight": value})
    with pytest.raises(ValueError):
        shaped_reward(0., 0., False, False, 1.1, settings)
