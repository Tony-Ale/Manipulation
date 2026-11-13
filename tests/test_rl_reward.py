"""Physical progress and exact discounted reward contracts, without policy training."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from controller.warp import PoseTrajectory

from rl.reward import (potential, potential_terms, pose_similarity, shaped_reward,
                       stage_scores, grasp_quality, grasp_components, grasp_objective, validate_reward_settings)
from rl.grasp import empty_grasp_feedback
from environment.scene import thumb_and_finger_contact


@pytest.fixture
def settings():
    return {"success": 1., "shaping_scale": .1, "reach_weight": .1,
            "grasp_weight": .35, "transport_weight": .7, "placement_weight": 1., "collision_weight": 0.,
            "secure_grasp_weight": .05, "contact_loss_weight": .1}


@pytest.fixture
def geometry():
    """Synthetic poses isolate reward semantics; these are not simulated trials."""
    poses = {name: np.eye(4) for name in ("carton", "container", "grasp")}
    poses["carton"][:3, 3] = [.2, 0, .02]
    poses["grasp"] = poses["carton"].copy()
    poses["grasp"][0, 3] += .2
    target = poses["carton"].copy()
    target[2, 3] += .1
    forces = empty_grasp_feedback()
    metrics = {"inside": False, "supported": False, "released": True,
               "linear_speed": 0., "angular_speed": 0., "tilt_degrees": 0.}
    scene = SimpleNamespace(
        geometry=SimpleNamespace(kind="carton"),
        parameters={"carton_size": [.128, .089, .04]},
        config={"evaluation": {"linear_speed": .01, "angular_speed": .05,
                                "upright_degrees": 10., "stable_seconds": 1.}},
        observe=lambda: {**poses, "forces": {}}, metrics=lambda observation=None: metrics, feedback=forces)
    plan = SimpleNamespace(grasp={"object_to_hand": np.eye(4)},
                           demonstration=SimpleNamespace(times=np.array([0., 5., 10.])),
                           object_poses=np.array([poses["carton"].copy(), target, target]))
    plan.object_trajectory = PoseTrajectory(plan.demonstration.times, plan.object_poses)
    return scene, plan, poses, forces, metrics


def make_contact(geometry):
    _, _, poses, feedback, _ = geometry
    poses["grasp"][:] = poses["carton"]
    feedback["alignment"][:] = 1.
    feedback["contacts"][:] = 1.
    feedback["pad_approach"][:] = 1.
    feedback["load_support"] = 1.
    feedback["inner_load"][:] = 1.


def test_ball_transport_score_has_no_arbitrary_orientation_target(geometry):
    scene, plan, poses, _, _ = geometry
    scene.geometry.kind = "ball"
    before = potential_terms(scene, plan, 0., grasp_feedback=scene.feedback)["transport"]
    poses["carton"][:3, :3] = Rotation.from_euler("xyz", [60, 35, 110], degrees=True).as_matrix()
    assert potential_terms(scene, plan, 0., grasp_feedback=scene.feedback)["transport"] == pytest.approx(before)


def test_approach_has_feedback_before_any_grasp_window(geometry, settings):
    scene, plan, poses, _, _ = geometry
    before = potential(scene, plan, 0., settings, grasp_feedback=scene.feedback)
    poses["grasp"][0, 3] -= .1
    scene.feedback["pad_approach"][:] = .5
    after = potential(scene, plan, 0., settings, grasp_feedback=scene.feedback)
    assert after > before >= 0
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
    before = potential(scene, plan, 0., settings, grasp_feedback=scene.feedback)
    make_contact(geometry)
    after = potential(scene, plan, 0., settings, grasp_feedback=scene.feedback)
    assert after > before
    assert shaped_reward(before, after, False, False, .998, settings)[0] > 0
    assert shaped_reward(after, before, False, False, .998, settings)[0] < 0


def test_pose_contact_and_slip_each_affect_grasp_quality(geometry):
    scene, _, _, feedback, _ = geometry
    make_contact(geometry)
    stable = grasp_quality(feedback, scene.config["evaluation"])
    assert stable == pytest.approx(1.)
    feedback['alignment'][2] = 0.
    feedback['contacts'][2] = 0.
    feedback['pad_approach'][2] = 0.
    assert grasp_quality(feedback, scene.config["evaluation"]) == pytest.approx(2/9)
    feedback['alignment'][:] = 1.
    feedback['contacts'][:] = 1.
    feedback['pad_approach'][:] = 1.
    for index in (0, 3):
        feedback['relative_velocity'][:] = 0.
        feedback['relative_velocity'][index] = 1.
        assert grasp_quality(feedback, scene.config["evaluation"]) < stable


def test_demonstrated_lift_is_preferred_to_staying_on_table(geometry, settings):
    scene, plan, poses, forces, _ = geometry
    make_contact(geometry)
    on_table = potential(scene, plan, 5., settings, grasp_feedback=scene.feedback)
    poses["carton"][2, 3] += .1
    poses["grasp"][2, 3] += .1
    lifted = potential(scene, plan, 5., settings, grasp_feedback=scene.feedback)
    assert lifted > on_table
    assert lifted == pytest.approx(settings["transport_weight"])


def test_support_release_and_stability_outrank_demo_hover(geometry, settings):
    scene, plan, _, forces, metrics = geometry
    make_contact(geometry)
    hovering = potential(scene, plan, 10., settings, grasp_feedback=scene.feedback)
    metrics.update(inside=True, supported=True, released=False)
    supported = potential(scene, plan, 10., settings, grasp_feedback=scene.feedback)
    assert supported > hovering
    forces["alignment"][:] = 0.
    metrics["released"] = True
    released = potential(scene, plan, 10., settings, grasp_feedback=scene.feedback)
    stable = potential(scene, plan, 10., settings, grasp_feedback=scene.feedback, stable_seconds=1.)
    assert supported < released < stable
    assert stable == pytest.approx(settings["placement_weight"])
    # No bonus from a scheduled release; unchanged state/clamped demo give the same score.
    assert potential(scene, plan, 20., settings, grasp_feedback=scene.feedback) == released


def test_hover_or_outside_cannot_activate_placement(geometry, settings):
    scene, plan, _, _, metrics = geometry
    for inside, supported in ((True, False), (False, True), (False, False)):
        metrics.update(inside=inside, supported=supported)
        terms = potential_terms(scene, plan, 10., grasp_feedback=scene.feedback, stable_seconds=1.)
        assert stage_scores(terms, settings)["placement"] == 0


def test_motion_and_tilt_reduce_settling_progress(geometry, settings):
    scene, plan, _, _, metrics = geometry
    metrics.update(inside=True, supported=True)
    still = potential(scene, plan, 10., settings, grasp_feedback=scene.feedback)
    for name in ("linear_speed", "angular_speed", "tilt_degrees"):
        metrics[name] = 1.
        assert potential(scene, plan, 10., settings, grasp_feedback=scene.feedback) < still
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


def test_precontact_pose_has_dense_feedback_without_certifying_a_hold(geometry):
    scene = geometry[0]
    feedback = empty_grasp_feedback()
    before = grasp_quality(feedback, scene.config["evaluation"])
    feedback['pad_approach'][:] = [.3, .4, .5]
    partial = grasp_quality(feedback, scene.config["evaluation"])
    feedback['pad_approach'][:] = [.5, .7, .9]
    assert before < partial < grasp_quality(feedback, scene.config["evaluation"]) < 1/3


def test_secure_alternative_grasp_does_not_depend_on_nominal_wrist(geometry):
    scene, plan, poses, _, _ = geometry
    make_contact(geometry)
    before = potential_terms(scene, plan, 0., grasp_feedback=scene.feedback)
    plan.grasp['object_to_hand'][0, 3] += .1
    after = potential_terms(scene, plan, 0., grasp_feedback=scene.feedback)
    assert after['reach'] == before['reach']  # Actual inner-pad quality, independent of nominal wrist.
    assert after['grasp'] == before['grasp'] == 1.


def test_inadequate_support_is_worse_than_a_firm_hold_without_a_force_maximum():
    feedback = empty_grasp_feedback()
    feedback['pad_approach'][:] = feedback['alignment'][:] = feedback['contacts'][:] = 1.
    feedback['inner_load'][:] = 1.
    weak = grasp_quality(feedback, dict(linear_speed=.01, angular_speed=.05))
    feedback['load_support'] = .5
    partial = grasp_quality(feedback, dict(linear_speed=.01, angular_speed=.05))
    feedback['load_support'] = 1.
    assert weak < partial < grasp_quality(feedback, dict(linear_speed=.01, angular_speed=.05)) == 1.


def test_barely_loaded_third_finger_cannot_look_like_a_firm_grasp(geometry):
    scene, _, _, feedback, _ = geometry
    make_contact(geometry)
    firm = grasp_quality(feedback, scene.config['evaluation'])
    # Measured loads from the failed mug's full-prefix replay, not a force limit.
    feedback['inner_load'][:] = [.7649481884, .6167693079, .0999809440]
    weak = grasp_quality(feedback, scene.config['evaluation'])
    assert 2/3 < weak < .74 < firm
    feedback['inner_load'] *= 10.
    assert grasp_quality(feedback, scene.config['evaluation']) == pytest.approx(weak)


@pytest.mark.parametrize('group,tolerance', [(slice(0, 3), 'linear_speed'),
                                           (slice(3, 6), 'angular_speed')])
def test_slip_at_task_tolerance_reduces_security(geometry, group, tolerance):
    scene, _, _, feedback, _ = geometry
    make_contact(geometry)
    feedback['relative_velocity'][group.start] = scene.config['evaluation'][tolerance]
    assert grasp_quality(feedback, scene.config['evaluation']) == pytest.approx((2+.5)/3)


def test_tipped_resting_prism_has_no_nearly_completed_placement_credit(geometry, settings):
    scene, plan, _, _, metrics = geometry
    metrics.update(inside=True, supported=True, released=True, tilt_degrees=108.35)
    terms = potential_terms(scene, plan, 10., grasp_feedback=scene.feedback)
    assert stage_scores(terms, settings)['placement'] < .00002
    metrics['tilt_degrees'] = 0.
    upright = potential_terms(scene, plan, 10., grasp_feedback=scene.feedback)
    assert stage_scores(upright, settings)['placement'] > .8


def test_direct_grasp_reward_prefers_firm_retention_and_costs_missing_fingers(geometry, settings):
    scene, plan, _, feedback, _ = geometry
    make_contact(geometry)

    def score():
        terms = potential_terms(scene, plan, 5., grasp_feedback=feedback)
        return grasp_objective(terms, settings, hold_required=True, time_fraction=.1)

    firm = score()
    assert firm == pytest.approx(dict(secure_grasp=.005, contact_loss=0., slip=0.))
    feedback['inner_load'][:] = [.76, .61, .10]
    assert 0 < score()['secure_grasp'] < firm['secure_grasp']
    feedback['relative_velocity'][0] = scene.config['evaluation']['linear_speed']
    slipping = score()['secure_grasp']
    feedback['relative_velocity'][0] = 0.
    assert slipping < score()['secure_grasp']
    feedback['contacts'][2] = feedback['alignment'][2] = feedback['inner_load'][2] = 0.
    assert score() == pytest.approx(dict(secure_grasp=0., contact_loss=-.01*4/9, slip=0.))


@pytest.mark.parametrize('ticks', [220, 440, 2200])
def test_grasp_budgets_are_time_integrated_not_per_tick_or_potential(settings, ticks):
    good = dict(grasp=1., grasp_security=1., finger_fraction=1., grasp_retention=1.)
    lost = dict(grasp=0., grasp_security=0., finger_fraction=0., grasp_retention=0.)
    good_return = sum(sum(grasp_objective(good, settings, hold_required=True,
                          time_fraction=1/ticks).values()) for _ in range(ticks))
    lost_return = sum(sum(grasp_objective(lost, settings, hold_required=True,
                          time_fraction=1/ticks).values()) for _ in range(ticks))
    assert good_return == pytest.approx(settings['secure_grasp_weight'])
    assert lost_return == pytest.approx(-settings['contact_loss_weight'])
    assert good_return > lost_return  # Distinct even if both episodes ultimately fail.
    assert grasp_objective(lost, settings, hold_required=False, time_fraction=1/ticks) == {
        'secure_grasp': 0., 'contact_loss': 0., 'slip': 0.}


def test_extra_squeeze_cannot_increase_direct_reward_after_support_saturates(geometry):
    scene, _, _, feedback, _ = geometry
    make_contact(geometry)
    before = grasp_components(feedback, scene.config['evaluation'])
    feedback['inner_load'] *= 100.
    assert grasp_components(feedback, scene.config['evaluation']) == before


def test_direct_grasp_terms_can_be_disabled(settings):
    settings.update(secure_grasp_weight=0., contact_loss_weight=0.)
    assert grasp_objective(dict(grasp=.5, grasp_security=.5, finger_fraction=.5, grasp_retention=.5), settings,
                           hold_required=True, time_fraction=.1) == {'secure_grasp': 0., 'contact_loss': 0., 'slip': 0.}


@pytest.mark.parametrize('axis', [0, 3])
def test_retained_contact_translation_and_rotation_have_direct_negative_cost(geometry, settings, axis):
    scene, plan, _, f, _ = geometry
    make_contact(geometry)
    f['relative_velocity'][axis] = scene.config['evaluation']['linear_speed' if axis == 0 else 'angular_speed']
    terms = potential_terms(scene, plan, 5., grasp_feedback=f)
    objective = grasp_objective(terms, settings, hold_required=True, time_fraction=.1)
    assert objective['contact_loss'] == pytest.approx(-.01/6)
    assert objective['slip'] == pytest.approx(-.005/3)


def test_slip_cost_keeps_resolution_where_exponential_decay_was_flat(geometry, settings):
    scene, plan, _, feedback, _ = geometry
    make_contact(geometry)
    costs = []
    for ratio in (0., 1., 5., 10., 20.):
        feedback['relative_velocity'][0] = ratio * scene.config['evaluation']['linear_speed']
        terms = potential_terms(scene, plan, 5., grasp_feedback=feedback)
        costs.append(-grasp_objective(terms, settings, hold_required=True, time_fraction=1.)['slip'])
    assert costs[0] == 0.
    assert np.all(np.diff(costs) > 0.)
    assert costs[-1] - costs[-2] > .004/3
    assert costs[-1] < settings['contact_loss_weight']


def test_contact_and_slip_cost_share_one_budget_and_release_exemption(settings):
    for fraction in (0., 1/3, 2/3, 1.):
        for retention in (0., .5, 1.):
            terms = dict(grasp=(1.+fraction)/3., grasp_security=0., finger_fraction=fraction, grasp_retention=retention)
            result = grasp_objective(terms, settings, hold_required=True, time_fraction=1.)
            assert result['contact_loss']+result['slip'] == pytest.approx(-.1*(1-(1.+fraction*retention)/3.))
            assert result['contact_loss']+result['slip'] >= -.1
            assert sum(grasp_objective(terms, settings, hold_required=False, time_fraction=1.).values()) == 0.


def test_geometry_pose_guidance_does_not_switch_at_contact():
    feedback = empty_grasp_feedback()
    feedback['pad_approach'][:] = [.3, .5, .7]
    criteria = dict(linear_speed=.01, angular_speed=.05)
    before = grasp_components(feedback, criteria)
    feedback['contacts'][:] = 1.
    feedback['alignment'][:] = [.9, .8, .7]
    feedback['inner_load'][:] = 1.
    feedback['load_support'] = 1.
    after = grasp_components(feedback, criteria)
    assert before['pose'] == after['pose'] == pytest.approx(.3)
    assert after['contacts'] == 1. and after['security'] == pytest.approx(.7)


def test_geometry_and_loaded_alignment_keep_separate_reward_roles():
    feedback = empty_grasp_feedback()
    feedback['contacts'][:] = feedback['alignment'][:] = feedback['inner_load'][:] = 1.
    feedback['load_support'] = 1.
    feedback['pad_approach'][:] = .3
    criteria = dict(linear_speed=.01, angular_speed=.05)
    initial = grasp_components(feedback, criteria)
    feedback['pad_approach'][:] = .8
    improved = grasp_components(feedback, criteria)
    assert improved['pose'] > initial['pose']
    assert improved['security'] == initial['security'] == 1.
    feedback['alignment'][0] = .2
    misaligned = grasp_components(feedback, criteria)
    assert misaligned['pose'] == improved['pose']
    assert misaligned['security'] < improved['security']


def test_experimental_pose_score_drives_reaching_grasp_and_acquisition_cost(geometry, settings):
    scene, plan, _, feedback, _ = geometry
    make_contact(geometry)
    feedback['alignment'][:] = .9
    feedback['pad_approach'][:] = [.2, .4, .8]
    terms = potential_terms(scene, plan, 0., grasp_feedback=feedback)
    # Experimental acquisition_components/terms: weakest continuous geometric
    # approach; contact alignment remains in load support/security.
    expected_pose = .2
    expected_grasp = (expected_pose + 1. + .9)/3.
    assert terms['reach'] == pytest.approx(expected_pose)
    assert terms['grasp'] == pytest.approx(expected_grasp)
    cost = grasp_objective(terms, settings, hold_required=True, time_fraction=.1, acquired=False)
    assert cost['contact_loss'] == pytest.approx(-settings['contact_loss_weight']*.1*(1.-expected_grasp))
    scores = stage_scores(terms, settings)
    assert scores['reach'] == pytest.approx(settings['reach_weight']*expected_pose)
    assert scores['grasp'] == pytest.approx(settings['grasp_weight']*expected_grasp)
