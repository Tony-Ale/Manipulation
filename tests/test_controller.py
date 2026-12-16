"""Transfer the demonstration to a scene and plan a reachable grasp."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

from controller.demonstration.reference import prepare_demonstration
from controller.baseline import object_path_endpoints, adapt_object_path
from environment.config import load_yaml
from environment.objects import resolve_objects
from environment.scene import Scene


@pytest.fixture(scope="module")
def demonstration():
    return prepare_demonstration(load_yaml("configs/controller.yaml"))


@pytest.mark.parametrize("height", [.03, .05])
def test_size_transfer_preserves_observed_bottom_not_a_floor_snap(demonstration, height):
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["carton"]
    config["objects"] = resolve_objects(config["objects"])
    config["objects"]["carton"]["dimensions"]["height"] = height
    scene = Scene(config)
    boundaries = object_path_endpoints(demonstration, (scene.pose("object"), scene.pose("container")), scene)
    poses, _ = adapt_object_path(demonstration, boundaries)
    np.testing.assert_allclose(poses[0], scene.pose("object"), atol=1e-10)
    # Locate the bottom from the known carton height along its local vertical.
    bottom = poses[-1].copy()
    bottom[:3, 3] -= height / 2 * bottom[:3, 2]
    np.testing.assert_allclose(bottom, boundaries[1], atol=1e-10)
    # The original inferred placement floats above support; do not manufacture contact.
    assert bottom[2, 3] - scene.parameters["table_height"] - scene.parameters["wall_thickness"] > .015


def test_carry_transfer_starts_after_closure_and_preserves_demo_goal(demonstration):
    from controller.baseline import transfer_carrying_motion
    from controller.warp import PoseTrajectory
    scene = Scene(load_yaml("configs/environment.yaml"))
    boundaries = object_path_endpoints(demonstration, (scene.pose("object"), scene.pose("container")), scene)
    original, _ = adapt_object_path(demonstration, boundaries)
    before = demonstration.poses.copy()
    times, poses, _ = transfer_carrying_motion(demonstration, original, scene.pose("object"))
    assert times[0] == demonstration.events["lift_off"]["start_seconds"]
    assert times[-1] == demonstration.times[-1]
    np.testing.assert_allclose(poses[-1], original[-1], atol=1e-10)
    trajectory = PoseTrajectory(times, poses)
    for time in (demonstration.times[0], demonstration.events["grasp"]["start_seconds"], times[0]):
        np.testing.assert_allclose(trajectory.sample(time), scene.pose("object"), atol=1e-10)
    np.testing.assert_array_equal(demonstration.poses, before)


def test_only_exact_reaching_failures_are_reused_within_one_plan(monkeypatch):
    from types import SimpleNamespace
    from controller import baseline
    from controller.reaching import ApproachRejected

    scene = Scene(load_yaml('configs/environment.yaml'))
    config = load_yaml('configs/controller.yaml')
    wrist = scene.pose('grasp').copy()
    other_wrist = wrist.copy()
    other_wrist[0, 3] += .01
    joints = scene.data.qpos.copy()
    opening = joints[scene.hand_q].copy()
    primary = dict(pregrasp=wrist, joints=joints, opening=opening, object_to_hand=np.eye(4))
    # The reaching solver overwrites finger joints with the requested opening.
    duplicate = dict(primary, joints=joints.copy())
    duplicate['joints'][scene.hand_q] += .1
    changed_opening = dict(primary, opening=opening + .01)
    changed_target = dict(primary, pregrasp=other_wrist)

    def select(search, approach):
        for candidate in (primary, duplicate, changed_opening):
            with pytest.raises(ApproachRejected, match="unreachable"):
                approach(candidate)
        with pytest.raises(RuntimeError, match="transient"):
            approach(changed_target)
        return changed_target, approach(changed_target)

    calls = []
    def reach(scene, pregrasp, opening, config, *, goal):
        calls.append((pregrasp.tobytes(), opening.tobytes()))
        if np.array_equal(pregrasp, wrist):
            raise ApproachRejected('unreachable')
        if calls.count(calls[-1]) == 1:
            raise RuntimeError('transient solver error')
        return SimpleNamespace(sample=lambda _: (goal, pregrasp))

    monkeypatch.setattr(baseline.SupportedSearch, 'select', select)
    monkeypatch.setattr(baseline, 'plan_reaching', reach)
    target_request = (other_wrist.tobytes(), opening.tobytes())
    for _ in range(2):
        calls.clear()
        plan = baseline.plan_baseline(scene, config)
        assert calls == [(wrist.tobytes(), opening.tobytes()),
                         (wrist.tobytes(), changed_opening['opening'].tobytes()),
                         target_request, target_request]
        assert plan.grasp is changed_target


@pytest.mark.parametrize("fraction", [0., .35])
def test_carry_knots_match_segment_slerp_exactly(fraction):
    from types import SimpleNamespace
    from controller.baseline import transfer_carrying_motion
    from controller.warp import warp

    source = np.array([0., .31, .59, 1.12, 1.7])
    poses = np.tile(np.eye(4), (len(source), 1, 1))
    poses[:, :3, :3] = Rotation.random(len(source), random_state=17).as_matrix()
    poses[:, :3, 3] = np.random.default_rng(5).normal(size=(len(source), 3))
    lift = source[1] + fraction*(source[2]-source[1])
    demo = SimpleNamespace(times=source, events={'lift_off': {'start_seconds': lift}})
    times, actual, _ = transfer_carrying_motion(demo, poses, poses[0])
    sampled = []
    for time in times:
        left = min(np.searchsorted(source, time, side='right')-1, len(source)-2)
        u = (time-source[left])/(source[left+1]-source[left])
        pose = np.eye(4)
        pose[:3, 3] = (1-u)*poses[left, :3, 3] + u*poses[left+1, :3, 3]
        pair = Rotation.from_matrix(poses[left:left+2, :3, :3])
        pose[:3, :3] = Slerp([0, 1], pair)(u).as_matrix()
        sampled.append(pose)
    expected, _ = warp(sampled, times, poses[0], sampled[-1])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("tiny_source", [True, False])
def test_near_zero_chord_uses_residual_warp(tiny_source):
    from controller.warp import warp
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[1, 1, 3] = .15
    poses[-1, 0, 3] = 5e-10 if tiny_source else .25
    goal = np.eye(4)
    goal[0, 3] = .25 if tiny_source else 5e-10
    path, report = warp(poses, [0., .4, 1.], poses[0], goal)
    assert report['translation_method'] == 'endpoint_corrected_residual_fallback'
    np.testing.assert_array_equal(path[[0, -1]], [poses[0], goal])
    assert path[1, 1, 3] == .15


@pytest.mark.parametrize("kind", ["cup", "ball"])
def test_regional_placement_uses_native_support_extrema(kind):
    from copy import copy
    import mink
    import qpsolvers
    from controller.placement import ContainedObject

    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = [kind]
    scene = Scene(config)
    container = scene.pose("container")
    half = np.asarray(scene.parameters["container_size"][:2])/2
    pose = container.copy()
    pose[:3, :3] = container[:3, :3] @ Rotation.from_euler("xyz", [.2, .1, .15]).as_matrix()
    pose[:3, 3] += container[:3, :3] @ [half[0]-.05, 0., .15]
    object_to_hand = np.linalg.inv(pose) @ scene.pose("grasp")
    tolerance = .001
    limit = ContainedObject(scene, object_to_hand, tolerance)
    configuration = mink.Configuration(scene.model, q=scene.data.qpos.copy())
    reduced = limit.compute_qp_inequalities(configuration, .02)
    if kind == "ball":
        radius = scene.geometry.dimensions["radius"]
        assert reduced.h.shape == (4,)
        assert reduced.h[0] == pytest.approx(.05 - radius - tolerance)
        minimum, maximum = scene.geometry.projected_bounds(pose[:3, :3], pose[:3, 3])
        np.testing.assert_allclose(maximum-minimum, 2*radius)
        return
    full = copy(limit)
    transform = np.linalg.inv(object_to_hand)
    full.points = scene.geometry.vertices @ transform[:3, :3].T + transform[:3, 3]
    full.half = np.tile(half-tolerance, len(full.points))
    dense = full.compute_qp_inequalities(configuration, .02)
    assert len(reduced.h) < len(dense.h)
    linear = np.random.default_rng(34).normal(size=scene.model.nv)
    quadratic = np.eye(scene.model.nv)
    original = qpsolvers.solve_qp(quadratic, linear, dense.G, dense.h, solver="daqp")
    selected = qpsolvers.solve_qp(quadratic, linear, reduced.G, reduced.h, solver="daqp")
    np.testing.assert_allclose(selected, original, rtol=0., atol=1e-10)
    assert np.max(dense.G @ selected - dense.h) < 1e-10


def test_changed_analytical_placement_reports_its_selected_release(monkeypatch):
    from types import SimpleNamespace
    from controller.baseline import BaselinePlan
    from controller import placement

    environment = load_yaml("configs/environment.yaml")
    environment["objects"]["types"] = ["cup"]
    scene = Scene(environment)
    config = load_yaml("configs/controller.yaml")
    config["grasp"]["roll_samples"] = 3
    end = scene.pose("container")
    end[2, 3] += .15
    motion = np.stack((scene.pose("object"), end))
    grasp = dict(joints=scene.data.qpos.copy(), object_to_hand=np.eye(4),
                 contact_quality={'touch_target': scene.data.qpos[scene.hand_q]},
                 selection={'method': 'analytical', 'release': {'delay_fraction': 0.}})
    plan = BaselinePlan(SimpleNamespace(), np.array([0., 1.]), motion, motion.copy(),
                        grasp, {}, None, motion[0], motion[0])
    def fitted(scene, plan, config, goal, solver, constraints, seed, pairs):
        return None if np.allclose(goal, end) else (goal, seed)
    releases = [dict(max_penetration=.2, mean_penetration=.1, delay_fraction=.25),
                dict(max_penetration=.1, mean_penetration=.05, delay_fraction=.75)]
    results = iter(releases)
    monkeypatch.setattr(placement, "fit_goal", fitted)
    monkeypatch.setattr(placement, "plan_release", lambda *args: next(results))
    selected = placement.placement_search(scene, plan, config)
    assert selected.grasp["selection"]["release"] == releases[1]
    assert selected.grasp["withdrawal_delay_fraction"] == releases[1]["delay_fraction"]
    assert plan.grasp["selection"]["release"] == {'delay_fraction': 0.}
