"""ORION stage ordering, coordinate correspondence, native hand and honest rollouts."""

from copy import deepcopy
import json

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from environment.config import ROOT, load_yaml
from environment.scene import Scene
from controller.demonstration.pipeline import prepare_demonstration
from controller.grasp import native_hand_targets
from controller.pipeline import (Controller, find_rollout_boundaries, predict_object_motion,
                                 generate_live_graph, retrieve_graph_pair, sample_hand_target)
from controller.reaching import ReachGeometry, connect_path
from controller.warp import warp
from controller.diagnostics import run


@pytest.fixture(scope="module")
def demonstration():
    return prepare_demonstration(load_yaml("configs/controller.yaml"))


def test_reviewed_evidence_preserved_and_rgb_two_keyframes(demonstration):
    assert len(demonstration.poses) == 451
    assert [g["frame"] for g in demonstration.graphs] == [0, 450]
    original = json.loads((ROOT / "data/demonstration/reference.json").read_text())
    assert sum(f["origin"] == "pchip_slerp_inference" for f in original["frames"]) == 127
    assert original["metric_valid"] is False
    assert len(original["graphs"]) == 5


def test_reference_loads_without_historical_source_copies(tmp_path):
    reference = tmp_path / "reference.json"
    reference.write_bytes((ROOT / "data/demonstration/reference.json").read_bytes())
    result = prepare_demonstration({"demonstration": str(reference)})
    assert len(result.poses) == 451
    assert list(tmp_path.iterdir()) == [reference]


@pytest.mark.parametrize("height", [.03, .04, .05])
def test_size_transfer_preserves_observed_bottom_not_a_floor_snap(demonstration, height):
    config = load_yaml("configs/environment.yaml")
    config["objects"]["carton"]["dimensions"]["height"] = height
    scene = Scene(config)
    boundaries = find_rollout_boundaries(demonstration, (scene.pose("carton"), scene.pose("container")), scene)
    poses, report = predict_object_motion(demonstration, boundaries)
    np.testing.assert_allclose(poses[0], scene.pose("carton"), atol=1e-10)
    bottom = poses[-1] @ boundaries[2]
    np.testing.assert_allclose(bottom, boundaries[1], atol=1e-10)
    # The original inferred placement floats above support; do not manufacture contact.
    assert bottom[2, 3] - scene.parameters["table_height"] - scene.parameters["wall_thickness"] > .015


def test_native_hand_mapping_and_one_ik_limit_source():
    scene = Scene(load_yaml("configs/environment.yaml"))
    opening, closing = native_hand_targets(scene)
    from environment.model import HAND_NAMES
    from controller.ik import InverseKinematics
    limits = np.array([scene.model.joint(n).range for n in HAND_NAMES])
    assert np.all(opening >= limits[:, 0]) and np.all(opening <= limits[:, 1])
    assert np.all(closing >= limits[:, 0]) and np.all(closing <= limits[:, 1])
    ik = InverseKinematics(scene, load_yaml("configs/controller.yaml")["ik"])
    assert [type(limit).__name__ for limit in ik.limits] == ["ConfigurationLimit"]


def test_pipeline_calls_stages_in_visible_order(monkeypatch):
    import controller.pipeline as pipeline
    calls = []
    names = ["prepare_demonstration", "observe_scene", "generate_live_graph", "retrieve_graph_pair",
             "establish_correspondence", "find_rollout_boundaries", "predict_object_motion", "plan_grasp",
             "transfer_carrying_motion", "compute_hand_trajectory", "plan_reaching"]
    for name in names:
        original = getattr(pipeline, name)
        def wrapped(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)
        monkeypatch.setattr(pipeline, name, wrapped)
    scene = Scene(load_yaml("configs/environment.yaml"))
    settings = load_yaml("configs/controller.yaml")
    controller = Controller(scene, settings, prepared_plan=pipeline.prepare_controller(scene, settings))
    assert calls == names
    # Command evaluation starts from an executed approach, not a time jump from
    # the standing keyframe into the acquisition phase.
    scene.data.qpos[:] = controller.plan.reaching.sample(1.)[0]
    mujoco.mj_forward(scene.model, scene.data)
    before = scene.data.qpos.copy()
    command, _ = controller.command(7.)
    np.testing.assert_array_equal(scene.data.qpos, before)
    assert np.isfinite(command).all()


def test_carry_transfer_starts_after_closure_and_preserves_demo_goal(demonstration):
    from controller.pipeline import transfer_carrying_motion
    from controller.warp import PoseTrajectory
    scene = Scene(load_yaml("configs/environment.yaml"))
    boundaries = find_rollout_boundaries(demonstration, (scene.pose("carton"), scene.pose("container")), scene)
    original, _ = predict_object_motion(demonstration, boundaries)
    before = demonstration.poses.copy()
    times, poses, _ = transfer_carrying_motion(demonstration, original, scene.pose("carton"))
    assert times[0] == demonstration.events["lift_off"]["start_seconds"]
    assert times[-1] == demonstration.times[-1]
    np.testing.assert_allclose(poses[-1], original[-1], atol=1e-10)
    trajectory = PoseTrajectory(times, poses)
    for time in (demonstration.times[0], demonstration.events["grasp"]["start_seconds"], times[0]):
        np.testing.assert_allclose(trajectory.sample(time), scene.pose("carton"), atol=1e-10)
    np.testing.assert_array_equal(demonstration.poses, before)


def test_release_sequence_starts_at_demo_release_and_preserves_solved_fingers(monkeypatch):
    from types import SimpleNamespace
    import controller.pipeline as pipeline
    events = {"grasp": {"start_seconds": 1., "end_seconds": 2.},
              "lift_off": {"start_seconds": 2.5, "end_seconds": 3.},
              "placement": {"start_seconds": 3., "end_seconds": 4.},
              "release": {"start_seconds": 4., "end_seconds": 5.}}
    controller = Controller.__new__(Controller)
    controller.plan = SimpleNamespace(demonstration=SimpleNamespace(events=events, times=np.array([0., 6.])), object_trajectory=SimpleNamespace(sample=lambda t: np.eye(4)), object_poses=[np.eye(4)],
                                     grasp={"opening": np.zeros(2), "closing": np.ones(2), 'withdrawal_delay_fraction': 0.})
    controller.scene = SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(4), time=3.), hand_q=np.array([2, 3]))
    controller.ik = SimpleNamespace(settings={})
    controller.release_resolution = .02
    controller.release = None
    controller.delay = 0.
    controller.acquisition = SimpleNamespace(verify=True, ready=True)
    expected = np.array([0., 0., .3, .4])
    fractions, instances = [], []

    class Motion:
        def __init__(self, *args):
            instances.append(self)

        def step(self):
            fractions.append(True)
            return expected.copy(), np.eye(4)

    monkeypatch.setattr(pipeline, "ReleaseSequence", Motion)
    def no_carrying_target(*args):
        raise AssertionError("Release must not continue the object-relative carrying target")

    monkeypatch.setattr(pipeline, "sample_hand_target", no_carrying_target)
    monkeypatch.setattr(pipeline, "joint_command", lambda scene, joints: joints)
    for time in (4., 4.5, 5., 6.):
        command, _ = controller.command(time)
        np.testing.assert_array_equal(command, expected)
    assert len(fractions) == 4
    assert len(instances) == 1  # No path restart at release end.


def test_missing_post_release_interval_is_reported_before_planning(monkeypatch, demonstration):
    import controller.pipeline as pipeline
    config = load_yaml("configs/controller.yaml")
    reference = deepcopy(demonstration)
    reference.events["release"]["end_seconds"] = reference.times[-1]
    monkeypatch.setattr(pipeline, "prepare_demonstration", lambda config: reference)
    with pytest.raises(ValueError, match="post-release interval"):
        Controller(Scene(load_yaml("configs/environment.yaml")), config)


@pytest.mark.parametrize("end", [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 0]])
def test_warp_endpoints_and_rotations(end):
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 3] = [0, .3, 1]
    poses[1, 1, 3] = .1
    poses[:, :3, :3] = Rotation.from_rotvec([[0, 0, 0], [0, 0, .2], [0, 0, .4]]).as_matrix()
    start, goal = np.eye(4), np.eye(4)
    goal[:3, 3] = end
    goal[:3, :3] = Rotation.from_euler("y", .3).as_matrix()
    result, _ = warp(poses, [0., .5, 1.], start, goal)
    np.testing.assert_allclose(result[0], start)
    np.testing.assert_allclose(result[-1], goal)
    np.testing.assert_allclose(np.linalg.det(result[:, :3, :3]), 1.)


@pytest.mark.integration
def test_complete_rollout_does_not_stop_on_relative_drift(tmp_path, monkeypatch):
    import mujoco
    original_step, disturbed = Scene.step, []

    def displaced_step(scene, command, **kwargs):
        original_step(scene, command, **kwargs)
        if scene.data.time >= 5. and not disturbed:
            # Deliberate test disturbance, not a requirement that the normal controller fail.
            address = scene.model.joint("carton_free").qposadr[0]
            scene.data.qpos[address] += .3
            mujoco.mj_forward(scene.model, scene.data)
            disturbed.append(True)

    monkeypatch.setattr(Scene, "step", displaced_step)
    config = load_yaml("configs/environment.yaml")
    config["viewer"]["mode"] = "off"
    result = run(config, load_yaml("configs/controller.yaml"), tmp_path / "trial")
    assert result["completed"]
    assert disturbed
    assert result["simulation_seconds"] > 15.
    trace = np.load(tmp_path / "trial/trace.npz")
    carrying = (trace["source_time"] >= 4.4915) & (trace["source_time"] <= 12.4902)
    assert trace["grasp_drift"][carrying, 0].max() > .008
    # Failed acquisition may hold the source clock; the physical deadline still ends the rollout.
    assert trace["source_time"][-1] <= 15.089811111111112
    assert np.all(np.diff(trace["source_time"]) >= -1e-12)
    assert len(trace["ctrl"]) > 1500
    # A completed simulation is not automatically a successful manipulation.
    assert result["success"] == bool(result["final_graph_match"] and result["stable_seconds"] >= config["evaluation"]["stable_seconds"])


def test_reaching_geometry_and_continuous_handoff():
    scene = Scene(load_yaml("configs/environment.yaml"))
    config = load_yaml("configs/controller.yaml")
    before = scene.data.qpos.copy()
    from controller.pipeline import prepare_controller
    controller = Controller(scene, config, prepared_plan=prepare_controller(scene, config))
    plan = controller.plan
    # Independently validate more densely than the planner's configured resolution.
    geometry = ReachGeometry(scene, config["reaching"]["collision_resolution_rad"] / 4)
    # The prefix resolves native resting contact; the subsequent RRT path is clear.
    clear = plan.reaching.joints[plan.reaching.recovery_steps:]
    for a, b in zip(clear[:-1], clear[1:]):
        assert geometry.segment(a, b)
    for time in (plan.demonstration.events["grasp"]["start_seconds"],
                 plan.demonstration.events["grasp"]["end_seconds"]):
        left, right = sample_hand_target(plan, time - 1e-8), sample_hand_target(plan, time + 1e-8)
        np.testing.assert_allclose(left, right, atol=1e-7)
    # The reference samples remain untouched, including the existing destination.
    t = plan.demonstration.events["grasp"]["end_seconds"]
    from controller.pipeline import sample_pose
    np.testing.assert_allclose(sample_hand_target(plan, t), sample_pose(plan.motion_times, plan.hand_poses, t))
    for time in np.linspace(plan.demonstration.times[0], plan.demonstration.events["grasp"]["start_seconds"], 200, endpoint=False):
        command, _ = controller.command(time)
        fraction = (time-plan.demonstration.times[0])/(plan.demonstration.events['grasp']['start_seconds']-plan.demonstration.times[0])
        reference, _ = plan.reaching.sample(fraction)
        if fraction* fraction*(3.-2.*fraction) >= plan.reaching.progress[plan.reaching.recovery_steps]:
            assert geometry.valid(reference[scene.joint_q])
        assert np.isfinite(command).all()
    np.testing.assert_array_equal(scene.data.qpos, before)


def test_rrt_connect_routes_around_obstacle_reproducibly():
    class Geometry:
        bounds = np.array([[-1., 1.], [-1., 1.]])

        def valid(self, q):
            return np.all(np.abs(q) <= 1) and np.linalg.norm(q) > .3

        def segment(self, a, b):
            return all(self.valid(a + u * (b - a)) for u in np.linspace(0., 1., 101))

    geometry = Geometry()
    settings = {"seed": 42, "iterations": 1000, "extension_rad": .2}
    start, goal = np.array([-.8, 0.]), np.array([.8, 0.])
    path = connect_path(start, goal, geometry, settings)
    np.testing.assert_array_equal(path, connect_path(start, goal, geometry, settings))
    np.testing.assert_array_equal(path[[0, -1]], [start, goal])
    assert all(geometry.segment(a, b) for a, b in zip(path[:-1], path[1:]))
    with pytest.raises(ValueError, match="endpoint"):
        connect_path(np.zeros(2), goal, geometry, settings)
    class Blocked(Geometry):
        def segment(self, a, b):
            return False
    with pytest.raises(ValueError, match="iteration budget"):
        connect_path(start, goal, Blocked(), {**settings, "iterations": 3})
