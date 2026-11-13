"""Regression checks for reuse optimizations, without changing controller budgets."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from unittest.mock import Mock

from controller.grasp import clearance_vertices
from controller.pipeline import sample_pose
from controller.warp import PoseTrajectory
from rl.reward import potential_terms
from rl.grasp import empty_grasp_feedback


def test_prepared_interpolation_matches_original_segments():
    times = np.array([0., .3, 1.8, 3.])
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    rng = np.random.default_rng(4)
    poses[:, :3, :3] = Rotation.random(len(times), random_state=rng).as_matrix()
    poses[:, :3, 3] = rng.normal(size=(len(times), 3))
    prepared = PoseTrajectory(times, poses)
    for time in np.r_[-1., times, np.linspace(0., 3., 50), 4.]:
        np.testing.assert_array_equal(prepared.sample(time), sample_pose(times, poses, time))


def test_saturated_trajectory_reuses_computed_endpoints_without_aliasing():
    times = np.array([0., 1., 3.])
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, :3, :3] = Rotation.random(3, random_state=42).as_matrix()
    trajectory = PoseTrajectory(times, poses)
    expected = [sample_pose(times, poses, t) for t in (-1., 4.)]
    trajectory.rotations = [Mock(side_effect=AssertionError('Repeated endpoint SLERP'))]*2
    for time, value in zip((-1., 4.), expected):
        result = trajectory.sample(time)
        np.testing.assert_array_equal(result, value)
        result[:] = 0.
        np.testing.assert_array_equal(trajectory.sample(time), value)


def test_ik_reuses_only_identical_target_conversion(monkeypatch):
    from controller.ik import InverseKinematics
    from environment.scene import Scene
    from environment.config import load_yaml
    scene = Scene(load_yaml('configs/environment.yaml'))
    ik = InverseKinematics(scene, load_yaml('configs/controller.yaml')['ik'])
    target = scene.pose('grasp')
    setter = Mock(wraps=ik.frame.set_target)
    monkeypatch.setattr(ik.frame, 'set_target', setter)
    ik.step(target)
    ik.step(target.copy())
    assert setter.call_count == 1
    target[0, 3] += .0001
    ik.step(target)
    assert setter.call_count == 2


def test_finger_only_plan_updates_reuse_interpolators_and_preserve_original():
    from types import SimpleNamespace
    from controller.grasp_posture import with_grasp
    trajectory = PoseTrajectory([0., 1.], [np.eye(4), np.eye(4)])
    original = SimpleNamespace(grasp={'closing': np.ones(7)}, object_trajectory=trajectory,
                               hand_trajectory=trajectory)
    updated = with_grasp(original, {'closing': np.zeros(7)})
    assert updated is not original
    assert updated.object_trajectory is original.object_trajectory
    assert updated.hand_trajectory is original.hand_trajectory
    np.testing.assert_array_equal(original.grasp['closing'], np.ones(7))


def test_reward_uses_supplied_snapshot_without_reading_scene():
    from types import SimpleNamespace
    pose = np.eye(4)
    state = {"carton": pose, "grasp": pose, "forces": {}}
    metrics = {"inside": True, "supported": True, "released": True,
               "linear_speed": 0., "angular_speed": 0., "tilt_degrees": 0.}
    scene = SimpleNamespace(parameters={"carton_size": [.1, .1, .1]},
                            geometry=SimpleNamespace(kind='carton'),
                            config={"evaluation": dict(linear_speed=.01, angular_speed=.05,
                                                       upright_degrees=10., stable_seconds=1.)})
    plan = SimpleNamespace(grasp={"object_to_hand": pose},
                           object_trajectory=PoseTrajectory([0., 1.], [pose, pose]))
    terms = potential_terms(scene, plan, .5, grasp_feedback=empty_grasp_feedback(), stable_seconds=1., observation=state, metrics=metrics)
    assert terms["placement"] == 1.
    assert terms["transport"] == 1.
    plan.object_trajectory.sample = Mock(side_effect=AssertionError("Target must be reused"))
    reused = potential_terms(scene, plan, .5, grasp_feedback=empty_grasp_feedback(), stable_seconds=1., observation=state,
                             metrics=metrics, desired_object=pose)
    assert reused == terms


def test_clearance_hull_preserves_bounds_without_changing_original_vertices():
    from itertools import product
    rng = np.random.default_rng(16)
    # Biased interior points make the original mean intentionally differ from
    # the hull mean: only directional bounds may use the reduced array.
    vertices = np.vstack([list(product((-1., 1.), repeat=3)),
                          rng.uniform(0., .8, size=(100, 3))])
    original = vertices.copy()
    reduced = clearance_vertices(vertices)
    assert len(reduced) == 8
    assert not np.allclose(vertices.mean(0), reduced.mean(0))
    for rotation in Rotation.random(30, random_state=rng).as_matrix():
        offset = rng.normal(size=3)
        full = vertices @ rotation.T + offset
        hull = reduced @ rotation.T + offset
        np.testing.assert_array_equal(full.min(0), hull.min(0))
        np.testing.assert_array_equal(full.max(0), hull.max(0))
    np.testing.assert_array_equal(vertices, original)


@pytest.mark.parametrize("method", ["cuboid", "surface"])
def test_clearance_reduction_preserves_native_candidates(monkeypatch, method):
    import controller.grasp as grasp
    from environment.config import load_yaml
    from environment.scene import Scene

    scene = Scene(load_yaml("configs/environment.yaml"))
    settings = load_yaml("configs/controller.yaml")["grasp"]
    abduction = float(scene.model.joint("right_hand_thumb_0_joint").range.mean())
    shapes, _, _ = grasp.sample_hand_geometry(scene, settings, abduction)
    generator = (grasp.generate_grasp_candidates if method == "cuboid"
                 else grasp.surface_grasp_candidates)
    args = () if method == 'cuboid' else (load_yaml('configs/controller.yaml')['ik'],
                                         grasp.prepare_surface(scene, settings['surface_points']))
    with monkeypatch.context() as patch:
        patch.setattr(grasp, "clearance_vertices", lambda vertices: vertices)
        full = list(generator(scene, shapes, settings, *args))
    reduced = list(generator(scene, shapes, settings, *args))
    assert len(full) == len(reduced) > 0
    for expected, actual in zip(full, reduced):
        for key in ("pose", "pregrasp", "width"):
            np.testing.assert_array_equal(actual[key], expected[key])


def test_rank_pruning_retains_winner_and_checks_potential_improvements(monkeypatch):
    from types import SimpleNamespace
    import controller.grasp as grasp

    fits = []

    class Solver:
        def __init__(self, *args):
            pass

        def fit(self, q, pose):
            fits.append(float(pose[0, 3]))
            return np.array([pose[0, 3]]), {"converged": True}

    class Contacts:
        def __init__(self, *args, **kwargs):
            pass

        def evaluate(self, *args):
            return dict(missing_contacts=0, opposition=1., centring=0., underside_contacts=0, below_com_contacts=0,
                        pad_contacts=[dict(angle=0., interior_metres=.01, front_surface=True)]*3,
                        opening_penetration_m=0., obstacle_penetration_m=0.,
                        opposing_fingers=True)

    monkeypatch.setattr(grasp, "InverseKinematics", Solver)
    monkeypatch.setattr(grasp, "GraspContacts", Contacts)
    monkeypatch.setattr(grasp, "align_grasp", lambda scene, candidate, *args: (candidate, None))
    scene = SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(1)),
                            arm_q=np.array([0]), geometry=SimpleNamespace(size=np.ones(3)),
                            model=SimpleNamespace(joint=lambda name: SimpleNamespace(range=np.array([0.,1.]))), pose=lambda name: np.eye(4))
    candidates = []
    for distance in [2., 3., 1., 1.]:
        pose = np.eye(4)
        pose[0, 3] = distance
        candidates.append(dict(pose=pose, pregrasp=pose, opening=np.zeros(1),
                               closing=np.ones(1), width=.1))
    config = {"ik": {"position_tolerance": .001, 'orientation_tolerance': .01}, "grasp": {"method": "surface", "closure_samples": 3,
                                  "contact_fraction_tolerance": .01, "wrist_samples": 1, "candidate_count": 1}}
    selected, diagnostics = grasp.select_grasp(scene, candidates, config)
    assert selected["pose"][0, 3] == 1.
    assert len(fits) == 1  # Cheap ranking discards other poses before IK.
    assert diagnostics == []


@pytest.mark.parametrize('kind', ['carton','bottle','mug','triangular_prism'])
def test_position_pipeline_preserves_search_geometry_without_force_solves(kind):
    import mujoco
    from environment.config import load_yaml
    from environment.scene import Scene
    from environment.model import ARM_NAMES,HAND_NAMES,native_position_bounds
    config=load_yaml('configs/environment.yaml');config['objects']['types']=[kind]
    scene=Scene(config)
    full,position=mujoco.MjData(scene.model),mujoco.MjData(scene.model)
    lower,upper=native_position_bounds(scene.model,ARM_NAMES+HAND_NAMES)
    rng=np.random.default_rng(8)
    for _ in range(4):
        q=scene.data.qpos.copy();q[scene.joint_q]=rng.uniform(lower,upper)
        full.qpos[:]=position.qpos[:]=q
        mujoco.mj_forward(scene.model,full);mujoco.mj_fwdPosition(scene.model,position)
        for field in ('xpos','xmat','xipos','geom_xpos','geom_xmat','site_xpos','site_xmat'):
            np.testing.assert_array_equal(getattr(full,field),getattr(position,field))
        assert full.ncon==position.ncon
        for left,right in zip(full.contact,position.contact):
            assert (left.geom1,left.geom2,left.dist)==(right.geom1,right.geom2,right.dist)
            np.testing.assert_array_equal(left.frame,right.frame)
