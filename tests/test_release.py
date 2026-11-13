"""Release geometry and displacement IK, without task-specific success tuning."""

from itertools import product

import mink
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller.grasp import hand_vertices, native_hand_targets
from controller.collisions import DisplacementCollisionLimit
from controller.release import ReleaseMotion, clearance_pose
from environment.config import load_yaml
from environment.scene import Scene


@pytest.fixture
def scene():
    return Scene(load_yaml("configs/environment.yaml"))


def sphere_limit(position):
    """Two spheres give an analytic distance and a unit sliding Jacobian."""
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom name="obstacle" type="sphere" size="0.1"/>
          <body pos="0.3 0 0">
            <joint type="slide" axis="0 0 1"/>
            <geom type="sphere" size="0.001" contype="0" conaffinity="0"/>
            <body>
              <joint type="slide" axis="1 0 0"/>
              <geom name="moving" type="sphere" size="0.1"/>
            </body>
          </body>
        </worldbody></mujoco>
    """)
    configuration = mink.Configuration(model, q=np.array([0., position]))
    limit = DisplacementCollisionLimit(
        model, [(["moving"], ["obstacle"])], gain=1.,
        minimum_distance_from_collisions=0., collision_detection_distance=np.inf)
    return configuration, limit


@pytest.mark.parametrize("dt", [.01, .1])
def test_collision_bound_is_displacement_not_velocity(dt):
    configuration, limit = sphere_limit(0.)
    constraint = limit.compute_qp_inequalities(configuration, dt)
    np.testing.assert_allclose(constraint.G, [[0., -1.]])
    np.testing.assert_allclose(constraint.h, [.1])
    # Closing the exact 10-cm gap is allowed; closing farther is not.
    assert (constraint.G @ np.array([0., -.1]))[0] == pytest.approx(constraint.h[0])
    assert (constraint.G @ np.array([0., -.11]))[0] > constraint.h[0]


@pytest.mark.parametrize("dt", [.01, .1])
def test_existing_penetration_requires_separation_to_the_native_surface(dt):
    configuration, limit = sphere_limit(-.15)
    limit.recover_penetration = True
    constraint = limit.compute_qp_inequalities(configuration, dt)
    np.testing.assert_allclose(constraint.h, [-.05])
    assert (constraint.G @ np.array([0., .051]))[0] <= constraint.h[0]
    assert (constraint.G @ np.array([0., .01]))[0] > constraint.h[0]
    assert (constraint.G @ np.array([0., -.01]))[0] > constraint.h[0]


def test_withdrawal_preserves_no_deeper_contact_semantics():
    configuration, limit = sphere_limit(-.15)
    constraint = limit.compute_qp_inequalities(configuration, .01)
    np.testing.assert_allclose(constraint.h, [0.])
    assert (constraint.G @ np.array([0., .01]))[0] <= constraint.h[0]


def test_native_box_is_opt_in_without_changing_existing_grasp_meshes(scene):
    site = scene.model.site("grasp").id
    meshes = hand_vertices(scene.model, scene.data, site)
    complete = hand_vertices(scene.model, scene.data, site, include_primitives=True)
    for name, vertices in meshes.items():
        np.testing.assert_array_equal(complete[name], vertices)
    boxes = [geom for geom in range(scene.model.ngeom)
             if scene.model.geom(geom).name.startswith("right_hand_")
             and scene.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
             and (scene.model.geom_contype[geom] or scene.model.geom_conaffinity[geom])]
    assert boxes, "The native G1 thumb box must not disappear from release geometry"
    for geom in boxes:
        name = scene.model.geom(geom).name
        assert name not in meshes
        corners = np.array(list(product((-1., 1.), repeat=3))) * scene.model.geom_size[geom]
        world = corners @ scene.data.geom_xmat[geom].reshape(3, 3).T + scene.data.geom_xpos[geom]
        expected = ((world - scene.data.site_xpos[site])
                    @ scene.data.site_xmat[site].reshape(3, 3))
        np.testing.assert_allclose(complete[name], expected)


def test_native_distance_queries_use_transformed_scratch_geometry_without_physics():
    """Validate the geometry-only hand sweep against an analytic sphere distance."""
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="sphere" size=".1"/>
      <body pos="1 0 0"><freejoint/><geom type="sphere" size=".1"/></body>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    before = data.qpos.copy()
    segment = np.empty(6)
    for centre, expected in ((.15, -.05), (.4, 0.)):
        data.geom_xpos[1] = [centre, 0., 0.]
        distance = mujoco.mj_geomDistance(model, data, 0, 1, 0., segment)
        assert distance == pytest.approx(expected)
    np.testing.assert_array_equal(data.qpos, before)
    assert data.time == 0.


def opening_lowest(scene, opening, resolution, normal):
    """Independently project the sampled native hand into the container normal."""
    data = mujoco.MjData(scene.model)
    data.qpos[:] = scene.data.qpos
    start = data.qpos[scene.hand_q].copy()
    count = max(1, int(np.ceil(np.max(np.abs(opening - start)) / resolution)))
    lowest = np.inf
    site = scene.model.site("grasp").id
    for fraction in np.linspace(0., 1., count + 1):
        data.qpos[scene.hand_q] = start + fraction * (opening - start)
        mujoco.mj_forward(scene.model, data)
        local = np.vstack(list(hand_vertices(
            scene.model, data, site, include_primitives=True).values()))
        world = local @ data.site_xmat[site].reshape(3, 3).T + data.site_xpos[site]
        lowest = min(lowest, float(np.min(world @ normal)))
    return lowest


@pytest.mark.parametrize("tilt", [0., .35])
@pytest.mark.parametrize("carton_above_rim", [False, True])
def test_clearance_uses_observed_geometry_and_leaves_live_state_unchanged(scene, tilt, carton_above_rim):
    # Deliberately change the test scene; no production geometry is overwritten.
    body = scene.model.body("container").id
    scene.model.body_quat[body] = Rotation.from_euler("y", tilt).as_quat(scalar_first=True)
    scene.model.body_pos[body, 2] = 1.2
    address = scene.model.joint("carton_free").qposadr[0]
    scene.data.qpos[address + 2] = 1.8 if carton_above_rim else .5
    mujoco.mj_forward(scene.model, scene.data)
    opening, _ = native_hand_targets(scene)
    normal = scene.pose("container")[:3, 2]
    rim = (scene.pose("container")[:3, 3] @ normal
           + scene.parameters["wall_thickness"] + scene.parameters["container_size"][2])
    corners = np.array(list(product((-1., 1.), repeat=3))) * np.asarray(scene.parameters["carton_size"]) / 2
    carton = scene.pose("carton")
    carton_top = np.max((corners @ carton[:3, :3].T + carton[:3, 3]) @ normal)
    plane = max(rim, carton_top)
    before = scene.data.qpos.copy(), scene.data.qvel.copy(), scene.data.ctrl.copy(), scene.data.time
    start = scene.pose("grasp")
    goal = clearance_pose(scene, opening, .02)
    lowest = opening_lowest(scene, opening, .02, normal)
    distance = max(0., plane - lowest)
    assert distance > 0.
    np.testing.assert_allclose(goal[:3, 3] - start[:3, 3], distance * normal, atol=1e-10)
    np.testing.assert_allclose(goal[:3, :3], start[:3, :3])
    assert lowest + (goal[:3, 3] - start[:3, 3]) @ normal >= plane - 1e-10
    np.testing.assert_array_equal(scene.data.qpos, before[0])
    np.testing.assert_array_equal(scene.data.qvel, before[1])
    np.testing.assert_array_equal(scene.data.ctrl, before[2])
    assert scene.data.time == before[3]


def test_clearance_does_not_add_distance_when_hand_already_clear(scene):
    scene.model.body_pos[scene.model.body("container").id, 2] = -2.
    address = scene.model.joint("carton_free").qposadr[0]
    scene.data.qpos[address + 2] = -2.
    mujoco.mj_forward(scene.model, scene.data)
    opening, _ = native_hand_targets(scene)
    np.testing.assert_allclose(clearance_pose(scene, opening, .02), scene.pose("grasp"))


def make_motion(scene):
    opening, closing = native_hand_targets(scene)
    settings = load_yaml("configs/controller.yaml")
    return ReleaseMotion(scene, {"opening": opening, "closing": closing}, settings["ik"],
                         settings["release"]["opening_resolution_rad"]), opening


def test_release_sampling_joins_applied_arm_target_and_synchronizes_opening(scene):
    scene.data.ctrl[scene.arm_u[0]] += .1  # Deliberate servo tracking error.
    motion, opening = make_motion(scene)
    pose, posture = motion.sample(0.)
    commanded = mujoco.MjData(scene.model)
    commanded.qpos[:] = scene.data.qpos
    commanded.qpos[scene.arm_q] = scene.data.ctrl[scene.arm_u]
    mujoco.mj_forward(scene.model, commanded)
    np.testing.assert_allclose(pose[:3, 3], commanded.site_xpos[scene.grasp_site])
    np.testing.assert_allclose(pose[:3, :3], commanded.site_xmat[scene.grasp_site].reshape(3, 3))
    np.testing.assert_array_equal(posture[scene.arm_q], scene.data.ctrl[scene.arm_u])
    np.testing.assert_array_equal(posture[scene.hand_q], scene.data.qpos[scene.hand_q])
    goal, opened = motion.sample(1.)
    np.testing.assert_allclose(goal, motion.goal)
    np.testing.assert_allclose(opened[scene.hand_q], opening)
    fraction = .25
    progress = fraction ** 2 * (3. - 2. * fraction)
    middle, fingers = motion.sample(fraction)
    np.testing.assert_allclose(middle[:3, 3], pose[:3, 3] + progress * (goal[:3, 3] - pose[:3, 3]))
    np.testing.assert_allclose(fingers[scene.hand_q],
                               posture[scene.hand_q] + progress * (opening - posture[scene.hand_q]))
    for fraction, endpoint in ((-1., 0.), (2., 1.)):
        for actual, expected in zip(motion.sample(fraction), motion.sample(endpoint)):
            np.testing.assert_allclose(actual, expected)
    for fraction in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            motion.sample(fraction)


def test_release_ik_freezes_virtual_carton_and_does_not_step_physics(scene):
    motion, _ = make_motion(scene)
    address = scene.model.joint("carton_free").qposadr[0]
    # IK must refresh the observed object pose, not retain its construction pose.
    scene.data.qpos[address] += .01
    mujoco.mj_forward(scene.model, scene.data)
    state = scene.data.qpos.copy(), scene.data.qvel.copy(), scene.data.ctrl.copy(), scene.data.time
    joints, target = motion.step(.5)
    assert np.isfinite(joints).all() and np.isfinite(target).all()
    np.testing.assert_allclose(joints[address:address + 7], state[0][address:address + 7], atol=1e-12)
    np.testing.assert_array_equal(scene.data.qpos, state[0])
    np.testing.assert_array_equal(scene.data.qvel, state[1])
    np.testing.assert_array_equal(scene.data.ctrl, state[2])
    assert scene.data.time == state[3]


def test_opening_solver_uses_requested_targets_without_overwriting_joint_solution(scene, monkeypatch):
    """Opening and withdrawal share IK; finger commands must remain its solution."""
    motion, opening = make_motion(scene)
    target = scene.pose("grasp")
    posture = scene.data.qpos.copy()
    posture[scene.hand_q] = opening
    expected = posture.copy()
    expected[scene.hand_q] *= .5  # Stand-in for a collision-constrained solution.
    captured = {}

    def solve(pose, *, constraints):
        captured["pose"] = pose.copy()
        captured["constraints"] = constraints
        return expected

    monkeypatch.setattr(motion.ik, "step", solve)
    before = scene.data.qpos.copy()
    result = motion.solve(target, posture)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(captured["pose"], target)
    assert captured["constraints"] is motion.constraints
    np.testing.assert_array_equal(scene.data.qpos, before)
