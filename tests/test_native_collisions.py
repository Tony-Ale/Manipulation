"""Regression checks for native self-contact and exact approach endpoints."""
from types import SimpleNamespace

import mujoco
import numpy as np

from controller.collisions import collision_limit, robot_collision_groups
from controller.reaching import plan_reaching
from environment.config import load_yaml
from environment.scene import Scene


def test_batched_normals_match_native_normalization_exactly():
    from controller.collisions import _normalize3_rows
    rng = np.random.default_rng(42)
    values = rng.normal(size=(10000, 3))*10.**rng.uniform(-18, 12, size=(10000, 1))
    values = np.vstack((values, np.zeros((1, 3)), [[mujoco.mjMINVAL, 0, 0]]))
    expected = values.copy()
    for row in expected:
        mujoco.mju_normalize3(row)
    _normalize3_rows(values)
    np.testing.assert_array_equal(values, expected)


def test_distance_queries_reuse_workspace_but_refresh_every_pair(monkeypatch):
    import mink
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body><joint type="slide"/><geom name="a" type="sphere" size=".1" mass="1"/></body>
      <body pos=".3 0 0"><joint type="slide"/><geom name="b" type="sphere" size=".1" mass="1"/></body>
    </worldbody></mujoco>''')
    limit = collision_limit(model, [(['a'], ['b'])])
    config = mink.Configuration(model)
    outputs = []
    original = mujoco.mj_geomDistance
    def distance(model, data, a, b, maximum, output):
        outputs.append(output)
        return original(model, data, a, b, maximum, output)
    monkeypatch.setattr(mujoco, 'mj_geomDistance', distance)
    first = limit.compute_qp_inequalities(config, .01)
    saved = first.G.copy(), first.h.copy()
    q = config.q.copy()
    q[1] += .1
    config.update(q)
    second = limit.compute_qp_inequalities(config, .01)
    assert len(outputs) == 2
    assert outputs[0] is outputs[1]
    assert not np.array_equal(first.h, second.h)
    np.testing.assert_array_equal(first.G, saved[0])
    np.testing.assert_array_equal(first.h, saved[1])


def test_label_wrist_clearance_matches_native_geometry_without_moving_scene():
    from controller.collisions import rigid_wrist_clearance
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="support" type="box" pos="0 0 -.1" size="1 1 .1"/>
      <body name="wrist" pos="0 0 .2"><geom type="sphere" size=".05"/>
        <site name="grasp"/></body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    home = np.eye(4); home[:3, 3] = data.site_xpos[0]
    scene = SimpleNamespace(model=model, data=data, grasp_site=0, obstacle_geoms=(0,),
                            pose=lambda name: home.copy() if name == 'grasp' else np.eye(4))
    before = data.geom_xpos.copy()
    clearance = rigid_wrist_clearance(scene)
    native = mujoco.mj_geomDistance(model, data, 0, 1, np.inf, np.empty(6))
    np.testing.assert_allclose(clearance(home), native, atol=1e-12)
    colliding = home.copy(); colliding[2, 3] = .025
    np.testing.assert_allclose(clearance(colliding), -.025, atol=1e-8)
    np.testing.assert_array_equal(data.geom_xpos, before)
    assert data.time == 0.
    data.geom_xpos[0, 2] -= 1.  # Later world changes cannot corrupt the recorded input frame.
    np.testing.assert_allclose(clearance(home), native, atol=1e-12)


def test_full_hand_label_check_catches_finger_collision_with_clear_palm():
    from controller.collisions import hand_obstacle_clearance, rigid_wrist_clearance
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="box" pos="0 0 -.1" size="1 1 .1"/>
      <body pos="0 0 .2"><geom type="sphere" size=".04"/><site name="grasp"/>
        <body pos="0 0 -.08"><joint type="slide" axis="0 0 1" range="-.1 .1"/>
          <geom type="sphere" size=".03"/></body>
      </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    home = np.eye(4);home[:3,3] = data.site_xpos[0]
    scene = SimpleNamespace(model=model,data=data,grasp_site=0,hand_q=np.array([0]),
        hand_geoms={1,2},obstacle_geoms=(0,),pose=lambda name:home.copy())
    before = data.qpos.copy(), data.geom_xpos.copy(), data.time
    clearance = hand_obstacle_clearance(scene)
    assert rigid_wrist_clearance(scene)(home)>0.
    assert clearance(home,np.array([0.]))>0.
    np.testing.assert_allclose(clearance(home,np.array([-.1])),-.01,atol=1e-12)
    rotated = home.copy(); rotated[:3,:3] = np.diag([1.,-1.,-1.])
    assert clearance(rotated,np.array([-.1]))>0.
    assert clearance(home,np.array([0.]))>0.  # A prior query cannot contaminate the next one.
    np.testing.assert_array_equal(data.qpos,before[0])
    np.testing.assert_array_equal(data.geom_xpos,before[1])
    assert data.time==before[2]


def test_collision_pairs_respect_native_body_exclusions():
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <worldbody>
        <body name="a"><joint type="slide"/><geom name="a" type="sphere" size=".1" mass="1"/></body>
        <body name="b" pos=".15 0 0"><joint type="slide"/><geom name="b" type="sphere" size=".1" mass="1"/></body>
      </worldbody><contact><exclude body1="a" body2="b"/></contact>
    </mujoco>''')
    limit = collision_limit(model, [(['a'], ['b'])])
    assert limit.geom_id_pairs == []
    assert limit.minimum_distance_from_collisions == 0.


def test_native_arm_torso_and_wrist_pairs_are_checked():
    scene = Scene(load_yaml('configs/environment.yaml'))
    limit = collision_limit(scene.model, robot_collision_groups(scene.model))
    names = {tuple(sorted((scene.geom_names[a], scene.geom_names[b]))) for a,b in limit.geom_id_pairs}
    assert tuple(sorted(('torso_link_geom_1', 'right_shoulder_yaw_link_geom_1'))) in names
    assert tuple(sorted(('right_wrist_roll_link_geom_1', 'right_wrist_yaw_link_geom_1'))) in names
    assert not any('carton' in a or 'carton' in b for a,b in names)


def test_arm_limits_do_not_try_to_recover_a_frozen_finger_soft_limit():
    import mink
    from controller.ik import InverseKinematics
    scene = Scene(load_yaml('configs/environment.yaml'))
    thumb = scene.hand_q[1]
    native_upper = scene.model.joint('right_hand_thumb_1_joint').range[1]
    scene.data.qpos[thumb] = native_upper+1e-5  # Measured native soft-limit overshoot.
    mujoco.mj_forward(scene.model, scene.data)
    ik = InverseKinematics(scene, load_yaml('configs/controller.yaml')['ik'],
                           controlled_dofs=scene.joint_v[:7])
    fixed = np.setdiff1d(np.arange(scene.model.nv), scene.joint_v[:7]).tolist()
    q = ik.step(scene.pose('grasp'), constraints=[mink.DofFreezingTask(scene.model, fixed)])
    np.testing.assert_allclose(q[scene.hand_q], scene.data.qpos[scene.hand_q], atol=1e-12)
    native = ik.limits[0].compute_qp_inequalities(ik.configuration, .01)
    assert np.all(native.G[:, fixed] == 0.)


def test_approach_uses_validated_goal_without_refitting_it(monkeypatch):
    import controller.reaching as reaching
    scene = Scene(load_yaml('configs/environment.yaml'))
    goal = scene.data.qpos.copy()
    # Move the thumb off its native compliant rest contact for a strict endpoint.
    goal[scene.hand_q[1]] = -.9
    from environment.model import ARM_NAMES, HAND_NAMES, native_position_bounds
    low, high = native_position_bounds(scene.model, ARM_NAMES+HAND_NAMES)
    goal[scene.joint_q] = np.clip(goal[scene.joint_q], low, high)
    opening = goal[scene.hand_q].copy()

    def unexpected(*args, **kwargs):
        raise AssertionError('The validated endpoint must not be fitted again')

    monkeypatch.setattr(reaching.InverseKinematics, 'fit', unexpected)
    path = plan_reaching(scene, scene.pose('grasp'), opening,
                         load_yaml('configs/controller.yaml'), goal=goal)
    np.testing.assert_array_equal(path.joints[-1], goal[scene.joint_q])


def test_preparation_tries_another_grasp_after_approach_failure(monkeypatch):
    import controller.pipeline as pipeline
    scene = Scene(load_yaml('configs/environment.yaml'))
    good = {'name': 'second'}
    bad = {'name': 'first', 'alternatives': [good], 'diagnostics': []}
    monkeypatch.setattr(pipeline, 'plan_grasp', lambda *args, **kwargs: bad)
    attempted = []

    def motion(scene, config, poses, grasp):
        attempted.append(grasp['name'])
        if grasp is bad:
            raise ValueError('colliding approach')
        return poses.copy(), SimpleNamespace(), poses[0], poses[0]

    monkeypatch.setattr(pipeline, 'grasp_motion', motion)
    plan = pipeline.prepare_controller(scene, load_yaml('configs/controller.yaml'))
    assert attempted == ['first', 'second']
    assert plan.grasp['name'] == 'second'
    assert plan.grasp['diagnostics'][-1]['error'] == 'colliding approach'


def test_arm_only_collision_scope_excludes_only_common_rigid_motion():
    scene = Scene(load_yaml('configs/environment.yaml'))
    pairs = robot_collision_groups(scene.model)
    full = collision_limit(scene.model, pairs)
    arm = collision_limit(scene.model, pairs, controlled_dofs=scene.joint_v[:7])
    full_names = {frozenset((scene.geom_names[a],scene.geom_names[b])) for a,b in full.geom_id_pairs}
    arm_names = {frozenset((scene.geom_names[a],scene.geom_names[b])) for a,b in arm.geom_id_pairs}
    fingers = frozenset(('right_hand_thumb_2_link_geom_1','right_hand_index_1_link_geom_1'))
    assert fingers in full_names and fingers in arm_names
    assert any(frozenset((scene.geom_names[a],scene.geom_names[b])) == fingers for a,b in arm.common_motion)
    torso = frozenset(('torso_link_geom_1','right_shoulder_yaw_link_geom_1'))
    wrist = frozenset(('right_wrist_roll_link_geom_1','right_wrist_yaw_link_geom_1'))
    assert torso in arm_names and wrist in arm_names
    assert arm_names == full_names
    # No exclusion is added to the simulator; native hand collision remains on.
    for name in fingers:
        geom=scene.model.geom(name).id
        assert scene.model.geom_contype[geom] or scene.model.geom_conaffinity[geom]


def test_only_violated_pairs_with_no_relative_control_are_omitted():
    import mink
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="hand"><joint type="slide" axis="0 0 1"/><inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
        <body name="a"><joint/><geom name="a" type="sphere" size=".1" mass="1"/></body>
        <body name="b" pos=".15 0 0"><joint/><geom name="b" type="sphere" size=".1" mass="1"/></body>
      </body></worldbody></mujoco>""")
    config = mink.Configuration(model)
    full = collision_limit(model,[(['a'],['b'])],recover_penetration=True)
    scoped = collision_limit(model,[(['a'],['b'])],recover_penetration=True,controlled_dofs=[0])
    assert full.compute_qp_inequalities(config,.01).h[0] < 0.
    assert scoped.compute_qp_inequalities(config,.01).G.shape[0] == 0
    # With no penetration, keep the original rows exactly (including numerical ordering).
    model.body_pos[model.body('b').id,0] = .25
    config.update(config.q)
    left,right = full.compute_qp_inequalities(config,.01),scoped.compute_qp_inequalities(config,.01)
    np.testing.assert_array_equal(left.G,right.G)
    np.testing.assert_array_equal(left.h,right.h)
