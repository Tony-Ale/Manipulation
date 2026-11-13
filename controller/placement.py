"""Reachable placement regions using native geometry, limits and release sweeps.

Original reachable placements are preserved. No object/seed-specific target is
used; task-free yaw and mesh containment define candidate placement regions.
"""
from dataclasses import replace
import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .ik import InverseKinematics, planning_settings
from .collisions import collision_limit, robot_collision_groups
from .reaching import task_collision_geometries
from .grasp_posture import plan_release, private_scene, with_grasp
from .warp import warp


def obstacle_overlap(scene, data, pairs):
    segment = np.empty(6)
    overlaps = []
    for a, b in pairs:
        distance = mujoco.mj_geomDistance(scene.model, data, a, b, np.inf, segment)
        if distance < 0.0:
            overlaps.append(dict(a=scene.geom_names[a], b=scene.geom_names[b], depth_mm=-1000 * float(distance)))
    return sorted(overlaps, key=lambda row: -row['depth_mm'])[:6]

def arm_solver(scene, settings):
    """Reuse Controller's arm-only native-limit/self-collision IK contract."""
    solver = InverseKinematics(scene, settings, controlled_dofs=scene.joint_v[:7])
    solver.limits.append(collision_limit(scene.model, robot_collision_groups(scene.model), resolution=settings['position_tolerance'], recover_penetration=True, controlled_dofs=scene.joint_v[:7]))
    fixed = np.setdiff1d(np.arange(scene.model.nv), scene.joint_v[:7])
    return (solver, [mink.DofFreezingTask(scene.model, fixed.tolist())])

def exact_fit(scene, plan, config, goal, solver, constraints, seed, pairs):
    joints, error = solver.fit(seed, goal @ plan.grasp['object_to_hand'], constraints=constraints)
    overlaps = obstacle_overlap(scene, solver.configuration.data, pairs)
    return (goal, joints, error, overlaps)

class ContainedObject(mink.Limit):
    """Linearized mesh containment for the object rigidly attached to the wrist."""

    def __init__(self, scene, object_to_hand, tolerance):
        self.scene = scene
        transform = np.linalg.inv(object_to_hand)
        self.points = scene.geometry.vertices @ transform[:3, :3].T + transform[:3, 3]
        self.container = scene.pose('container')
        self.half = np.asarray(scene.parameters['container_size'][:2]) / 2 - tolerance

    def points_and_jacobian(self, configuration):
        data, scene = (configuration.data, self.scene)
        rotation = data.site_xmat[scene.grasp_site].reshape(3, 3)
        offsets = self.points @ rotation.T
        world = offsets + data.site_xpos[scene.grasp_site]
        local = (world - self.container[:3, 3]) @ self.container[:3, :3]
        jp = np.zeros((3, scene.model.nv))
        jr = np.zeros_like(jp)
        mujoco.mj_jacSite(scene.model, data, jp, jr, scene.grasp_site)
        jac = jp.T[None, :, :] + np.cross(jr.T[None, :, :], offsets[:, None, :])
        jac = (jac @ self.container[:3, :2]).transpose(0, 2, 1).reshape(-1, scene.model.nv)
        return (local[:, :2].ravel(), jac)

    def compute_qp_inequalities(self, configuration, dt):
        points, jac = self.points_and_jacobian(configuration)
        half = np.tile(self.half, len(self.points))
        return mink.Constraint(G=np.vstack((jac, -jac)), h=np.r_[half - points, half + points])

def fit_goal(scene, plan, config, goal, solver, constraints, seed, pairs):
    exact = exact_fit(scene, plan, config, goal, solver, constraints, seed, pairs)
    if exact[2]['converged'] and (not exact[3]):
        return exact
    regional, frozen = arm_solver(scene, planning_settings(config))
    obstacles = collision_limit(scene.model, [(sorted({a for a, b in pairs}), sorted(scene.obstacle_geoms))], resolution=config['ik']['position_tolerance'], recover_penetration=True, controlled_dofs=scene.joint_v[:7])
    obstacles.minimum_distance_from_collisions = config['ik']['position_tolerance']
    regional.limits.extend([obstacles, ContainedObject(scene, plan.grasp['object_to_hand'], config['ik']['position_tolerance'])])
    container = scene.pose('container')
    relative = np.linalg.inv(container) @ goal
    vertices = scene.geometry.vertices @ relative[:3, :3].T
    half = np.asarray(scene.parameters['container_size'][:2]) / 2
    lower, upper = (-half - vertices[:, :2].min(0), half - vertices[:, :2].max(0))
    relative[:2, 3] = (lower + upper) / 2
    fit_target = container @ relative
    regional.posture.set_target(exact[1])
    joints, _ = regional.fit(exact[1], fit_target @ plan.grasp['object_to_hand'], constraints=frozen)
    data = regional.configuration.data
    hand = np.eye(4)
    hand[:3, :3] = data.site_xmat[scene.grasp_site].reshape(3, 3)
    hand[:3, 3] = data.site_xpos[scene.grasp_site]
    achieved = hand @ np.linalg.inv(plan.grasp['object_to_hand'])
    container = scene.pose('container')
    local = np.linalg.inv(container) @ achieved
    chosen = np.linalg.inv(container) @ goal
    chosen[:2, 3] = local[:2, 3]
    heights = (plan.object_poses[:, :3, 3] - container[:3, 3]) @ container[:3, 2]
    if chosen[2, 3] <= local[2, 3] <= max(heights):
        chosen[2, 3] = local[2, 3]
    chosen = container @ chosen
    target = chosen @ plan.grasp['object_to_hand']
    error = dict(position=float(np.linalg.norm(target[:3, 3] - hand[:3, 3])), angle=float(Rotation.from_matrix(target[:3, :3].T @ hand[:3, :3]).magnitude()))
    error['converged'] = error['position'] <= config['ik']['position_tolerance'] and error['angle'] <= config['ik']['orientation_tolerance']
    chosen_local = np.linalg.inv(container) @ chosen
    vertices = scene.geometry.vertices @ chosen_local[:3, :3].T + chosen_local[:3, 3]
    inside = np.all(abs(vertices[:, :2]) <= np.asarray(scene.parameters['container_size'][:2]) / 2)
    overlaps = obstacle_overlap(scene, data, pairs)
    if inside and error['converged'] and (not overlaps):
        return (chosen, joints, error, overlaps)
    exact[2]['region_attempt'] = dict(error=error, inside=bool(inside), overlaps=overlaps)
    return exact

def adapt_plan(scene, plan, config):
    container = scene.pose('container')
    relative = np.linalg.inv(container) @ plan.object_poses[-1]
    solver, constraints = arm_solver(scene, planning_settings(config))
    seed = plan.grasp['joints'].copy()
    seed[scene.hand_q] = plan.grasp['contact_quality']['touch_target']
    moving, _ = task_collision_geometries(scene.model)
    pairs = collision_limit(scene.model, [(sorted(moving), list(scene.obstacle_geoms))]).geom_id_pairs
    angles = np.arange(config['grasp']['roll_samples']) * 2 * np.pi / config['grasp']['roll_samples']
    trials = []
    best, selected = (None, plan)
    for angle in angles:
        goal = relative.copy()
        goal[:3, :3] = Rotation.from_euler('z', angle).as_matrix() @ relative[:3, :3]
        vertices = scene.geometry.vertices @ goal[:3, :3].T + goal[:3, 3]
        row = {'yaw_degrees': float(np.degrees(angle)), 'inside': bool(np.all(abs(vertices[:, :2]) <= np.asarray(scene.parameters['container_size'][:2]) / 2))}
        trials.append(row)
        if not row['inside']:
            continue
        goal = container @ goal
        try:
            goal, joints, error, overlaps = fit_goal(scene, plan, config, goal, solver, constraints, seed, pairs)
            row.update(ik=error, overlaps=overlaps)
            if not error['converged'] or overlaps:
                continue
            if angle == 0.0 and np.allclose(goal, plan.object_poses[-1], atol=1e-12, rtol=0):
                return (plan, {'trials': trials, 'changed': False, 'retained_native_valid_endpoint': True})
            motion, report = warp(plan.object_poses, plan.motion_times, plan.object_poses[0], goal)
            candidate = replace(plan, object_poses=motion,
                hand_poses=motion @ plan.grasp['object_to_hand'],
                warp_report={**plan.warp_report, 'placement_yaw': report})
            release = plan_release(private_scene(scene, scene.data), candidate, config)
            travel = float(np.linalg.norm(joints[scene.arm_q] - seed[scene.arm_q]))
            score = (release['max_penetration'], release['mean_penetration'], travel, abs(float(np.arctan2(np.sin(angle), np.cos(angle)))))
            row.update(score=score, release=release)
            if best is None or score < best:
                best = score
                selected = with_grasp(candidate, {**candidate.grasp, 'withdrawal_delay_fraction': release['delay_fraction']})
        except (ValueError, RuntimeError) as error:
            row['error'] = type(error).__name__ + ': ' + str(error)
    return (selected, {'trials': trials, 'score': best, 'changed': selected is not plan})
