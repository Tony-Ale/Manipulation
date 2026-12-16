"""Reachable placement regions using native geometry, limits and release sweeps.

Original reachable placements are preserved. No object/seed-specific target is
used; task-free yaw and mesh containment define candidate placement regions.
"""
from dataclasses import replace
import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .ik import arm_solver, planning_settings
from .collisions import collision_limit
from .reaching import task_collision_geometries
from .grasp_posture import plan_release, private_scene, with_release
from .warp import warp


def overlaps_obstacle(scene, data, pairs):
    segment = np.empty(6)
    return any(mujoco.mj_geomDistance(scene.model, data, a, b, np.inf, segment) < 0.
               for a, b in pairs)


class ContainedObject(mink.Limit):
    """Linearized mesh containment for the object rigidly attached to the wrist."""

    def __init__(self, scene, object_to_hand, tolerance):
        self.scene = scene
        transform = np.linalg.inv(object_to_hand)
        self.container = scene.pose('container')
        self.half = np.asarray(scene.parameters['container_size'][:2]) / 2 - tolerance
        if scene.geometry.kind == 'ball':
            self.points = transform[None, :3, 3]
            self.half -= scene.geometry.dimensions['radius']
        else:
            # Every other vertex is a convex combination of these vertices,
            # including after the linearized rigid displacement used by the QP.
            self.points = scene.geometry.hull_vertices @ transform[:3, :3].T + transform[:3, 3]
        self.half = np.tile(self.half, len(self.points))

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
        return mink.Constraint(G=np.vstack((jac, -jac)), h=np.r_[self.half - points, self.half + points])


def fit_goal(scene, plan, config, goal, solver, constraints, seed, pairs):
    """Try the requested release pose, then a reachable pose inside the opening."""
    joints, error = solver.fit(seed, goal @ plan.grasp['object_to_hand'], constraints=constraints)
    if error['converged'] and not overlaps_obstacle(scene, solver.configuration.data, pairs):
        return goal, joints
    regional, frozen = arm_solver(scene, planning_settings(config))
    obstacles = collision_limit(scene.model, [(sorted({a for a, b in pairs}), sorted(scene.obstacle_geoms))], resolution=config['ik']['position_tolerance'], recover_penetration=True, controlled_dofs=scene.joint_v[:7])
    obstacles.minimum_distance_from_collisions = config['ik']['position_tolerance']
    regional.limits.extend([obstacles, ContainedObject(scene, plan.grasp['object_to_hand'], config['ik']['position_tolerance'])])
    container = scene.pose('container')
    relative = np.linalg.inv(container) @ goal
    minimum, maximum = scene.geometry.projected_bounds(relative[:3, :3], np.zeros(3))
    half = np.asarray(scene.parameters['container_size'][:2]) / 2
    lower, upper = -half - minimum[:2], half - maximum[:2]
    relative[:2, 3] = (lower + upper) / 2
    fit_target = container @ relative
    joints, _ = regional.fit(joints, fit_target @ plan.grasp['object_to_hand'], constraints=frozen)
    data = regional.configuration.data
    hand = np.eye(4)
    hand[:3, :3] = data.site_xmat[scene.grasp_site].reshape(3, 3)
    hand[:3, 3] = data.site_xpos[scene.grasp_site]
    achieved = hand @ np.linalg.inv(plan.grasp['object_to_hand'])
    local = np.linalg.inv(container) @ achieved
    chosen = np.linalg.inv(container) @ goal
    chosen[:2, 3] = local[:2, 3]
    heights = (plan.object_poses[:, :3, 3] - container[:3, 3]) @ container[:3, 2]
    if chosen[2, 3] <= local[2, 3] <= max(heights):
        chosen[2, 3] = local[2, 3]
    chosen = container @ chosen
    target = chosen @ plan.grasp['object_to_hand']
    position_error = np.linalg.norm(target[:3, 3] - hand[:3, 3])
    angle_error = Rotation.from_matrix(target[:3, :3].T @ hand[:3, :3]).magnitude()
    if not (position_error <= config['ik']['position_tolerance']
            and angle_error <= config['ik']['orientation_tolerance']):
        return None
    chosen_local = np.linalg.inv(container) @ chosen
    minimum, maximum = scene.geometry.projected_bounds(chosen_local[:3, :3], chosen_local[:3, 3])
    inside = np.all(minimum[:2] >= -half) and np.all(maximum[:2] <= half)
    if inside and not overlaps_obstacle(scene, data, pairs):
        return chosen, joints
    return None


def placement_search(scene, plan, config):
    container = scene.pose('container')
    relative = np.linalg.inv(container) @ plan.object_poses[-1]
    solver, constraints = arm_solver(scene, planning_settings(config))
    seed = plan.grasp['joints'].copy()
    seed[scene.hand_q] = plan.grasp['contact_quality']['touch_target']
    moving, _ = task_collision_geometries(scene.model)
    pairs = collision_limit(scene.model, [(sorted(moving), list(scene.obstacle_geoms))]).geom_id_pairs
    angles = np.arange(config['grasp']['roll_samples']) * 2 * np.pi / config['grasp']['roll_samples']
    half = np.asarray(scene.parameters['container_size'][:2]) / 2
    best, selected = (None, plan)
    for angle in angles:
        goal = relative.copy()
        goal[:3, :3] = Rotation.from_euler('z', angle).as_matrix() @ relative[:3, :3]
        minimum, maximum = scene.geometry.projected_bounds(goal[:3, :3], goal[:3, 3])
        if np.any(minimum[:2] < -half) or np.any(maximum[:2] > half):
            continue
        goal = container @ goal
        try:
            fitted = fit_goal(scene, plan, config, goal, solver, constraints, seed, pairs)
            if fitted is None:
                continue
            goal, joints = fitted
            if angle == 0.0 and np.allclose(goal, plan.object_poses[-1], atol=1e-12, rtol=0):
                return plan
            motion, report = warp(plan.object_poses, plan.motion_times, plan.object_poses[0], goal)
            candidate = replace(plan, object_poses=motion,
                hand_poses=motion @ plan.grasp['object_to_hand'],
                warp_report={**plan.warp_report, 'placement_yaw': report})
            release = plan_release(private_scene(scene, scene.data), candidate, config)
            travel = float(np.linalg.norm(joints[scene.arm_q] - seed[scene.arm_q]))
            score = (release['max_penetration'], release['mean_penetration'], travel, abs(float(np.arctan2(np.sin(angle), np.cos(angle)))))
            if best is None or score < best:
                best = score
                selected = with_release(candidate, release)
        except (ValueError, RuntimeError):
            continue
    return selected
