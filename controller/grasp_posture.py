"""Geometric release selection on private FK state; no grasp dynamics rehearsals."""
from copy import copy
import mujoco
import numpy as np
from .collisions import collision_limit
from .release import clearance_pose, ReleaseMotion
from .warp import PoseTrajectory


def private_scene(scene, data):
    """Share immutable compiled geometry; copy complete native physics history."""
    private = copy(scene)
    private.data = mujoco.MjData(scene.model)
    mujoco.mj_copyData(private.data, scene.model, data)
    return private


def with_grasp(plan, grasp):
    """Reuse immutable trajectories when only release timing changes."""
    updated = copy(plan)
    updated.grasp = grasp
    return updated


def plan_release(scene, plan, config):
    """Rank native hand-opening sweeps at planned placement, without dynamics.

    This is geometric interference prediction, not a new arm-IK acceptance gate
    or a certificate of settling. Runtime release retains measured-state IK.
    """
    event, grasp = plan.demonstration.events['release'], plan.grasp
    object_pose = plan.object_trajectory.sample(event['start_seconds'])
    start = object_pose @ grasp['object_to_hand']
    free = scene.model.joint('carton_free').qposadr[0]
    scene.data.qpos[:] = grasp['joints']
    touch = np.asarray(grasp['contact_quality']['touch_target'])
    scene.data.qpos[scene.hand_q] = touch
    scene.data.qpos[free:free+3] = object_pose[:3, 3]
    mujoco.mju_mat2Quat(scene.data.qpos[free+3:free+7], object_pose[:3, :3].ravel())
    mujoco.mj_kinematics(scene.model, scene.data)
    scene.data.site_xpos[scene.grasp_site] = start[:3, 3]
    scene.data.site_xmat[scene.grasp_site] = start[:3, :3].ravel()
    resolution = config['release']['opening_resolution_rad']
    goal = clearance_pose(scene, grasp['opening'], resolution)
    trajectory = PoseTrajectory([0., 1.], [start, goal])
    moving = sorted(scene.hand_geoms)
    obstacles = sorted([*scene.obstacle_geoms, *scene.object_geoms])
    pairs = np.array(collision_limit(scene.model, [(moving, obstacles)]).geom_id_pairs, dtype=int)
    a, b = pairs.T
    radii = scene.model.geom_rbound
    bounded = (radii[a] > 0.) & (radii[b] > 0.)
    fromto = np.empty(6)
    count = max(1, int(np.ceil(np.max(abs(grasp['opening']-touch))/resolution)))

    def distances(pose, fingers):
        scene.data.qpos[scene.hand_q] = fingers
        mujoco.mj_kinematics(scene.model, scene.data)
        wrist = scene.pose('grasp')
        rotation = pose[:3, :3] @ wrist[:3, :3].T
        # Geometry-only scratch transforms; model and live physics are untouched.
        scene.data.geom_xpos[moving] = ((scene.data.geom_xpos[moving]-wrist[:3, 3])
                                       @ rotation.T+pose[:3, 3])
        matrices = scene.data.geom_xmat[moving].reshape(-1, 3, 3)
        scene.data.geom_xmat[moving] = (rotation @ matrices).reshape(-1, 9)
        delta = scene.data.geom_xpos[a]-scene.data.geom_xpos[b]
        near = ~bounded | (np.einsum('ij,ij->i', delta, delta) <= (radii[a]+radii[b])**2)
        # Bounding spheres only skip pairs proven unable to penetrate. This
        # does not prune IK constraints or introduce a collision-distance cap.
        return {(int(x), int(y)): mujoco.mj_geomDistance(scene.model, scene.data, int(x), int(y), 0., fromto)
                for x, y in pairs[near]}

    initial = distances(start, touch)
    allowed = {pair: min(0., distance) for pair, distance in initial.items()
               if pair[0] in scene.object_geoms or pair[1] in scene.object_geoms}
    trials = []
    numerical = config['grasp']['contact_fraction_tolerance']*config['ik']['position_tolerance']
    for delay in np.linspace(0., 1., config['release']['sequence_samples']):
        depths = []
        for elapsed in np.linspace(0., 1.+delay, int(np.ceil(count*(1.+delay)))+1):
            withdrawal = ReleaseMotion.progress(elapsed-delay)
            opening = ReleaseMotion.progress(elapsed)
            current = distances(trajectory.sample(withdrawal), touch+opening*(grasp['opening']-touch))
            depth = max((allowed.get(pair, 0.)-distance for pair, distance in current.items()), default=0.)
            # Reuse the closure probe's numerical contact resolution; do not
            # choose a different phase because of attometre surface rounding.
            depths.append(0. if depth <= numerical else depth)
        trials.append(dict(delay_fraction=float(delay), max_penetration=max(0., float(max(depths))),
                           mean_penetration=float(np.mean(np.maximum(depths, 0.)))))
    selected = min(trials, key=lambda row: (row['max_penetration'], row['mean_penetration'], row['delay_fraction']))
    return dict(**selected, trials=trials)


def select_analytical_grasp(scene, plan, settings):
    """Retain the geometry-ranked reachable grasp; rank release sweeps without dynamics.

    Unlike G2A's physical candidate evaluation, this inexpensive proposal leaves
    actual grasp establishment and residual correction to runtime and PPO.
    """
    release = plan_release(private_scene(scene, scene.data), plan, settings)
    return with_grasp(plan, {**plan.grasp, 'withdrawal_delay_fraction': release['delay_fraction'],
        'selection': dict(method='analytical', release=release)})
