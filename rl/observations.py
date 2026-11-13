"""Named numerical features shared by actor and critic; no mass/friction oracle."""

import mujoco
import numpy as np
from gymnasium import spaces

# Positions are metres, joint angles radians and velocities SI units.
# The configured raw-observation path retains these values without rescaling.
FEATURE_SIZES = {
    "joint_position": 14, "joint_velocity": 14, "carton_velocity_container": 6,
    "carton_in_container": 9, "hand_in_carton": 9,
    "container_in_robot": 9,
    "baseline_command": 14, "desired_carton_in_container": 9,
    "desired_hand_in_robot": 9, "object_dimensions": 6,
    "contacts": 3, "progress_remaining_stability": 3,
    "previous_action": 14, "plan_available": 1,
}
GROUP_SIZES = {
    "core_state": sum(FEATURE_SIZES.values()),
    "grasp_goal": 16, "finger_contacts": 33, "obstacle_clearance": 17,
    "acquisition": 17,
}


def selected_features(settings):
    """Fixed semantic order, independent of YAML key order."""
    return {name: size for name, size in GROUP_SIZES.items()
            if settings[name]}


def observation_space(settings):
    state = spaces.Box(-np.inf, np.inf, shape=(sum(selected_features(settings).values()),), dtype=np.float32)
    if not settings["object_geometry"]:
        return state
    return spaces.Dict({"state": state, "geometry": spaces.Box(
        -np.inf, np.inf, shape=(settings["point_count"], 3), dtype=np.float32)})


def finger_contacts(env):
    """Reuse tick measurements: pad poses, loads, inner-face quality and relative twist."""
    return env.grasp_feedback['features']


def obstacle_clearance(scene):
    """Closest hand-surface displacement to table/container; excludes carried object."""
    result = []
    obstacles = scene.obstacle_geoms
    rotation = scene.pose("carton")[:3, :3]
    for part in ("palm", "thumb", "index", "middle"):
        geoms = scene.finger_geoms[part]
        best, displacement = np.inf, np.zeros(3)
        for geom in geoms:
            for obstacle in obstacles:
                segment = np.empty(6)
                distance = mujoco.mj_geomDistance(scene.model, scene.data, geom, obstacle, np.inf, segment)
                if distance < best:
                    best, displacement = distance, (segment[3:] - segment[:3]) @ rotation
        result.extend(np.r_[best, displacement])
    return [*result, float(scene.unwanted_contact())]


def pose_features(pose):
    """Translation plus two rotation-matrix columns, without quaternion sign flips."""
    return np.r_[pose[:3, 3], pose[:3, :2].T.ravel()]


def acquisition(env):
    """Pad geometry and observable handoff/hold state, in the fixed actor layout."""
    phase = np.zeros(5)
    if env.plan_available:
        hold = env.controller.acquisition
        started = hold.started is not None
        ramp = np.clip((env.scene.data.time-hold.started)/hold.duration, 0., 1.) if started else 0.
        phase = [started, ramp*ramp*(3.-2.*ramp), np.clip(hold.stable/hold.settle, 0., 1.),
                 hold.ready, hold.capacity]
    return np.r_[env.grasp_feedback['geometry_error'].ravel(), phase]


def core_state(env, state):
    """Joint/task state and next nominal command, in FEATURE_SIZES order.

    Object-in-robot pose is omitted: destination-in-robot and object-in-destination
    already determine it. Exact randomized mass/friction remain unobserved.
    """
    scene = env.scene
    container_from_world = np.linalg.inv(state["container"])
    robot_from_world = np.linalg.inv(scene.pose("pelvis"))
    q, v = scene.joint_q, scene.joint_v
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(scene.model, scene.data, mujoco.mjtObj.mjOBJ_BODY,
                            scene.body_ids["carton"], velocity, 0)
    # The container is fixed; rotate angular and linear velocity to its frame.
    velocity = (velocity.reshape(2, 3) @ container_from_world[:3, :3].T).ravel()
    if env.plan_available:
        times = env.controller.plan.demonstration.times
        progress = float(np.clip((env.source_time-times[0])/(times[-1]-times[0]), 0., 1.))
        remaining = max(env.horizon_steps - env.steps, 0) / env.horizon_steps
    else:
        progress = remaining = 0.
    features = {
        "joint_position": scene.data.qpos[q],
        "joint_velocity": scene.data.qvel[v],
        "carton_velocity_container": velocity,
        "carton_in_container": pose_features(container_from_world @ state["carton"]),
        "hand_in_carton": pose_features(np.linalg.inv(state["carton"]) @ state["grasp"]),
        "container_in_robot": pose_features(robot_from_world @ state["container"]),
        "baseline_command": env.nominal_command[env.residual.actuators],
        "desired_carton_in_container": pose_features(container_from_world @ env.target_object),
        "desired_hand_in_robot": pose_features(robot_from_world @ env.target_hand),
        "object_dimensions": np.r_[scene.parameters["carton_size"], scene.parameters["container_size"]],
        "contacts": [state["relations"][name] for name in ("floor", "container", "grasp")],
        "progress_remaining_stability": [progress, remaining, env.stable_seconds],
        "previous_action": env.previous_action,
        "plan_available": [env.plan_available],
    }
    return np.concatenate([np.asarray(features[name]).ravel() for name in FEATURE_SIZES])


def observe(env, state=None):
    """Assemble enabled groups in fixed order; skip disabled feature calculations."""
    if not getattr(env, "policy_outputs", True):
        space = env.observation_space
        if isinstance(space, spaces.Dict):
            return {name: np.zeros(value.shape, dtype=value.dtype)
                    for name, value in space.spaces.items()}
        return np.zeros(space.shape, dtype=space.dtype)
    settings = env.rl_config["observations"]
    scene = env.scene
    features = {}
    if state is None and settings["core_state"]:
        state = scene.observe()
    if settings["core_state"]:
        features["core_state"] = core_state(env, state)
    if settings["grasp_goal"]:
        if env.plan_available:
            grasp = env.controller.plan.grasp
            features["grasp_goal"] = np.r_[pose_features(grasp["object_to_hand"]), grasp["closing"]]
        else:
            features["grasp_goal"] = np.zeros(GROUP_SIZES["grasp_goal"])
    if settings["finger_contacts"]:
        features["finger_contacts"] = finger_contacts(env)
    if settings["obstacle_clearance"]:
        features["obstacle_clearance"] = obstacle_clearance(scene)
    if settings['acquisition']:
        features['acquisition'] = acquisition(env)
    result = np.concatenate([np.asarray(features[name]).ravel() for name in selected_features(settings)]).astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite RL observation")
    if settings["object_geometry"]:
        return {"state": result, "geometry": env.object_points.copy()}
    return result
