"""Named numerical features shared by actor and critic; no mass/friction oracle."""

import mujoco
import numpy as np
from gymnasium import spaces

# Positions are metres, joint angles radians and velocities SI units.
# The policy receives these values without rescaling.
FEATURE_SIZES = {
    "joint_position": 14, "joint_velocity": 14, "object_velocity_container": 6,
    "object_in_container": 9, "hand_in_object": 9,
    "container_in_robot": 9,
    "baseline_command": 14, "desired_object_in_container": 9,
    "desired_hand_in_robot": 9, "object_dimensions": 6,
    "contacts": 3, "progress_remaining_stability": 3,
    "previous_action": 14, "plan_available": 1,
}
GROUP_SIZES = {
    "core_state": sum(FEATURE_SIZES.values()),
    "grasp_goal": 16, "finger_contacts": 33, "obstacle_clearance": 17,
    "acquisition": 17,
}


def observation_space():
    state = spaces.Box(-np.inf, np.inf, shape=(sum(GROUP_SIZES.values()),), dtype=np.float32)
    return spaces.Dict({"state": state})


def obstacle_clearance(scene):
    """Closest hand-surface displacement to table/container; excludes carried object."""
    result = []
    obstacles = scene.obstacle_geoms
    rotation = scene.pose("object")[:3, :3]
    segment = np.empty(6)
    for part in ("palm", "thumb", "index", "middle"):
        geoms = scene.finger_geoms[part]
        best, displacement = np.inf, np.zeros(3)
        for geom in geoms:
            for obstacle in obstacles:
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
        # Saved policies expect zeros in the former stability and capacity slots.
        phase = [started, ramp*ramp*(3.-2.*ramp), 0., hold.ready, 0.]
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
    velocity = state.get("object_velocity")
    if velocity is None:
        velocity = scene.object_velocity()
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
        "object_velocity_container": velocity,
        "object_in_container": pose_features(container_from_world @ state["object"]),
        "hand_in_object": pose_features(np.linalg.inv(state["object"]) @ state["grasp"]),
        "container_in_robot": pose_features(robot_from_world @ state["container"]),
        "baseline_command": env.nominal_command[env.residual.actuators],
        "desired_object_in_container": pose_features(container_from_world @ env.target_object),
        "desired_hand_in_robot": pose_features(robot_from_world @ env.target_hand),
        "object_dimensions": np.r_[scene.parameters["object_size"], scene.parameters["container_size"]],
        "contacts": [state["relations"][name] for name in ("floor", "container", "grasp")],
        "progress_remaining_stability": [progress, remaining, env.stable_seconds],
        "previous_action": env.previous_action,
        "plan_available": [env.plan_available],
    }
    return np.concatenate([np.asarray(features[name]).ravel() for name in FEATURE_SIZES])


def observe(env, state=None):
    """Assemble the fixed production observation in checkpoint order."""
    if not getattr(env, "policy_outputs", True):
        space = env.observation_space
        return {name: np.zeros(value.shape, dtype=value.dtype)
                for name, value in space.spaces.items()}
    scene = env.scene
    if state is None:
        state = scene.observe()
    if env.plan_available:
        grasp = env.controller.plan.grasp
        goal = np.r_[pose_features(grasp["object_to_hand"]), grasp["closing"]]
    else:
        goal = np.zeros(GROUP_SIZES["grasp_goal"])
    result = np.concatenate((core_state(env, state), goal, env.grasp_feedback['features'],
                             obstacle_clearance(scene), acquisition(env))).astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite RL observation")
    return {"state": result}
