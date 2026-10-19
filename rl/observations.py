"""Named numerical features shared by actor and critic; no mass/friction oracle."""

import mujoco
import numpy as np

from environment.model import ARM_NAMES, HAND_NAMES


# Positions are metres, joint angles radians and velocities SI units. Learned
# VecNormalize statistics provide scaling without invented physical speed bounds.
FEATURE_SIZES = {
    "joint_position": 14, "joint_velocity": 14, "carton_velocity_container": 6,
    "carton_in_container": 9, "hand_in_carton": 9,
    "carton_in_robot": 9, "container_in_robot": 9,
    "baseline_command": 14, "desired_carton_in_container": 9,
    "desired_hand_in_robot": 9, "object_dimensions": 6,
    "contacts": 3, "progress_remaining_stability": 3,
    "previous_action": 14, "plan_available": 1,
}


def pose_features(pose):
    """Translation plus two rotation-matrix columns, without quaternion sign flips."""
    return np.r_[pose[:3, 3], pose[:3, :2].T.ravel()]


def observe(env):
    """Expose measured state and the NEXT nominal command, before its correction.

    The baseline advances once per tick independently of residual actions. Exact
    randomized mass/friction are deliberately hidden from both networks, so the
    resulting control problem has partially observed dynamics.
    """
    scene = env.scene
    state = scene.observe()
    container_from_world = np.linalg.inv(state["container"])
    robot_from_world = np.linalg.inv(scene.pose("pelvis"))
    names = ARM_NAMES + HAND_NAMES
    q = [scene.model.joint(name).qposadr[0] for name in names]
    v = [scene.model.joint(name).dofadr[0] for name in names]
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(scene.model, scene.data, mujoco.mjtObj.mjOBJ_BODY,
                            scene.model.body("carton").id, velocity, 0)
    # The container is fixed; rotate angular and linear velocity to its frame.
    velocity = (velocity.reshape(2, 3) @ container_from_world[:3, :3].T).ravel()
    if env.plan_available:
        times = env.controller.plan.demonstration.times
        progress = min(env.steps * env.dt / (times[-1] - times[0]), 1.)
        remaining = max(env.horizon_steps - env.steps, 0) / env.horizon_steps
    else:
        progress = remaining = 0.
    features = {
        "joint_position": scene.data.qpos[q],
        "joint_velocity": scene.data.qvel[v],
        "carton_velocity_container": velocity,
        "carton_in_container": pose_features(container_from_world @ state["carton"]),
        "hand_in_carton": pose_features(np.linalg.inv(state["carton"]) @ state["grasp"]),
        "carton_in_robot": pose_features(robot_from_world @ state["carton"]),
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
    result = np.concatenate([np.asarray(features[name]).ravel() for name in FEATURE_SIZES]).astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite RL observation")
    return result
