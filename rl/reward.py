"""Physical success plus bounded, potential-based manipulation progress.

Ng et al. (1999) supplies gamma * Phi(next) - Phi(now). Robosuite PickPlace
motivates taking the maximum of approach/acquisition/transport/placement scores.
Our transport reference is the frozen ORION-derived demonstration, not a new
scripted trajectory. Neither ORION nor robosuite prescribes this exact reward.
"""

import numpy as np

from controller.pipeline import sample_pose
from environment.config import require_keys


def validate_reward_settings(settings):
    """Validate explicit training weights; none is a physical robot limit."""
    require_keys(settings, "success shaping_scale reach_weight grasp_weight transport_weight placement_weight")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not np.isfinite(value) or value < 0 for value in settings.values()):
        raise ValueError("Reward settings must be finite nonnegative numbers")
    if settings["success"] <= 0:
        raise ValueError("The terminal success reward must be positive")
    weights = [settings[f"{name}_weight"] for name in ("reach", "grasp", "transport", "placement")]
    if weights[0] <= 0 or any(a >= b for a, b in zip(weights, weights[1:])):
        raise ValueError("Progress weights must satisfy 0 < reach < grasp < transport < placement")


def pose_similarity(actual, desired, length_scale):
    """Bound pose agreement in (0, 1], using object size and radians/pi as scales."""
    distance = np.linalg.norm(actual[:3, 3] - desired[:3, 3]) / length_scale
    rotation = desired[:3, :3].T @ actual[:3, :3]
    angle = np.arccos(np.clip((np.trace(rotation) - 1.) / 2., -1., 1.)) / np.pi
    return float(np.exp(-distance - angle))


def thumb_and_finger_contact(observation):
    """Native G1 contact proxy, not a claim of force closure or a secure grasp.

    Require positive carton contact force on a thumb and an index/middle mesh.
    Palm-only contact or a nearby open hand cannot satisfy this proxy.
    """
    touching = {name for name, force in observation["forces"].items() if force > 0}
    thumb = any(name.startswith("right_hand_thumb_") for name in touching)
    finger = any(name.startswith(("right_hand_index_", "right_hand_middle_")) for name in touching)
    return bool(thumb and finger)


def potential_terms(scene, plan, source_time, *, stable_seconds=0.):
    """Return physical progress factors; no clock-gated grasp or invented lift height.

    Approach is active before grasping. Contact enables tracking of the warped
    demonstration, including its lift. Actual contained floor support enables
    placement instead, so the demonstration's floating endpoint is not the goal.
    Release, motion and uprightness use the existing task evaluation criteria.
    """
    observation = scene.observe()
    carton, hand = observation["carton"], observation["grasp"]
    scale = np.linalg.norm(scene.parameters["carton_size"])
    relative_hand = np.linalg.inv(carton) @ hand
    reach = pose_similarity(relative_hand, plan.grasp["object_to_hand"], scale)
    grasp = float(thumb_and_finger_contact(observation))
    desired = sample_pose(plan.demonstration.times, plan.object_poses, source_time)
    transport = pose_similarity(carton, desired, scale)

    metrics, criteria = scene.metrics(), scene.config["evaluation"]
    supported_inside = bool(metrics["inside"] and metrics["supported"])
    settling = np.exp(-metrics["linear_speed"] / criteria["linear_speed"]
                      - metrics["angular_speed"] / criteria["angular_speed"]
                      - metrics["tilt_degrees"] / criteria["upright_degrees"])
    stability = float(np.clip(stable_seconds / criteria["stable_seconds"], 0., 1.))
    placement = (float(metrics["released"]) + settling + stability) / 3.
    return {"reach": reach, "grasp": grasp, "transport": transport,
            "supported_inside": supported_inside, "placement": float(placement)}


def stage_scores(terms, settings):
    """Increasing bounded stages prevent approach/grasp from competing with release.

    Taking a maximum follows robosuite's staged-reward structure. Using it as a
    potential (rather than a recurring reward) preserves the terminal objective.
    """
    reach, grasp, transport, placement = (settings[f"{name}_weight"]
                                        for name in ("reach", "grasp", "transport", "placement"))
    return {"reach": reach * terms["reach"], "grasp": grasp * terms["grasp"],
            "transport": terms["grasp"] * (grasp + (transport - grasp) * terms["transport"]),
            "placement": float(terms["supported_inside"]) * (
                transport + (placement - transport) * terms["placement"])}


def potential(scene, plan, source_time, settings, *, stable_seconds=0.):
    """Best achieved current stage; state can regress, so no progress is latched."""
    terms = potential_terms(scene, plan, source_time, stable_seconds=stable_seconds)
    return float(max(stage_scores(terms, settings).values()))


def shaped_reward(previous_potential, next_potential, success, terminated, gamma, settings):
    """Pay terminal success; shape using the supplied transition discount.

    The environment passes the controller-tick discount, then aggregates ticks
    into a PPO transition using the same discount.

    At the fixed task deadline (success or failure), terminal potential is zero.
    External truncation is not termination: retain its next-state potential so
    the learner can bootstrap. A good-looking intermediate pose earns no success
    bonus, and grasp/contact cycles have no additional episode-return bonus.
    """
    if not np.isfinite([previous_potential, next_potential, gamma]).all() or not 0 <= gamma <= 1:
        raise ValueError("Potentials must be finite and gamma must lie in [0, 1]")
    terminal = float(settings["success"] if terminated and success else 0.)
    effective_next = 0. if terminated else next_potential
    shaping = float(settings["shaping_scale"] * (gamma * effective_next - previous_potential))
    return terminal + shaping, {"success": terminal, "shaping": shaping,
                                "potential": float(next_potential), "effective_next_potential": float(effective_next)}
