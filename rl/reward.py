"""Physical success, potential progress, direct grasp quality and contact costs.

Ng et al. (1999) supplies gamma * Phi(next) - Phi(now). Robosuite PickPlace
motivates taking the maximum of approach/acquisition/transport/placement scores.
Our transport reference is the frozen ORION-derived demonstration, not a new
scripted trajectory. Neither ORION nor robosuite prescribes this exact reward.
Direct grasp and hand/obstacle terms change the objective; they are not
policy-invariant shaping. Their weights are experimental, not paper constants.
"""

import numpy as np

from environment.config import require_keys
from controller.warp import pose_similarity


def validate_reward_settings(settings):
    """Validate explicit training weights; none is a physical robot limit."""
    require_keys(settings, "success shaping_scale reach_weight grasp_weight transport_weight placement_weight collision_weight secure_grasp_weight contact_loss_weight")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not np.isfinite(value) or value < 0 for value in settings.values()):
        raise ValueError("Reward settings must be finite nonnegative numbers")
    if settings["success"] <= 0:
        raise ValueError("The terminal success reward must be positive")
    weights = [settings[f"{name}_weight"] for name in ("reach", "grasp", "transport", "placement")]
    if weights[0] <= 0 or any(a >= b for a, b in zip(weights, weights[1:])):
        raise ValueError("Progress weights must satisfy 0 < reach < grasp < transport < placement")


def grasp_components(feedback, criteria):
    """Inner-pad approach, three-finger participation and relative hold security.

    These scores are our extension, informed by G2A's slip/pose objectives.
    Relative speeds use the existing task tolerances, not the action period.
    Reciprocal decay retains resolution during slip, where exponential decay
    flattened the recorded training signal. This is an experimental adaptation
    of inverse-error rewards (e.g. IsaacGym ShadowHand), not their exact reward.
    Max-min load participation mirrors the baseline preload objective: it
    discourages a barely loaded third finger, without imposing equal forces.
    This cheap preference and upward bound are not a force-closure certificate.
    """
    relative = feedback['relative_velocity']
    motion = (np.linalg.norm(relative[:3])/criteria['linear_speed']
              + np.linalg.norm(relative[3:])/criteria['angular_speed'])
    retention = 1. / (1. + motion)
    loads = feedback['inner_load']
    participation = float(np.min(loads)/np.mean(loads)) if np.sum(loads) > 0. else 0.
    security = (np.min(feedback['alignment'])*participation*feedback['load_support']*retention)
    # The selected acquisition experiment keeps geometric pose guidance after
    # touch. Loaded-contact alignment belongs to security, not a pose-score switch.
    return dict(pose=float(np.min(feedback['pad_approach'])),
                contacts=float(np.mean(feedback['contacts'])), security=float(security),
                retention=float(retention))


def grasp_quality(feedback, criteria):
    """Average the three shared grasp goals for dense potential-based progress."""
    terms = grasp_components(feedback, criteria)
    return float((terms['pose']+terms['contacts']+terms['security'])/3.)


def grasp_objective(terms, settings, *, hold_required, time_fraction, acquired=True):
    """Pay secure holding; charge missing contacts and object-in-hand motion.

    Unlike potential shaping these contribute to complete returns. The weights
    are whole-episode budgets: integrating dt / episode_duration bounds each
    term independently of controller/PPO frequency. Pose P, contact fraction C,
    security S and retention R share cost 1-(P+C*R+S)/3.
    R measures object/palm relative motion, not finger-surface slip; it may also
    charge useful in-hand adjustment. This is a soft experimental objective.
    """
    fraction = float(hold_required) * time_fraction
    # A timed handoff changes action units, not whether a good grasp exists.
    # Keep the same pose/contact/security objective active throughout holding.
    return dict(secure_grasp=settings['secure_grasp_weight']*fraction*terms['grasp_security'],
                contact_loss=-settings['contact_loss_weight']*fraction*(1.-terms['grasp']),
                slip=-settings['contact_loss_weight']*fraction*terms['finger_fraction']*(1.-terms['grasp_retention'])/3.)


def potential_terms(scene, plan, source_time, *, grasp_feedback,
                    stable_seconds=0., observation=None, metrics=None, desired_object=None):
    """Return physical progress factors; no clock-gated grasp or invented lift height.

    Approach is active before grasping. Contact enables tracking of the warped
    demonstration, including its lift. Actual contained floor support enables
    placement instead, so the demonstration's floating endpoint is not the goal.
    Release, motion and uprightness use the existing task evaluation criteria.
    """
    if observation is None:
        observation = scene.observe()
    carton = observation["carton"]
    scale = np.linalg.norm(scene.parameters["carton_size"])
    criteria = scene.config['evaluation']
    components = grasp_components(grasp_feedback, criteria)
    reach = components['pose']
    grasp = float((components['pose']+components['contacts']+components['security'])/3.)
    desired = (plan.object_trajectory.sample(source_time)
               if desired_object is None else desired_object)
    transport = pose_similarity(carton, desired, scale, ignore_rotation=scene.geometry.kind == "ball")

    if metrics is None:
        metrics = scene.metrics(observation)
    supported_inside = bool(metrics["inside"] and metrics["supported"])
    settling = np.exp(-metrics["linear_speed"] / criteria["linear_speed"]
                      - metrics["angular_speed"] / criteria["angular_speed"])
    upright = np.exp(-metrics['tilt_degrees']/criteria['upright_degrees'])
    stability = float(np.clip(stable_seconds / criteria["stable_seconds"], 0., 1.))
    placement = (float(metrics["released"]) + settling + stability) / 3.
    return {"reach": reach, "grasp": grasp, "transport": transport,
            "grasp_security": components['security'], "finger_fraction": components['contacts'],
            "grasp_retention": components['retention'],
            "supported_inside": supported_inside, "upright": float(upright), "placement": float(placement)}


def stage_scores(terms, settings):
    """Increasing bounded stages prevent approach/grasp from competing with release.

    Taking a maximum follows robosuite's staged-reward structure. Using it as a
    potential (rather than a recurring reward) preserves the terminal objective.
    """
    reach, grasp, transport, placement = (settings[f"{name}_weight"]
                                        for name in ("reach", "grasp", "transport", "placement"))
    return {"reach": reach * terms["reach"], "grasp": grasp * terms["grasp"],
            "transport": terms["grasp"] * (grasp + (transport - grasp) * terms["transport"]),
            "placement": float(terms["supported_inside"]) * terms['upright'] * (
                transport + (placement - transport) * terms["placement"])}


def potential(scene, plan, source_time, settings, *, grasp_feedback, stable_seconds=0.):
    """Best achieved current stage; state can regress, so no progress is latched."""
    terms = potential_terms(scene, plan, source_time, grasp_feedback=grasp_feedback,
                            stable_seconds=stable_seconds)
    return float(max(stage_scores(terms, settings).values()))


def shaped_reward(previous_potential, next_potential, success, terminated, gamma, settings, *, collision_seconds=0.):
    """Pay terminal success; shape using the supplied transition discount.

    The environment passes the controller-tick discount, then aggregates ticks
    into a PPO transition using the same discount.

    At the fixed task deadline (success or failure), terminal potential is zero.
    External truncation is not termination: retain its next-state potential so
    the learner can bootstrap. A good-looking intermediate pose earns no success
    bonus. Direct grasp terms are composed separately by the environment.
    """
    if not np.isfinite([previous_potential, next_potential, gamma]).all() or not 0 <= gamma <= 1:
        raise ValueError("Potentials must be finite and gamma must lie in [0, 1]")
    terminal = float(settings["success"] if terminated and success else 0.)
    effective_next = 0. if terminated else next_potential
    shaping = float(settings["shaping_scale"] * (gamma * effective_next - previous_potential))
    if not np.isfinite(collision_seconds) or collision_seconds < 0:
        raise ValueError("Contact duration must be finite and nonnegative")
    # A real objective cost, not potential shaping. Intended grasp/support
    # contacts are excluded by Scene; time integration avoids a per-tick bonus.
    collision = -float(settings["collision_weight"] * collision_seconds)
    return terminal + shaping + collision, {"success": terminal, "shaping": shaping, "collision": collision,
                                "potential": float(next_potential), "effective_next_potential": float(effective_next)}
