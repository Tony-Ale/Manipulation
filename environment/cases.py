"""Reproducible scene variation, independent of controller outcomes."""

import numpy as np

from .config import require_keys


def invalid_layout(scene, case):
    """Check tabletop support and separated footprints using the separating-axis theorem."""
    angle = np.deg2rad(scene["carton_yaw_deg"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    carton_half = np.asarray(case["carton_size"][:2]) / 2
    container_half = np.asarray(scene["container_size"][:2]) / 2 + scene["wall_thickness"]
    delta = np.asarray(case["carton_xy"]) - case["container_xy"]
    axes = np.vstack([np.eye(2), rotation.T])
    separation = [abs(delta @ axis) - (np.abs(axis @ rotation) @ carton_half
                  + np.abs(axis) @ container_half) for axis in axes]
    if max(separation) <= 0:
        return "carton_container_footprints_not_separated"
    for name, half in (("carton", np.abs(rotation) @ carton_half), ("container", container_half)):
        extent = np.abs(np.asarray(case[name + "_xy"]) - scene["table_xy"]) + half
        if np.any(extent > np.asarray(scene["table_size"][:2]) / 2):
            return name + "_not_fully_supported_by_table"
    return None


def _draw_case(config, seed, rng):
    """Independent uniform proposal; equal bounds keep a parameter fixed."""
    scene, variation = config["scene"], config["variation"]
    case = {"seed": int(seed)}
    for field in ("carton_xy", "container_xy", "carton_size", "carton_mass", "sliding_friction"):
        bounds = np.asarray(variation[field], dtype=float)
        shape = (2,) if field in ("carton_mass", "sliding_friction") else (len(scene[field]), 2)
        if bounds.shape != shape or not np.isfinite(bounds).all() or np.any(bounds[..., 0] > bounds[..., 1]):
            raise ValueError(f"Invalid variation bounds: {field}")
        value = rng.uniform(bounds[..., 0], bounds[..., 1])
        if field.endswith("_xy"):
            value += np.asarray(scene[field])
        case[field] = value.tolist() if isinstance(value, np.ndarray) else float(value)
    if min(case["carton_mass"], case["sliding_friction"], *case["carton_size"]) <= 0:
        raise ValueError("Sampled dimensions, mass and friction must be positive")
    return case


def sample_case(config, seed):
    """Seeded proposals conditioned on valid geometry, never on controller success.

    Accepted variables are consequently not statistically independent. Rejected
    proposals are retained so the conditioning is visible and reproducible.
    """
    require_keys(config["sampling"], "max_attempts")
    budget = config["sampling"]["max_attempts"]
    if type(budget) is not int or budget < 1:
        raise ValueError("sampling.max_attempts must be a positive integer")
    rng, rejected = np.random.default_rng(seed), []
    for attempt in range(1, budget + 1):
        case = _draw_case(config, seed, rng)
        reason = invalid_layout(config["scene"], case)
        if reason is None:
            case["sampling"] = {"attempts": attempt, "rejected": rejected}
            return case
        rejected.append({"reason": reason, "case": case})
    raise ValueError(f"No valid starting layout in {budget} proposals; check sampling domain. Last rejection: {reason}")
