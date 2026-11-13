"""Reproducible scene variation, independent of controller outcomes."""

from itertools import product
from copy import deepcopy

import numpy as np

from .config import require_keys
from .objects import DIMENSIONS, ObjectGeometry, validate_objects, variation_bounds


def _footprint_offsets(scene, bounds):
    """Conservative rectangular footprints, including the rotated mug handle."""
    angle = np.deg2rad(scene["carton_yaw_deg"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    low, high = np.asarray(bounds)[:, :2]
    corners = np.array([low, [high[0], low[1]], high, [low[0], high[1]]])
    container_half = np.asarray(scene["container_size"][:2]) / 2 + scene["wall_thickness"]
    container = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * container_half
    return corners @ rotation.T, container


def footprint_clearance(scene, case):
    """Euclidean gap between footprint bounds; touching/overlapping returns zero.

    Bounds are conservative for round shapes and hollow handles. They guarantee
    clearance without claiming to be the exact distance between curved surfaces.
    """
    a, b = _footprint_offsets(scene, case["object_bounds"])
    a, b = a + case["carton_xy"], b + case["container_xy"]
    edges = np.roll(a, -1, axis=0) - a
    axes = np.vstack([np.eye(2), edges[:2]])
    pa, pb = a @ axes.T, b @ axes.T
    if not np.any((pa.max(0) < pb.min(0)) | (pb.max(0) < pa.min(0))):
        return 0.
    distances = []
    for points, polygon in ((a, b), (b, a)):
        edges = np.roll(polygon, -1, axis=0) - polygon
        delta = points[:, None, :] - polygon[None, :, :]
        fraction = np.clip(np.einsum("ijk,jk->ij", delta, edges)
                           / np.sum(edges**2, axis=1), 0., 1.)
        distances.append(np.linalg.norm(delta - fraction[..., None] * edges, axis=2).min())
    return float(min(distances))


def invalid_layout(scene, case, minimum_clearance=0.):
    """Check starting clearance and full table support using the same footprints."""
    gap = footprint_clearance(scene, case)
    if gap <= 0:
        return "carton_container_footprints_not_separated"
    if gap < minimum_clearance:
        return "object_container_clearance_below_minimum"
    offsets = _footprint_offsets(scene, case["object_bounds"])
    table_half = np.asarray(scene["table_size"][:2]) / 2
    for name, footprint in zip(("carton", "container"), offsets):
        vertices = footprint + case[name + "_xy"] - scene["table_xy"]
        if np.any(np.abs(vertices) > table_half):
            return name + "_not_fully_supported_by_table"
    return None


def _sampling_settings(config):
    """Validate sampler settings without consuming randomness."""
    settings = config["sampling"]
    require_keys({"grasp_clearance": 0., **settings},
                 "max_attempts minimum_clearance grasp_clearance")
    budget, clearance = settings["max_attempts"], settings["minimum_clearance"]
    if type(budget) is not int or budget < 1:
        raise ValueError("sampling.max_attempts must be a positive integer")
    if isinstance(clearance, bool) or not isinstance(clearance, (int, float)) or not np.isfinite(clearance) or clearance < 0:
        raise ValueError("sampling.minimum_clearance must be finite and nonnegative")
    return budget, clearance


def prepare_sampling(config):
    """Limit configured size ranges once, before workers or scene collection start.

    This is an opening-width screen, not proof of three-finger grasp success.
    Positions use configured working regions; no episode-level workspace IK.
    """
    from scipy.optimize import minimize_scalar
    from .scene import Scene
    from .model import HAND_NAMES, native_position_bounds
    from controller.grasp import sample_hand_geometry

    config = deepcopy(config)
    _sampling_settings(config)
    reserve = config["sampling"].get("grasp_clearance", 0.)
    if (isinstance(reserve, bool) or not isinstance(reserve, (int, float))
            or not np.isfinite(reserve) or reserve < 0):
        raise ValueError("sampling.grasp_clearance must be finite and nonnegative (metres)")
    validate_objects(config["objects"])
    scene = Scene(config)
    lower, upper = native_position_bounds(scene.model, HAND_NAMES)
    def opening(angle):
        return sample_hand_geometry(scene, {"closure_samples": 2}, angle)[0][0][3]
    # Resolve thumb abduction only; do not run grasp search or simulate pickup.
    result = minimize_scalar(lambda angle: -opening(angle), bounds=(lower[0], upper[0]),
                             method="bounded")
    span = max(opening(angle) for angle in (lower[0], upper[0], result.x))
    usable = span - reserve
    if usable <= 0:
        raise ValueError("sampling.grasp_clearance must be smaller than the hand opening")
    for kind in config["objects"]["types"]:
        entry = config["objects"][kind]
        low, requested = variation_bounds(entry)
        nominal = ObjectGeometry(kind, entry["dimensions"], config["objects"]["segments"])
        width = min(nominal.size[:2])
        effective = min(requested, 100 * (usable / width - 1))
        if effective < low:
            raise ValueError(f"{kind}: minimum size exceeds usable hand opening {usable*1000:.1f} mm")
        entry["variation_percent"] = {"min": low, "max": effective}
        print(f"{kind}: size variation {low:g}% to {effective:.2f}% "
              f"(requested maximum {requested:g}%, hand opening {span*1000:.1f} mm, "
              f"grasp clearance {reserve*1000:g} mm, usable {usable*1000:.1f} mm)", flush=True)
    return config


def validate_sampling_domain(config):
    """Check maximum-size starting layouts before experiments, without robot IK.

    Each centre has a rectangular allowed region after table support is applied.
    For fixed footprints, maximum separation occurs at region corners: at most
    sixteen position pairs per family suffice. This is not graspability validation.
    """
    _, clearance = _sampling_settings(config)
    validate_objects(config["objects"])
    scene = config["scene"]
    table_low = np.asarray(scene["table_xy"]) - np.asarray(scene["table_size"][:2]) / 2
    table_high = np.asarray(scene["table_xy"]) + np.asarray(scene["table_size"][:2]) / 2
    for kind in config["objects"]["types"]:
        entry = config["objects"][kind]
        dimensions = {key: value * (1 + variation_bounds(entry)[1] / 100)
                      for key, value in entry["dimensions"].items()}
        geometry = ObjectGeometry(kind, dimensions, config["objects"]["segments"])
        if np.any(np.sort(geometry.size[:2]) > np.sort(scene["container_size"][:2])):
            raise ValueError(f"{kind}: maximum size exceeds the container opening; check dimensions/variation_percent")
        positions = []
        for name, footprint in zip(("carton", "container"), _footprint_offsets(scene, geometry.bounds)):
            variation = np.asarray(config["variation"][name + "_xy"], dtype=float)
            if variation.shape != (2, 2) or not np.isfinite(variation).all() or np.any(variation[:, 0] > variation[:, 1]):
                raise ValueError(f"Invalid variation bounds: {name}_xy")
            low = np.maximum(np.asarray(scene[name + "_xy"]) + variation[:, 0], table_low - footprint.min(0))
            high = np.minimum(np.asarray(scene[name + "_xy"]) + variation[:, 1], table_high - footprint.max(0))
            if np.any(low > high):
                raise ValueError(f"{kind}: maximum-size {name} footprint cannot fit on the table within its position ranges")
            positions.append(list(product(*zip(low, high))))
        if not any(invalid_layout(scene, {"object_bounds": geometry.bounds,
                       "carton_xy": a, "container_xy": b}, clearance) is None
                   for a, b in product(*positions)):
            raise ValueError(f"{kind}: maximum size cannot satisfy minimum_clearance={clearance:g} m "
                             "within the position ranges and table bounds")


def _draw_case(config, seed, rng, kind):
    """Independent uniform proposal; equal bounds keep a parameter fixed."""
    scene, variation = config["scene"], config["variation"]
    case = {"seed": int(seed), "object_type": kind}
    for field in ("carton_xy", "container_xy", "carton_size", "carton_mass", "sliding_friction"):
        if field == "carton_size":
            entry = config["objects"][kind]
            nominal = np.array([entry["dimensions"][key] for key in DIMENSIONS[kind]])
            low, high = variation_bounds(entry)
            sampled = rng.uniform(nominal * (1 + low / 100), nominal * (1 + high / 100))
            case["object_dimensions"] = dict(zip(DIMENSIONS[kind], sampled.tolist()))
            continue
        bounds = np.asarray(variation[field], dtype=float)
        shape = (2,) if field in ("carton_mass", "sliding_friction") else (len(scene[field]), 2)
        if bounds.shape != shape or not np.isfinite(bounds).all() or np.any(bounds[..., 0] > bounds[..., 1]):
            raise ValueError(f"Invalid variation bounds: {field}")
        value = rng.uniform(bounds[..., 0], bounds[..., 1])
        if field.endswith("_xy"):
            value += np.asarray(scene[field])
        case[field] = value.tolist() if isinstance(value, np.ndarray) else float(value)
    if min(case["carton_mass"], case["sliding_friction"]) <= 0:
        raise ValueError("Sampled dimensions, mass and friction must be positive")
    return case


def _supported_positions(config, case):
    """Map uniform position draws into working regions clipped to table support."""
    scene = config["scene"]
    half = np.asarray(scene["table_size"][:2]) / 2
    table_low, table_high = np.asarray(scene["table_xy"]) - half, np.asarray(scene["table_xy"]) + half
    for name, footprint in zip(("carton", "container"), _footprint_offsets(scene, case["object_bounds"])):
        field = name + "_xy"
        bounds = np.asarray(config["variation"][field]) + np.asarray(scene[field])[:, None]
        low = np.maximum(bounds[:, 0], table_low - footprint.min(0))
        high = np.minimum(bounds[:, 1], table_high - footprint.max(0))
        if np.any(low > high):
            return name + "_not_fully_supported_by_table"
        changed = (low != bounds[:, 0]) | (high != bounds[:, 1])
        if np.any(changed):
            fraction = np.divide(np.asarray(case[field]) - bounds[:, 0], bounds[:, 1] - bounds[:, 0],
                                 out=np.zeros(2), where=bounds[:, 1] > bounds[:, 0])
            position = np.asarray(case[field])
            position[changed] = (low + fraction * (high - low))[changed]
            case[field] = position.tolist()
    return None


def sample_case(config, seed):
    """Seeded proposals conditioned on valid geometry, never on controller success.

    Accepted variables are consequently not statistically independent. Rejected
    proposals are retained so the conditioning is visible and reproducible.
    """
    budget, clearance = _sampling_settings(config)
    validate_objects(config["objects"])
    rng, rejected = np.random.default_rng(seed), []
    kinds = config["objects"]["types"]
    # Choose once per episode, so difficult families are not silently undersampled.
    # A single type consumes no extra draw, retaining the original carton seeds.
    kind = kinds[0] if len(kinds) == 1 else kinds[int(rng.integers(len(kinds)))]
    for attempt in range(1, budget + 1):
        case = _draw_case(config, seed, rng, kind)
        try:
            geometry = ObjectGeometry(case["object_type"], case["object_dimensions"], config["objects"]["segments"])
        except ValueError as error:
            reason = str(error)
        else:
            case["carton_size"] = geometry.size.tolist()
            case["object_bounds"] = geometry.bounds.tolist()
            reason = _supported_positions(config, case) or invalid_layout(config["scene"], case, clearance)
            # Upright placement can rotate about z. This is a conservative
            # footprint screen, not a proof of graspability or execution success.
            if reason is None and np.any(np.sort(geometry.size[:2]) > np.sort(config["scene"]["container_size"][:2])):
                reason = "object_footprint_exceeds_container"
        if reason is None:
            case["sampling"] = {"attempts": attempt, "rejected": rejected}
            return case
        rejected.append({"reason": reason, "case": case})
    raise ValueError(f"No valid starting layout in {budget} proposals; check sampling domain. Last rejection: {reason}")
