"""Reproducible scene variation, independent of controller outcomes."""

from itertools import product
from copy import deepcopy

import numpy as np

from .config import environment_fields, require_keys
from .objects import DIMENSIONS, ObjectGeometry, resolve_objects, variation_bounds


def _footprint_offsets(scene, bounds, case):
    """Conservative rectangular footprints, including the rotated mug handle."""
    angle = np.deg2rad(case.get("object_yaw_deg", scene["object_yaw_deg"]))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    low, high = np.asarray(bounds)[:, :2]
    corners = np.array([low, [high[0], low[1]], high, [low[0], high[1]]])
    container_half = np.asarray(case.get("container_size", scene["container_size"])[:2]) / 2 + scene["wall_thickness"]
    container = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * container_half
    return corners @ rotation.T, container


def footprint_clearance(scene, case, *, offsets=None):
    """Euclidean gap between footprint bounds; touching/overlapping returns zero.

    Bounds are conservative for round shapes and hollow handles. They guarantee
    clearance without claiming to be the exact distance between curved surfaces.
    """
    a, b = offsets if offsets is not None else _footprint_offsets(scene, case["object_bounds"], case)
    a, b = a + case["object_xy"], b + case["container_xy"]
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


def invalid_layout(scene, case, minimum_clearance=0., *, offsets=None):
    """Check starting clearance and full table support using the same footprints."""
    if offsets is None:
        offsets = _footprint_offsets(scene, case["object_bounds"], case)
    gap = footprint_clearance(scene, case, offsets=offsets)
    if gap <= 0:
        return "object_container_footprints_not_separated"
    if gap < minimum_clearance:
        return "object_container_clearance_below_minimum"
    table_half = np.asarray(scene["table_size"][:2]) / 2
    for name, footprint in zip(("object", "container"), offsets):
        vertices = footprint + case[name + "_xy"] - scene["table_xy"]
        if np.any(np.abs(vertices) > table_half):
            return name + "_not_fully_supported_by_table"
    return None


def _sampling_settings(config):
    """Validate sampler settings without consuming randomness."""
    settings = config["sampling"]
    require_keys(settings, "max_attempts minimum_clearance grasp_clearance minimum_dimension")
    budget, clearance = settings["max_attempts"], settings["minimum_clearance"]
    if type(budget) is not int or budget < 1:
        raise ValueError("sampling.max_attempts must be a positive integer")
    if isinstance(clearance, bool) or not isinstance(clearance, (int, float)) or not np.isfinite(clearance) or clearance < 0:
        raise ValueError("sampling.minimum_clearance must be finite and nonnegative")
    floor = settings["minimum_dimension"]
    if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not np.isfinite(floor) or floor < 0:
        raise ValueError("sampling.minimum_dimension must be finite and nonnegative (metres)")
    if "scene_variation" in config:
        variation = config["scene_variation"]
        keys = "object_yaw_deg minimum_opening_clearance"
        for key in ("fit_demonstration", "fit_all_yaws"):
            if key in variation:
                keys += f" {key}"
        require_keys(variation, keys)
        if not isinstance(variation.get("fit_all_yaws", False), bool):
            raise ValueError("scene_variation.fit_all_yaws must be a boolean")
        yaw = np.asarray(variation["object_yaw_deg"])
        if (yaw.shape != (2,) or yaw.dtype.kind not in "ifu" or not np.isfinite(yaw).all()
                or not 0 <= yaw[1] - float(yaw[0]) <= 360):
            raise ValueError("scene_variation.object_yaw_deg must be an increasing range of up to 360 degrees")
        margin = variation["minimum_opening_clearance"]
        if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not np.isfinite(margin) or margin < 0:
            raise ValueError("scene_variation.minimum_opening_clearance must be finite and nonnegative (metres per side)")
    return budget, clearance


def _tight_openings(geometry, maximum, margin, *, fit_all_yaws=False):
    """Find minimum upright openings with clearance on both sides of each axis."""
    if fit_all_yaws:
        candidates = np.full((1, 2), geometry.footprint_diameter + 2 * margin)
    else:
        span = geometry.size[:2] + 2 * margin
        candidates = np.stack((span, span[::-1]))
    return candidates[np.all(candidates <= maximum, axis=1)]


def _size_bounds(kind, entry, floor):
    """Family percentage range and per-feature lower percentages in DIMENSIONS order."""
    low, high = variation_bounds(entry)
    keys = DIMENSIONS[kind]
    if not floor:
        return low, high, [low] * len(keys)
    spans = [entry["dimensions"][k] * (2 if k.endswith("radius") else 1) for k in keys]
    eligible = [span for span in spans if span >= floor]
    if eligible:
        low = max(low, 100 * (floor / min(eligible) - 1))
    lows = [max(0., low) if span < floor else low for span in spans]
    if max(lows) > high:
        raise ValueError(f"{kind}: requested maximum {high:g}% conflicts with sampling.minimum_dimension")
    return low, high, lows


def prepare_sampling(config):
    """Limit configured size ranges once, before workers or scene collection start.

    This is an opening-width screen, not proof of three-finger grasp success.
    Positions use configured working regions; no episode-level workspace IK.
    """
    from scipy.optimize import minimize_scalar
    from .scene import Scene
    from .model import HAND_NAMES, native_position_bounds
    from controller.grasp import open_hand_aperture

    config = deepcopy(environment_fields(config))
    _sampling_settings(config)
    reserve = config["sampling"]["grasp_clearance"]
    if (isinstance(reserve, bool) or not isinstance(reserve, (int, float))
            or not np.isfinite(reserve) or reserve < 0):
        raise ValueError("sampling.grasp_clearance must be finite and nonnegative (metres)")
    config["objects"] = resolve_objects(config["objects"])
    scene = Scene(config)
    lower, upper = native_position_bounds(scene.model, HAND_NAMES)
    opening = open_hand_aperture(scene)
    # Resolve thumb abduction only; do not run grasp search or simulate pickup.
    result = minimize_scalar(lambda angle: -opening(angle), bounds=(lower[0], upper[0]),
                             method="bounded")
    span = max(opening(angle) for angle in (lower[0], upper[0], result.x))
    usable = span - reserve
    if usable <= 0:
        raise ValueError("sampling.grasp_clearance must be smaller than the hand opening")
    for kind in config["objects"]["types"]:
        entry = config["objects"][kind]
        low, requested, lows = _size_bounds(kind, entry, config["sampling"]["minimum_dimension"])
        nominal = ObjectGeometry(kind, entry["dimensions"], config["objects"]["segments"])
        width = min(nominal.size[:2])
        effective = min(requested, 100 * (usable / width - 1))
        if effective < max(lows):
            raise ValueError(f"{kind}: minimum size exceeds usable hand opening {usable*1000:.1f} mm")
        if effective < requested or low > variation_bounds(entry)[0]:
            print(f"Size limits | {kind}: {low:+.1f}% to {effective:+.1f}%", flush=True)
        entry["variation_percent"] = {"min": low, "max": effective}
    return config


def validate_sampling_domain(config):
    """Screen maximum sizes and impossible working regions without robot IK.

    With variable footprints, the exact support and gap checks run on each draw.
    """
    config = environment_fields(config)
    _, clearance = _sampling_settings(config)
    objects = resolve_objects(config["objects"])
    scene = config["scene"]
    table_low = np.asarray(scene["table_xy"]) - np.asarray(scene["table_size"][:2]) / 2
    table_high = np.asarray(scene["table_xy"]) + np.asarray(scene["table_size"][:2]) / 2
    for kind in objects["types"]:
        entry = objects[kind]
        dimensions = {key: value * (1 + variation_bounds(entry)[1] / 100)
                      for key, value in entry["dimensions"].items()}
        geometry = ObjectGeometry(kind, dimensions, objects["segments"])
        settings = config.get("scene_variation", {})
        tight = _tight_openings(geometry, scene["container_size"][:2],
                                settings.get("minimum_opening_clearance", 0.),
                                fit_all_yaws=settings.get("fit_all_yaws", False))
        if not len(tight):
            raise ValueError(f"{kind}: maximum size exceeds the container opening with the requested clearance")
        positions = []
        bounds = geometry.bounds
        layout = {}
        if settings:
            yaw_low, yaw_high = settings["object_yaw_deg"]
            layout = {"object_yaw_deg": yaw_low, "container_size": tight.min(axis=0)}
            if yaw_low != yaw_high:
                # This square lies inside the rectangular footprint at every yaw. Only
                # reject regions that cannot fit even this common part of the footprint.
                radius = min((-bounds[0, :2]).min(), bounds[1, :2].min())
                bounds = np.full((2, 2), radius / np.sqrt(2.)) * [[-1.], [1.]]
                layout["object_yaw_deg"] = 0.
        offsets = _footprint_offsets(scene, bounds, layout)
        for name, footprint in zip(("object", "container"), offsets):
            variation = np.asarray(config["variation"][name + "_xy"], dtype=float)
            if variation.shape != (2, 2) or not np.isfinite(variation).all() or np.any(variation[:, 0] > variation[:, 1]):
                raise ValueError(f"Invalid variation bounds: {name}_xy")
            low = np.maximum(np.asarray(scene[name + "_xy"]) + variation[:, 0], table_low - footprint.min(0))
            high = np.minimum(np.asarray(scene[name + "_xy"]) + variation[:, 1], table_high - footprint.max(0))
            if np.any(low > high):
                raise ValueError(f"{kind}: maximum-size {name} footprint cannot fit on the table within its position ranges")
            positions.append(list(product(*zip(low, high))))
        if not any(invalid_layout(scene, {"object_bounds": geometry.bounds,
                       "object_xy": a, "container_xy": b}, clearance, offsets=offsets) is None
                   for a, b in product(*positions)):
            raise ValueError(f"{kind}: maximum size cannot satisfy minimum_clearance={clearance:g} m "
                             "within the position ranges and table bounds")


def _draw_case(config, seed, rng, kind, entry):
    """Independent uniform proposal; equal bounds keep a parameter fixed."""
    scene, variation = config["scene"], config["variation"]
    case = {"seed": int(seed), "object_type": kind}
    for field in ("object_xy", "container_xy", "object_size", "object_mass", "sliding_friction"):
        if field == "object_size":
            nominal = np.array([entry["dimensions"][key] for key in DIMENSIONS[kind]])
            _, high, lows = _size_bounds(kind, entry, config["sampling"]["minimum_dimension"])
            sampled = rng.uniform(nominal * (1 + np.asarray(lows) / 100), nominal * (1 + high / 100))
            case["object_dimensions"] = dict(zip(DIMENSIONS[kind], sampled.tolist()))
            continue
        bounds = np.asarray(variation[field], dtype=float)
        shape = (2,) if field in ("object_mass", "sliding_friction") else (len(scene[field]), 2)
        if bounds.shape != shape or not np.isfinite(bounds).all() or np.any(bounds[..., 0] > bounds[..., 1]):
            raise ValueError(f"Invalid variation bounds: {field}")
        value = rng.uniform(bounds[..., 0], bounds[..., 1])
        if field.endswith("_xy"):
            value += np.asarray(scene[field])
        case[field] = value.tolist() if isinstance(value, np.ndarray) else float(value)
    if min(case["object_mass"], case["sliding_friction"]) <= 0:
        raise ValueError("Sampled dimensions, mass and friction must be positive")
    return case


def _supported_positions(config, case, offsets):
    """Map uniform position draws into working regions clipped to table support."""
    scene = config["scene"]
    half = np.asarray(scene["table_size"][:2]) / 2
    table_low, table_high = np.asarray(scene["table_xy"]) - half, np.asarray(scene["table_xy"]) + half
    for name, footprint in zip(("object", "container"), offsets):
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
    """Return a serializable scene for a benchmark or later replay."""
    return sample_case_geometry(config, seed)[0]


def sample_object_type(types, rng):
    """Draw the episode's family. A single enabled family consumes no draw."""
    return types[0] if len(types) == 1 else types[int(rng.integers(len(types)))]


def object_quotas(types, count):
    """Split count evenly, giving any extra scenes to the first configured types."""
    each, extra = divmod(count, len(types))
    return {kind: each + (i < extra) for i, kind in enumerate(types)}


def sample_case_geometry(config, seed):
    """Seeded proposals conditioned on valid geometry, never on controller success.

    Accepted variables are consequently not statistically independent. Rejected
    proposals are retained so the conditioning is visible and reproducible.
    """
    config = environment_fields(config)
    budget, clearance = _sampling_settings(config)
    objects = resolve_objects(config["objects"])
    rng, rejected = np.random.default_rng(seed), []
    # Choose once per episode, so difficult families are not silently undersampled.
    kind = sample_object_type(objects["types"], rng)
    scene = config["scene"]
    variation = config.get("scene_variation")
    if variation:
        # Independent draws preserve the geometry/physics seed stream of the fixed-opening benchmark.
        scene_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        maximum = np.asarray(scene["container_size"][:2])
    for attempt in range(1, budget + 1):
        case = _draw_case(config, seed, rng, kind, objects[kind])
        try:
            geometry = ObjectGeometry(kind, case["object_dimensions"], objects["segments"])
        except ValueError as error:
            reason = str(error)
        else:
            case["object_size"] = geometry.size.tolist()
            case["object_bounds"] = geometry.bounds.tolist()
            if variation:
                case["object_yaw_deg"] = float(scene_rng.uniform(*variation["object_yaw_deg"]))
                tight = _tight_openings(geometry, maximum, variation["minimum_opening_clearance"],
                                        fit_all_yaws=variation.get("fit_all_yaws", False))
                if not len(tight):
                    rejected.append({"reason": "object_footprint_exceeds_container", "case": case})
                    continue
                lower = tight[scene_rng.integers(len(tight))]
                # One uniform draw covers the whole range from a snug fit to the maximum opening.
                fraction = scene_rng.random()
                opening = lower + fraction * (maximum - lower)
                case["container_size"] = [*opening.tolist(), scene["container_size"][2]]
            offsets = _footprint_offsets(scene, geometry.bounds, case)
            reason = _supported_positions(config, case, offsets) or invalid_layout(
                config["scene"], case, clearance, offsets=offsets)
            if reason is None and variation and "fit_demonstration" in variation:
                from controller.demonstration.reference import prepare_demonstration
                from .planned_opening import fit_opening
                demonstration = prepare_demonstration({"demonstration": variation["fit_demonstration"]})
                if not fit_opening(config, case, geometry, demonstration, fraction):
                    reason = "planned_footprint_exceeds_available_opening"
            # Upright placement can rotate about z. This is a conservative
            # footprint screen, not a proof of graspability or execution success.
            if not variation and reason is None and np.any(np.sort(geometry.size[:2]) > np.sort(scene["container_size"][:2])):
                reason = "object_footprint_exceeds_container"
        if reason is None:
            case["sampling"] = {"attempts": attempt, "rejected": rejected}
            return case, geometry
        rejected.append({"reason": reason, "case": case})
    raise ValueError(f"No valid starting layout in {budget} proposals; check sampling domain. Last rejection: {reason}")
