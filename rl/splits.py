"""Seeded evaluation cases and provenance, independent of controller outcomes."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from environment.cases import object_quotas, sample_case, sample_object_type
from environment.config import ROOT


def digest(value):
    """Hash resolved data independently of dictionary ordering or file formatting."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_hashes():
    """Record the runtime revision without requiring a Git repository."""
    sources = [path for package in ("environment", "controller", "rl")
               for path in sorted((ROOT / package).rglob("*.py"))]
    sources.append(ROOT / "controller/_distance_batch.c")
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources}


def native_provenance():
    """Identify the optional geometry helper and the dispatch used for rigid G1 scenes."""
    import controller.native as native

    source = Path(native.__file__).with_name("_distance_batch.c")
    binary = source.with_suffix(".dll" if sys.platform == "win32" else ".so")
    available = native._batch is not None
    return {
        "source": source.name, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "binary": binary.name,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest() if binary.is_file() else None,
        "available": available,
        "active": available and native.mujoco.mj_geomDistance is native._distance_query,
        "contact_derivatives_active_for_rigid_models": native._contact_batch is not None,
        "mujoco_version": native.mujoco.__version__,
    }


def input_hashes(environment, controller):
    """Include the native robot asset files and the demonstration's frozen inputs."""
    demo = ROOT / controller["demonstration"]
    inputs = [demo]
    inputs.extend(path for path in (ROOT / environment["robot"]).parent.rglob("*") if path.is_file())
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(set(inputs))}


def case_seeds(environment, settings):
    """Select evaluation seeds without building any scene geometry."""
    first, count = settings["seed"], settings["episodes"]
    if not settings.get("balance_objects", False):
        return range(first, first + count)

    types = environment["objects"]["types"]
    remaining = object_quotas(types, count)
    seeds = []
    for seed in range(first, 2**32):
        kind = sample_object_type(types, np.random.default_rng(seed))
        if remaining[kind] == 0:
            continue
        seeds.append(seed)
        remaining[kind] -= 1
        if len(seeds) == count:
            return seeds
    raise ValueError(f"Cannot balance {count} scenes from seed {first} before the maximum episode seed {2**32 - 1}")


def prepare_cases(environment, settings):
    """Select scenes in seed order, optionally balancing the enabled object types."""
    return [sample_case(environment, seed) for seed in case_seeds(environment, settings)]
