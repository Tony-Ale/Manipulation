"""Seeded evaluation cases and provenance, independent of controller outcomes."""

from copy import deepcopy
import hashlib
import json

import numpy as np

from environment.cases import sample_case
from environment.config import ROOT


def digest(value):
    """Hash resolved data independently of dictionary ordering or file formatting."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def task_configuration(environment, controller):
    """Viewer and output choices do not change the task's physics or controller."""
    environment = deepcopy(environment)
    for key in ("viewer", "output", "run"):
        environment.pop(key, None)
    return {"environment": environment, "controller": controller}


def source_hashes():
    """Record the runtime revision without requiring a Git repository."""
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for package in ("environment", "controller", "rl")
            for path in sorted((ROOT / package).rglob("*.py"))}


def input_hashes(environment, controller):
    """Include the native robot asset files and the demonstration's frozen inputs."""
    demo = ROOT / controller["demonstration"]
    inputs = [demo]
    inputs.extend(path for path in (ROOT / environment["robot"]).parent.rglob("*") if path.is_file())
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(set(inputs))}


def prepare_validation_cases(environment, rl_config):
    """Fix periodic scenes with a private RNG; experimenters choose split separation."""
    settings = rl_config["validation"]
    rng = np.random.default_rng(settings["seed"])
    seeds = rng.integers(0, 2**32, size=settings["episodes"])
    return [sample_case(environment, int(seed)) for seed in seeds]


def prepare_test_cases(environment, rl_config):
    """Generate final scenes from consecutive seeds using the shared scene sampler."""
    settings = rl_config["test"]
    first, count = settings["seed"], settings["episodes"]
    return [sample_case(environment, seed) for seed in range(first, first + count)]
