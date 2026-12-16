"""Small shared YAML and artifact helpers; paths are relative to the project."""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

SCENE_SAMPLING_RANGES = {
    "object_xy": [[0.0, 0.03], [-0.01, 0.04]],  # x/y offsets from the object start, metres
    "container_xy": [[-0.013, 0.0], [0.0, 0.06]],  # x/y offsets from the container start, metres
    "object_mass": [0.09, 0.11],  # kg
    "sliding_friction": [0.9, 1.1],
}


def environment_fields(config):
    """Supply the sampler's internal scene ranges and nominal physical properties."""
    if "variation" not in config:
        config = {**config, "variation": deepcopy(SCENE_SAMPLING_RANGES)}
    scene = config["scene"]
    if "object_mass" not in scene or "sliding_friction" not in scene:
        config = {**config, "scene": {"object_mass": 0.10, "sliding_friction": 1.0, **scene}}
    return config


class UniqueLoader(yaml.SafeLoader):
    """Reject duplicate settings rather than silently overriding them."""


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Duplicate or non-string YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_yaml(path):
    """Read one YAML configuration and resolve environment defaults."""
    result = yaml.load((ROOT / path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    if not isinstance(result, dict):
        raise ValueError("Configuration must be a mapping")
    if "scene" in result and "objects" in result:
        require_keys(result["objects"], "types segments variation_percent")
        if not isinstance(result["scene"], dict):
            raise ValueError("scene must be a mapping")
        if "variation" in result or {"object_mass", "sliding_friction"}.intersection(result["scene"]):
            raise ValueError("Scene sampling ranges, object mass and sliding friction are internal; "
                             "set object size variation in objects.variation_percent")
        return environment_fields(result)
    return result


def require_keys(values, names):
    """Catch unused or misspelled settings without a compatibility schema."""
    expected = set(names.split())
    if not isinstance(values, dict) or set(values) != expected:
        raise ValueError(f"Expected settings: {', '.join(sorted(expected))}")


def write_json(path, value):
    """Write strict JSON; numerical corruption is not a valid result."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def new_output(base):
    """Allocate a fresh run directory; never overwrite earlier evidence."""
    path = ROOT / base / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path.mkdir(parents=True, exist_ok=False)
    return path
