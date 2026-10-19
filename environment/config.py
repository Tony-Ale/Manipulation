"""Small shared YAML and artifact helpers; paths are relative to the project."""

from datetime import datetime, timezone
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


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
    """Read one configuration, without legacy schemas or fallback settings."""
    result = yaml.load((ROOT / path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    if not isinstance(result, dict):
        raise ValueError("Configuration must be a mapping")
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
