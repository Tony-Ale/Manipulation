"""Scoped controller correction for this experiment, never installed on import."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
from unittest.mock import patch

from controller import acquisition
from controller.acquisition import GraspAcquisition
from environment.config import load_yaml
from outputs.merged_best_100k_corrections import fingers
from .unloaded_effort import control

DEFAULT_CONFIG = Path(__file__).with_name('controller.yaml')
VARIANTS = ('merged', 'reference', 'off')


def resolve_variant(variant=None, *, config_path=None, enabled=None):
    """Read experiment defaults or preserve the earlier Boolean API's meaning."""
    if isinstance(variant, bool):
        if enabled is not None:
            raise ValueError('Specify one finger correction selection')
        enabled, variant = variant, None
    if enabled is not None:
        if type(enabled) is not bool or variant is not None or config_path is not None:
            raise ValueError('Specify a variant or a Boolean correction switch')
        variant = 'reference' if enabled else 'off'
    if variant is None:
        settings = load_yaml(config_path or DEFAULT_CONFIG)
        if set(settings) != {'unloaded_finger_correction'}:
            raise ValueError('Expected only unloaded_finger_correction in experimental controller config')
        variant = settings['unloaded_finger_correction']
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError('unloaded_finger_correction must be merged, reference or off')
    return variant


@contextmanager
def control_scope(variant=None, *, enabled=None):
    variant = resolve_variant(variant, enabled=enabled)
    command = {'merged': fingers.pressure_command, 'reference': control.pressure_command,
               'off': control.ORIGINAL_PRESSURE_COMMAND}[variant]
    with patch.object(GraspAcquisition, 'pressure_command', command):
        yield


def control_provenance(variant=None, *, enabled=None):
    variant = resolve_variant(variant, enabled=enabled)
    source = {'merged': Path(fingers.__file__), 'reference': Path(control.__file__),
              'off': Path(acquisition.__file__)}[variant]
    return dict(unloaded_finger_correction=variant,
                unloaded_effort_correction=variant != 'off',
                unloaded_effort_source_sha256=hashlib.sha256(
                    source.read_bytes()).hexdigest())
