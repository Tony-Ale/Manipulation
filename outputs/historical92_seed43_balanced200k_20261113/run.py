"""Fresh seed-43 experimental PPO with the tested unloaded-finger correction."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

from environment.objects import ObjectGeometry
from outputs.historical92_four_objects_200k_20261113 import run as shared
from .runtime import VARIANTS, control_provenance, control_scope, resolve_variant

ROOT = Path(__file__).resolve().parent
RUN = Path('runs') / ROOT.name


def balanced_cases(environment, config):
    setup = json.loads((shared.SOURCE / 'settings.json').read_text())
    cases = deepcopy(setup['cases'])
    for case in cases:
        family = case['object_type']
        old = setup['environment']['objects'][family]['dimensions']
        current = environment['objects'][family]['dimensions']
        case['object_dimensions'] = {
            name: value * current[name] / old[name]
            for name, value in case['object_dimensions'].items()
        }
        geometry = ObjectGeometry(family, case['object_dimensions'], environment['objects']['segments'])
        case['carton_size'] = geometry.size.tolist()
        case['object_bounds'] = geometry.bounds.tolist()
    assert Counter(c['object_type'] for c in cases) == {
        'bottle': 25, 'cup': 25, 'triangular_prism': 25, 'l_block': 25}
    assert len({case['seed'] for case in cases}) == 100
    return cases


def main(*, run_id=None, finger_correction=None, controller_config=None, unloaded_effort=None):
    variant = resolve_variant(finger_correction, config_path=controller_config, enabled=unloaded_effort)
    suffix = {'merged': '_unloaded_effort_merged', 'reference': '_unloaded_effort', 'off': ''}[variant]
    name = run_id or ROOT.name + suffix
    if not name or name in ('.', '..') or Path(name).name != name:
        raise ValueError('run_id must be a directory name, not a path')
    # Keep the original settings, checkpoints and evaluation records immutable.
    with control_scope(variant), \
            patch.object(shared, 'ROOT', ROOT.parent / name), \
            patch.object(shared, 'RUN', RUN.parent / name), \
            patch.object(shared, 'prepare_test_cases', balanced_cases):
        shared.main(seed=43, experiment_provenance=control_provenance(variant))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', help='New experiment directory name; existing runs are never overwritten')
    parser.add_argument('--controller-config', type=Path, help='Experimental controller YAML')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--finger-correction', choices=VARIANTS)
    selection.add_argument('--original-control', action='store_true', help='Alias for --finger-correction off')
    args = parser.parse_args()
    main(run_id=args.run_id, controller_config=args.controller_config,
         finger_correction='off' if args.original_control else args.finger_correction)
