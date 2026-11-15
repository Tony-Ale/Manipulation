"""Fresh corrected experimental PPO, with the unchanged balanced 100-scene bank."""
import argparse
from copy import deepcopy
import json
from math import ceil
from pathlib import Path
from unittest.mock import patch

from outputs.historical92_four_objects_200k_20261113 import run as shared
from outputs.historical92_seed43_balanced200k_20261113.runtime import (
    VARIANTS, control_provenance, control_scope, resolve_variant)

ROOT = Path(__file__).resolve().parent
RUN = Path('runs') / ROOT.name
REFERENCE = Path('outputs/historical92_seed43_balanced200k_20261113')
STEPS = 500000
EVALUATIONS = [ceil(step / 1024) * 1024 for step in range(50000, STEPS + 1, 50000)]


def balanced_cases(environment, config):
    return deepcopy(json.loads((REFERENCE / 'cases.json').read_text()))


def main(*, finger_correction=None, controller_config=None):
    variant = resolve_variant(finger_correction, config_path=controller_config)
    provenance = dict(control_provenance(variant), requested_steps=STEPS,
                      balanced_cases_source=str(REFERENCE / 'cases.json'))
    with control_scope(variant), patch.object(shared, 'ROOT', ROOT), \
            patch.object(shared, 'RUN', RUN), \
            patch.object(shared, 'EVALUATIONS', EVALUATIONS), \
            patch.object(shared, 'prepare_test_cases', balanced_cases):
        shared.main(seed=43, total_timesteps=STEPS, experiment_provenance=provenance)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller-config', type=Path, help='Experimental controller YAML')
    parser.add_argument('--finger-correction', choices=VARIANTS)
    args = parser.parse_args()
    main(finger_correction=args.finger_correction, controller_config=args.controller_config)
