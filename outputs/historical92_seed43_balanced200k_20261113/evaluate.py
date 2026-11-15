"""Evaluate a saved policy with the main experimental controller and frozen generator."""
import argparse
import hashlib
from inspect import getfile
import json
from pathlib import Path
from unittest.mock import patch

import torch

from controller.grasp_network import Generator
from environment.config import write_json
import rl.env as adapter
from rl.splits import digest, source_hashes
from outputs.force_features_fresh_20261104.reward import grasp_objective
from outputs.learning_decline_20261105.approach import SafeApproachEnv
from outputs.mug_clean_fresh_20261103 import snapshot_eval
from .runtime import VARIANTS, control_provenance, control_scope, resolve_variant


def evaluate(checkpoint, output=None, *, cases=None, finger_correction=None,
             controller_config=None, unloaded_effort=None):
    checkpoint = Path(checkpoint).resolve()
    run = checkpoint.parent.parent
    if finger_correction is None and controller_config is None and unloaded_effort is None:
        manifest = json.loads((run / 'manifest.json').read_text())
        finger_correction = manifest.get('unloaded_finger_correction')
        if finger_correction is None:
            unloaded_effort = manifest.get('unloaded_effort_correction')
    variant = resolve_variant(finger_correction, config_path=controller_config, enabled=unloaded_effort)
    output = (Path(output) if output is not None else
              run / f'evaluations_fingers_{variant}' / checkpoint.name).resolve()
    if cases is None:
        cases = json.loads((Path('outputs') / run.name / 'cases.json').read_text())
    identity = dict(checkpoint=str(checkpoint), cases_sha256=digest(cases),
        artifacts={name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
                   for name in ('policy.zip', 'normalization.pkl', 'grasp_generator.pt')},
        settings_sha256={name: hashlib.sha256((run / name).read_bytes()).hexdigest()
                         for name in ('manifest.json', 'configuration.json')},
        experiment_sha256={obj.__module__: hashlib.sha256(Path(getfile(obj)).read_bytes()).hexdigest()
                           for obj in (grasp_objective, SafeApproachEnv)},
        runtime_sha256=source_hashes(), **control_provenance(variant))
    identity_path = output / 'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('Evaluation settings changed; use a new output directory')
    elif output.exists() and any(output.iterdir()):
        raise ValueError('Refusing to reuse existing results without matching experimental identity')
    output.mkdir(parents=True, exist_ok=True)
    write_json(identity_path, identity)
    torch.set_num_threads(1)
    saved = torch.load(checkpoint / 'grasp_generator.pt', weights_only=True, map_location='cpu')
    network = Generator(saved['config']).eval()
    network.load_state_dict(saved['state'])
    network.requires_grad_(False)
    generate = Generator.generate
    with control_scope(variant), \
            patch.object(adapter, 'grasp_objective', grasp_objective), \
            patch.object(snapshot_eval, 'ResidualEnv', SafeApproachEnv), \
            patch.object(Generator, 'generate', lambda self, p, c, n: generate(self, p, c, self.proposals)):
        snapshot_eval.evaluate(run, cases, output, 'current', network, checkpoint=checkpoint)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--controller-config', type=Path, help='Override saved selection with experimental YAML')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--finger-correction', choices=VARIANTS)
    selection.add_argument('--original-control', action='store_true', help='Alias for --finger-correction off')
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, controller_config=args.controller_config,
             finger_correction='off' if args.original_control else args.finger_correction)
