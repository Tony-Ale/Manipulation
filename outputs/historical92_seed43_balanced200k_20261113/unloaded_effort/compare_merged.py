"""Replay the historical failed scenes with the merged finger correction."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from controller.acquisition import GraspAcquisition
from controller.grasp_network import Generator
from environment.config import write_json
import rl.env as adapter
from rl.evaluate import rollout
from rl.splits import digest, source_hashes
from rl.training import load_agent
from outputs.force_features_fresh_20261104.reward import grasp_objective
from outputs.merged_best_100k_corrections import fingers
from . import evaluate as previous

OUT = previous.ROOT / 'merged_comparison'


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    protocol = json.loads((previous.ROOT / 'protocol.json').read_text())
    protected = protocol['production_sha256']
    assert all(checksum(path) == value for path, value in protected.items())
    assert all(checksum(previous.CHECKPOINT / name) == value
               for name, value in protocol['artifacts'].items())
    cases = json.loads((previous.STUDY / 'cases.json').read_text())
    original = {c['seed']: json.loads((previous.REFERENCE / f"{c['seed']}.json").read_text())
                for c in cases}
    historical = {c['seed']: json.loads((previous.RESULTS / f"{c['seed']}.json").read_text())
                  for c in cases}
    failures = [c for c in cases if not original[c['seed']]['success']]
    assert len(failures) == 22
    selected = failures + [next(c for c in cases if c['seed'] == 96045)]
    identity = dict(checkpoint=str(previous.CHECKPOINT), cases_sha256=digest(selected),
                    artifacts=protocol['artifacts'], production_sha256=protected,
                    correction_sha256=checksum(fingers.__file__), training=False,
                    historical_results_sha256=digest(historical))
    OUT.mkdir(exist_ok=True)
    identity_path = OUT / 'identity.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity, 'Comparison identity changed'
    else:
        write_json(identity_path, identity)
    manifest = json.loads((previous.RUN / 'manifest.json').read_text())
    environment = deepcopy(manifest['resolved_environment'])
    environment['viewer'].update(mode='off', width=400, height=300, show_status=False)
    controller = manifest['resolved_controller']
    config = json.loads((previous.RUN / 'configuration.json').read_text())
    saved = torch.load(previous.CHECKPOINT / 'grasp_generator.pt', weights_only=True, map_location='cpu')
    network = Generator(saved['config']).eval()
    network.load_state_dict(saved['state'])
    network.requires_grad_(False)
    factory = lambda case=None: previous.EvidenceEnv(environment, controller, config,
                                                   case=case, grasp_network=network)
    generate = Generator.generate
    started = perf_counter()
    with patch.object(Generator, 'generate', lambda self, p, c, n: generate(self, p, c, self.proposals)), \
            patch.object(adapter, 'grasp_objective', grasp_objective), \
            patch.object(GraspAcquisition, 'pressure_command', fingers.pressure_command):
        model, normalizer = load_agent(previous.CHECKPOINT, factory)
        weights = {key: value.clone() for key, value in model.policy.state_dict().items()}
        predict = lambda obs: model.predict(normalizer.normalize_obs(obs), deterministic=True)[0]
        rows = []
        try:
            for case in selected:
                seed = case['seed']
                path = OUT / f'{seed}.json'
                if path.exists():
                    result = json.loads(path.read_text())
                else:
                    env = factory(case)
                    info = rollout(lambda unused: env, case, predict)
                    result = {key: info.get(key) for key in (
                        'success', 'plan_available', 'completed', 'collision_seconds', 'status',
                        'error', 'error_phase', 'metrics', 'neural_proposal_rank', 'grasp_source')}
                    result['render_errors'] = env.render_errors
                    if result['success'] != historical[seed]['success']:
                        env.save_changed_case(path)
                    write_json(path, result)
                rows.append(dict(seed=seed, object_type=case['object_type'],
                    role='failure' if not original[seed]['success'] else 'regression_control',
                    original=original[seed], historical=historical[seed], merged=result))
                failed = [r for r in rows if r['role'] == 'failure']
                summary = dict(status='complete' if len(rows) == len(selected) else 'running',
                    evaluated=len(rows), expected=len(selected),
                    failure_count=len(failed),
                    historical_rescues=sum(r['historical']['success'] for r in failed),
                    merged_rescues=sum(r['merged']['success'] for r in failed),
                    gained=[r['seed'] for r in rows if not r['historical']['success'] and r['merged']['success']],
                    lost=[r['seed'] for r in rows if r['historical']['success'] and not r['merged']['success']],
                    rows=rows)
                write_json(OUT / 'progress.json', summary)
                print(json.dumps(dict(evaluated=len(rows), seed=seed, object=case['object_type'],
                    historical=historical[seed]['success'], merged=result['success'],
                    historical_rescues=summary['historical_rescues'], merged_rescues=summary['merged_rescues'],
                    gained=summary['gained'], lost=summary['lost'],
                    eta_minutes=(perf_counter()-started)/len(rows)*(len(selected)-len(rows))/60)), flush=True)
            assert all(torch.equal(value, model.policy.state_dict()[key]) for key, value in weights.items())
            assert all(torch.equal(value, network.state_dict()[key]) for key, value in saved['state'].items())
            assert all(checksum(path) == value for path, value in protected.items())
            summary['verification'] = dict(policy_weights_unchanged=True, generator_weights_unchanged=True,
                                           production_unchanged=True, optimizer_updates=0)
            write_json(OUT / 'summary.json', summary)
        finally:
            normalizer.close()


if __name__ == '__main__':
    main()
