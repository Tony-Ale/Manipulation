"""Play all failed L-block scenes from the paired 100k evaluation."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import torch
from controller.grasp_network import Generator
from environment.visualization.session import ViewerClosed
from rl.evaluate import rollout
from rl.training import load_agent
from outputs.learning_decline_20261105.approach import SafeApproachEnv

ROOT = Path(__file__).resolve().parent
RUN = Path('runs') / ROOT.name
CHECKPOINT = RUN / 'checkpoints/postupdate_000100352'


def main(seed=None):
    torch.set_num_threads(1)
    manifest = json.loads((RUN / 'manifest.json').read_text())
    environment = deepcopy(manifest['resolved_environment'])
    controller = manifest['resolved_controller']
    config = json.loads((RUN / 'configuration.json').read_text())
    cases = json.loads((ROOT / 'cases.json').read_text())
    failed = [case for case in cases if case['object_type'] == 'l_block' and not json.loads(
        (RUN / 'evaluations' / CHECKPOINT.name / f"{case['seed']}.json").read_text())['success']]
    assert len(failed) == 11
    selected = failed if seed is None else [case for case in cases if case['seed'] == seed]
    if not selected or any(case['object_type'] != 'l_block' for case in selected):
        raise ValueError('Select a saved L-block scene')
    saved = torch.load(CHECKPOINT / 'grasp_generator.pt', weights_only=True)
    network = Generator(saved['config']).eval()
    network.load_state_dict(saved['state'])
    environment['viewer']['mode'] = 'off'
    factory = lambda case=None: SafeApproachEnv(environment, controller, config,
                                                case=case, grasp_network=network)
    generate = Generator.generate
    with patch.object(Generator, 'generate', lambda self, p, c, n: generate(self, p, c, self.proposals)):
        model, normalizer = load_agent(CHECKPOINT, factory)
        try:
            environment['viewer'].update(mode='live', start_paused=False, realtime=True, speed=1.)
            predict = lambda obs: model.predict(normalizer.normalize_obs(obs), deterministic=True)[0]
            for index, case in enumerate(selected, 1):
                print(f"Playing L-block {index}/{len(selected)}, seed {case['seed']}", flush=True)
                result = rollout(factory, case, predict)
                print(f"Finished seed {case['seed']}, success={result['success']}", flush=True)
        except ViewerClosed:
            print('Playback stopped when viewer closed.', flush=True)
        finally:
            normalizer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int)
    main(parser.parse_args().seed)
