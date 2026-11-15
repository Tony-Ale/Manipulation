"""Replay four local-reference scenes with the frozen 92 experimental policy."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from unittest.mock import patch

import torch

from controller import native
from controller.grasp_network import Generator
from environment.config import write_json
import rl.env as adapter
from rl.evaluate import rollout
from rl.training import load_agent
from outputs.force_features_fresh_20261104.reward import grasp_objective
from outputs.historical92_seed43_balanced200k_20261113.runtime import (
    control_provenance, control_scope,
)
from outputs.learning_decline_20261105.approach import SafeApproachEnv

ROOT = Path(__file__).resolve().parent


class RecordedEnv(SafeApproachEnv):
    """Record returned rewards without changing commands, rewards or physics."""

    def reset(self, **kwargs):
        self.episode_reward = 0.
        return super().reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        self.episode_reward += float(reward)
        return observation, reward, terminated, truncated, {
            **info, 'episode_reward': self.episode_reward,
            'policy_steps': self.policy_steps,
            'simulated_seconds': float(self.scene.data.time),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='New JSON result file; existing results are never reused')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Choose a new output file: {args.output}')
    settings = json.loads((ROOT / 'settings.json').read_text())
    cases = json.loads((ROOT / 'cases.json').read_text())
    checkpoint = ROOT / 'checkpoint'
    torch.set_num_threads(1)
    saved = torch.load(checkpoint / 'grasp_generator.pt', map_location='cpu', weights_only=True)
    network = Generator(saved['config']).eval().requires_grad_(False)
    network.load_state_dict(saved['state'])
    environment = settings['environment']
    environment['viewer']['mode'] = 'off'
    factory = lambda case=None: RecordedEnv(environment, settings['controller'], settings['rl'],
                                           case=case, grasp_network=network)
    result = dict(
        pipeline='92 experimental', device='cpu', deterministic=True,
        source_checkpoint=settings['source_checkpoint'],
        platform=platform.platform(), python=platform.python_version(),
        packages={name: version(name) for name in (
            'mujoco', 'mink', 'gymnasium', 'stable-baselines3', 'torch', 'numpy', 'scipy', 'daqp')},
        native_distance_helper=native._batch is not None,
        input_sha256={str(p.relative_to(ROOT)).replace('\\', '/'):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                ROOT / 'cases.json', ROOT / 'settings.json', checkpoint / 'policy.zip',
                checkpoint / 'normalization.pkl', checkpoint / 'grasp_generator.pt')},
        **control_provenance(settings['unloaded_finger_correction']), episodes=[])
    generate = Generator.generate
    with control_scope(settings['unloaded_finger_correction']), \
            patch.object(adapter, 'grasp_objective', grasp_objective), \
            patch.object(Generator, 'generate', lambda self, p, c, n: generate(self, p, c, self.proposals)):
        model, normalizer = load_agent(checkpoint, factory, device='cpu')
        try:
            predict = lambda obs: model.predict(normalizer.normalize_obs(obs), deterministic=True)[0]
            for case in cases:
                info = rollout(factory, case, predict)
                row = dict(seed=case['seed'], object_type=case['object_type'], **{
                    key: info.get(key) for key in (
                        'success', 'plan_available', 'completed', 'status', 'error', 'error_phase',
                        'episode_reward', 'policy_steps', 'simulated_seconds', 'collision_seconds',
                        'terminated', 'truncated', 'metrics', 'neural_proposal_rank', 'grasp_source')})
                result['episodes'].append(row)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                write_json(args.output, result)
                print(json.dumps(row), flush=True)
        finally:
            normalizer.close()
    print(f'Saved {len(result["episodes"])} scenes to {args.output}', flush=True)


if __name__ == '__main__':
    main()
