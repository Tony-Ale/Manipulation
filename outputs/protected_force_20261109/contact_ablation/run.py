"""Two isolated, matched reward/input comparisons; reuse reference training."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import pickle
from pathlib import Path
from unittest.mock import patch

import torch
from stable_baselines3.common.save_util import load_from_zip_file

from controller.grasp_network import Generator
from environment.config import write_json
from rl import training
from rl.callbacks import isolated_randomness
from outputs.mug_clean_fresh_20261103 import snapshot_eval
from outputs.protected_force_20261109 import merged50k as shared
from outputs.protected_force_20261109.grasp_quality50k import PhysicalEpisodes
from outputs.protected_force_20261109.ik_continuity.train200k import TrainingEnv
from outputs.protected_force_20261109.merged_native92 import Native92Policy, assert_controller_compatible
from outputs.protected_force_20261109.optimizer_coupling.algorithm import SplitLossPPO
from outputs.protected_force_20261109.task_priority.run import PriorityEpisodes
from outputs.protected_force_20261109.task_priority.comparison import assert_reference_inputs, assert_exact, SETUP, records
from outputs.protected_force_20261109.terminal_failure50k import SETTINGS
from outputs.protected_force_20261109.contact_mechanics.features import ContactFeatures
from .environments import ApproachEnv
from .observations import ContactInputEnv
from .telemetry import EpisodeMeasurements
from .task_reward import TaskRewardEnv, REWARD_KEYS
from .report import RUNS, EVALUATIONS, ROOT, STEPS

CHECKPOINT = f'step_{STEPS:09d}'
HASHES = ROOT.parent/'task_priority/production_hashes.json'


class ReferenceMeasuredEnv(EpisodeMeasurements, TrainingEnv):
    pass


class ApproachMeasuredEnv(EpisodeMeasurements, ApproachEnv):
    pass


class ContactMeasuredEnv(EpisodeMeasurements, ContactInputEnv):
    pass


ENVS = dict(reference=ReferenceMeasuredEnv, approach=ApproachMeasuredEnv, contacts=ContactMeasuredEnv)


class TaskMeasuredEnv(EpisodeMeasurements, TaskRewardEnv):
    pass


ENVS['task'] = TaskMeasuredEnv
RUNS['task'] = RUNS['contacts'].parent/'merged_contact_task_reward_fresh50k_20261112'
EVALUATIONS['task'] = ROOT/'evaluations/task'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_production():
    expected = json.loads(HASHES.read_text())
    changed = [name for name, value in expected.items() if digest(name) != value]
    if changed:
        raise AssertionError(f'Production source differs from the preserved reference: {changed}')
    return len(expected)


class AblationEpisodes(PriorityEpisodes):
    def __init__(self):
        super().__init__()
        self.reference_rows = records(RUNS['reference']/'episodes.jsonl')
        current = json.loads((shared.OUT/'manifest.json').read_text())['resolved_controller']
        reference = json.loads((RUNS['reference']/'manifest.json').read_text())['resolved_controller']
        assert_controller_compatible(current, reference)
        # Historical manifests without this field used the original controller.
        # Updated environments default to enabling the correction.
        self.compare_initial_physics = (current.get('unloaded_finger_correction', True)
                                        == reference.get('unloaded_finger_correction', False))

    def _on_step(self):
        before = len(self.rows)
        result = PhysicalEpisodes._on_step(self)
        for index in range(before, len(self.rows)):
            row = self.rows[index]
            if index < len(self.reference_rows):
                reference = self.reference_rows[index]
                assert row['case'] == reference['case'], 'Training scene stream changed'
                if self.compare_initial_physics and row['step'] <= self.model.n_steps:
                    # Before the first update, only the explicitly added reward can differ.
                    actual = dict(row, reward_terms=dict(row.get('reward_terms', {})))
                    actual['reward_terms'].pop('approach_disturbance', None)
                    for key in REWARD_KEYS:
                        actual['reward_terms'].pop(key, None)
                    assert actual == reference, 'Initial physical rollout changed'
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                shared.append_record(shared.OUT/'episode_metrics.jsonl', dict(
                    step=self.num_timesteps, case=info['case'], success=info['success'],
                    ablation_metrics=info.get('ablation_metrics')))
        return result

    def report(self):
        super().report()
        policy = self.model.policy
        if isinstance(policy.features_extractor, ContactFeatures):
            assert not torch.count_nonzero(policy.reference_encoder.contact_projection)
            shared.append_record(shared.OUT/'contact_projection.jsonl', dict(step=self.num_timesteps,
                task_norm=float(policy.features_extractor.contact_projection.detach().norm()),
                protected_reference_norm=0.))


def train(name):
    if name not in ('approach', 'contacts', 'task'):
        raise ValueError('Reference training must be reused')
    if name == 'task':
        gate = json.loads((ROOT/'task_reward_validation/gate.json').read_text())
        assert gate['passed'], 'Recorded reward validation must pass before training'
    output = RUNS[name]
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    setup = assert_reference_inputs()
    original_verify = shared.verify_execution

    def verify(model, *args, **kwargs):
        _, saved, _ = load_from_zip_file(RUNS['reference']/'checkpoints/initial/policy.zip', device='cpu')
        current, expected = model.policy.state_dict(), saved['policy']
        extras = set(current)-set(expected)
        assert set(expected) <= set(current)
        assert all(torch.equal(value, current[key]) for key, value in expected.items())
        assert all(key.endswith('contact_projection') and not torch.count_nonzero(current[key]) for key in extras)
        assert bool(extras) == (name in ('contacts', 'task'))
        assert model.num_timesteps == 0 and not model.policy.optimizer.state
        for filename in ('training_state.pt', 'grasp_generator.pt'):
            assert_exact(torch.load(output/'checkpoints/initial'/filename, weights_only=False, map_location='cpu'),
                         torch.load(RUNS['reference']/'checkpoints/initial'/filename, weights_only=False, map_location='cpu'), filename)
        with (output/'checkpoints/initial/normalization.pkl').open('rb') as stream:
            normalizer = pickle.load(stream)
        with (RUNS['reference']/'checkpoints/initial/normalization.pkl').open('rb') as stream:
            previous = pickle.load(stream)
        for key in ('norm_obs', 'norm_reward', 'norm_obs_keys', 'clip_obs', 'clip_reward',
                    'gamma', 'epsilon', 'training', 'old_reward'):
            assert_exact(getattr(normalizer, key), getattr(previous, key), key)
        assert_exact(vars(normalizer.ret_rms), vars(previous.ret_rms), 'return_statistics')
        assert json.loads((output/'configuration.json').read_text()) == json.loads(
            (RUNS['reference']/'configuration.json').read_text())
        manifest = json.loads((output/'manifest.json').read_text())
        reference = json.loads((RUNS['reference']/'manifest.json').read_text())
        assert_controller_compatible(manifest['resolved_controller'], reference['resolved_controller'])
        for key in ('resolved_environment', 'terminal_failure'):
            assert manifest[key] == reference[key], key
        original_verify(model, *args, **kwargs,
            extra_reward_terms=('approach_disturbance',) if name == 'approach' else REWARD_KEYS if name == 'task' else ())
        write_json(output/'experiment.json', dict(variant=name, reference=str(RUNS['reference']),
            common_initial_weights_bit_exact=True, additional_contact_connections_zero=True if extras else None,
            rng_and_training_scene_state_bit_exact=True,
            fresh_empty_optimizer=True, generator_frozen=True, production_files_unchanged=check_production(),
            requested_timesteps=STEPS, evaluation_scenes=100,
            reward_change=('Existing approach-disturbance term paid exactly once' if name == 'approach'
                else 'Unit-budget acquisition upright cost and direct transport score' if name == 'task' else None),
            observation_change='36 native contact measurements' if name in ('contacts', 'task') else None))
        print(f'VERIFIED {name}: identical common weights; fresh optimizer; initial contracts passed', flush=True)

    def defer_evaluation(*args, **kwargs):
        write_json(output/'evaluation_status.json', dict(status='pending', scenes=100))

    with ExitStack() as stack:
        for module, attribute, value in (
            (shared, 'OUT', output), (shared, 'STEPS', STEPS),
            (shared, 'GENERATOR', SETUP.parent/'bootstrap/grasp_generator.pt'),
            (shared, 'TEACHER', SETUP.parent/'combined_force_teacher.pt'),
            (shared, 'MergedPPO', SplitLossPPO), (shared, 'Episodes', AblationEpisodes),
            (shared, 'verify_execution', verify), (snapshot_eval, 'evaluate', defer_evaluation)):
            stack.enter_context(patch.object(module, attribute, value))
        if name in ('contacts', 'task'):
            stack.enter_context(patch.object(training, 'GeometryFeatures', ContactFeatures))
        shared.main(policy_class=Native92Policy, env_class=ENVS[name], native92=True,
                    setup=setup, terminal_settings=SETTINGS)
    manifest = json.loads((output/'manifest.json').read_text())
    manifest.update(status='training_complete', ppo_algorithm='SplitLossPPO: one task actor and primary critic; separately clipped gradients')
    write_json(output/'manifest.json', manifest)
    check_production()


def evaluate(name):
    run, output = RUNS[name], EVALUATIONS[name]
    checkpoint = run/'checkpoints'/CHECKPOINT
    if (run/'cancel_evaluation.json').exists():
        raise RuntimeError(f'Evaluation cancellation marker exists: {run}')
    cases = assert_reference_inputs()['cases']
    identity = dict(checkpoint=str(checkpoint), policy_sha256=digest(checkpoint/'policy.zip'),
        generator_sha256=digest(checkpoint/'grasp_generator.pt'), cases=cases, environment=ENVS[name].__name__)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'identity.json').exists():
        assert json.loads((output/'identity.json').read_text()) == identity, 'Evaluation inputs changed'
    else:
        write_json(output/'identity.json', identity)
    saved = torch.load(checkpoint/'grasp_generator.pt', weights_only=True, map_location='cpu')
    network = Generator(saved['config']).eval().requires_grad_(False)
    network.load_state_dict(saved['state'])
    original_rollout = snapshot_eval.rollout

    def record(factory, case, predict):
        info = original_rollout(factory, case, predict)
        shared.append_record(output/'physical_episodes.jsonl', dict(step=STEPS, case=case,
            success=info['success'], status=info['status'], reason=info.get('terminal_failure_reason'),
            ablation_metrics=info.get('ablation_metrics'), **info['physical_outcome']))
        return info

    print(f'EVALUATING {name}: final post-update checkpoint, all 100 fixed scenes', flush=True)
    with (isolated_randomness(), patch.object(snapshot_eval, 'ResidualEnv', ENVS[name]),
          patch.object(snapshot_eval, 'rollout', record)):
        snapshot_eval.evaluate(run, cases, output, 'policy', network, checkpoint=checkpoint)
    summary = json.loads((output/'summary.json').read_text())['policies']['policy']
    assert summary['count'] == len(cases) == 100
    write_json(output/'status.json', dict(status='complete', **summary))
    print(f"EVALUATION COMPLETE {name}: {summary['successes']}/100", flush=True)
    check_production()


def main(action):
    torch.set_num_threads(1)
    check_production()
    if action == 'check':
        assert_reference_inputs()
        print('Production hashes and reference inputs verified; no training started.')
    elif action == 'all':
        for name in ('approach', 'contacts'):
            train(name)
            evaluate(name)
        evaluate('reference')
    elif action.startswith('eval-'):
        evaluate(action[5:])
    elif action.startswith('train-'):
        train(action[6:])
    else:
        train(action)
        evaluate(action)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'all', 'approach', 'contacts',
        'eval-approach', 'eval-contacts', 'eval-reference', 'train-approach', 'train-contacts', 'task', 'train-task', 'eval-task'))
    from outputs.protected_force_20261109.contact_ablation.run import main as run
    run(parser.parse_args().action)
