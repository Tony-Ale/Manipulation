"""Matched initialization and 50,176-step comparison; never run reference training."""
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from stable_baselines3.common.save_util import load_from_zip_file

from environment.config import write_json
from outputs.protected_force_20261109.coordinated_training_report import records, outcomes


OUT = Path('runs/merged_task_priority_fresh50k_20261112')
REFERENCE = Path('runs/merged_quality_ik_fresh200k_20261112')
STEPS = 50176
CHECKPOINT = f'step_{STEPS:09d}'
SETUP = Path('outputs/cup_no_carton_fresh50k_20261110/settings.json')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def assert_exact(left, right, name='root'):
    """Check nested serialized state without approximate floating-point equality."""
    if isinstance(right, torch.Tensor):
        assert isinstance(left, torch.Tensor) and left.dtype == right.dtype, name
        assert torch.equal(left.cpu(), right.cpu()), name
    elif isinstance(right, np.ndarray):
        assert isinstance(left, np.ndarray) and left.dtype == right.dtype, name
        np.testing.assert_array_equal(left, right, err_msg=name)
    elif isinstance(right, dict):
        assert isinstance(left, dict) and left.keys() == right.keys(), name
        for key in right:
            assert_exact(left[key], right[key], f'{name}.{key}')
    elif isinstance(right, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right), name
        for index, (a, b) in enumerate(zip(left, right)):
            assert_exact(a, b, f'{name}[{index}]')
    else:
        assert left == right, name


def assert_reference_inputs():
    """Cheap offline guard: existing 62/100 reference and exact evaluation order."""
    setup = read(SETUP)
    manifest = read(REFERENCE/'manifest.json')
    config = read(REFERENCE/'configuration.json')
    evaluation = REFERENCE/'evaluations'/CHECKPOINT
    summary = read(evaluation/'summary.json')['policies']['policy']
    assert summary['count'] == 100 and summary['successes'] == 62
    assert config['seed'] == 43 and STEPS % config['ppo']['n_steps'] == 0
    assert setup['environment'] == manifest['resolved_environment']
    assert setup['controller'] == manifest['resolved_controller']
    normalized = deepcopy(setup['config'])
    normalized.update(seed=43, total_timesteps=config['total_timesteps'], force_learning=None)
    normalized['grasp_generator']['resume'] = None
    assert normalized == config, 'Reference setup configuration changed'
    cases = setup['cases']
    assert len(cases) == len({case['seed'] for case in cases}) == 100
    with (evaluation/'episodes.csv').open(newline='') as stream:
        reference_cases = list(csv.DictReader(stream))
    assert len(reference_cases) == len(cases)
    for case, row in zip(cases, reference_cases):
        assert case['seed'] == int(row['seed'])
        assert case['object_type'] == row['object_type']
        assert case['carton_size'] == [float(row[f'size_{axis}']) for axis in 'xyz']
        assert (evaluation/f"{case['seed']}.json").is_file()
    return setup


def assert_initial_equivalent(output, model=None):
    """Fail before learning unless every common initial state matches the reference."""
    output = Path(output)
    current, previous = output/'checkpoints/initial', REFERENCE/'checkpoints/initial'
    data, parameters, _ = load_from_zip_file(current/'policy.zip', device='cpu')
    reference_data, reference_parameters, _ = load_from_zip_file(previous/'policy.zip', device='cpu')
    assert_exact(parameters, reference_parameters, 'initial_policy_and_optimizer')
    assert not parameters['policy.optimizer']['state']
    local_names = [name for name in parameters['policy'] if name.startswith('acquisition_value.')]
    assert local_names and all(torch.count_nonzero(parameters['policy'][name]) == 0 for name in local_names)
    if model is not None:
        assert_exact(model.policy.state_dict(), reference_parameters['policy'], 'live_policy')
        assert_exact(model.policy.optimizer.state_dict(), reference_parameters['policy.optimizer'], 'live_optimizer')
        assert model.num_timesteps == model._n_updates == 0
    for key in ('seed', 'num_timesteps', '_n_updates', 'n_steps', 'batch_size', 'n_epochs',
                'sde_sample_freq', 'learning_rate', 'gamma', 'gae_lambda', 'ent_coef',
                'vf_coef', 'max_grad_norm', 'target_kl', 'normalize_advantage', 'force_initial_std'):
        assert_exact(data[key], reference_data[key], key)
    assert data['seed'] == 43 and data['num_timesteps'] == data['_n_updates'] == 0
    for name in ('grasp_generator.pt', 'training_state.pt'):
        assert_exact(torch.load(current/name, map_location='cpu', weights_only=False),
                     torch.load(previous/name, map_location='cpu', weights_only=False), name)
    with (current/'normalization.pkl').open('rb') as stream:
        normalizer = pickle.load(stream)
    with (previous/'normalization.pkl').open('rb') as stream:
        reference_normalizer = pickle.load(stream)
    for key in ('num_envs', '_seeds', '_options', 'norm_obs', 'norm_obs_keys', 'clip_obs',
                'clip_reward', 'gamma', 'epsilon', 'training', 'norm_reward', 'old_reward'):
        assert_exact(getattr(normalizer, key), getattr(reference_normalizer, key), f'normalizer.{key}')
    assert_exact(vars(normalizer.ret_rms), vars(reference_normalizer.ret_rms), 'normalizer.ret_rms')
    assert normalizer.observation_space == reference_normalizer.observation_space
    assert normalizer.action_space == reference_normalizer.action_space
    config, reference_config = read(output/'configuration.json'), read(REFERENCE/'configuration.json')
    assert config.pop('total_timesteps') == STEPS
    reference_config.pop('total_timesteps')
    assert config == reference_config, 'Only the training budget may differ'
    manifest, reference_manifest = read(output/'manifest.json'), read(REFERENCE/'manifest.json')
    for key in ('resolved_environment', 'resolved_controller', 'generator', 'teacher_data',
                'generator_frozen', 'fresh_ppo', 'fresh_force_warmup', 'initial_ppo_steps',
                'rollout_steps', 'terminal_failure'):
        assert_exact(manifest[key], reference_manifest[key], key)
    assert_exact(read(output/'terminal_failure.json'), read(REFERENCE/'terminal_failure.json'), 'terminal_failure')
    checks = dict(initial_policy_bit_exact=True, initial_local_critic_bit_exact=True,
        fresh_empty_optimizer_bit_exact=True, initial_normalizer_bit_exact=True,
        initial_frozen_generator_bit_exact=True, initial_rng_and_scene_stream_bit_exact=True,
        config_matches_except_total_timesteps=True, environment_controller_match=True,
        seed=43, reference=str(REFERENCE), reference_steps=STEPS, reference_eval_successes=62)
    return checks


def summarize_training(path):
    rows = [row for row in records(path/'episodes.jsonl') if row['step'] <= STEPS]
    physical = [row for row in records(path/'physical_episodes.jsonl') if row['step'] <= STEPS]
    updates = [row for row in records(path/'updates.jsonl') if row['step'] <= STEPS]
    assert updates and updates[-1]['step'] == STEPS
    assert len(physical) == len(rows)
    assert all(a['case'] == b['case'] and a['success'] == b['success'] for a, b in zip(rows, physical))
    return dict(overall=outcomes(rows), last100=outcomes(rows[-100:]),
        by_step={f'{lo}-{hi}': outcomes([row for row in rows if lo < row['step'] <= hi])
                 for lo, hi in ((0, 12288), (12288, 25600), (25600, STEPS))},
        physical_outcomes=dict(episodes=len(physical),
            picked=sum(bool((row['terminal'] or {}).get('physical_pickup')) for row in physical),
            release_observed=sum(row['release'] is not None for row in physical),
            inside_at_release=sum(bool((row['release'] or {}).get('inside')) for row in physical),
            inside_at_terminal=sum(bool((row['terminal'] or {}).get('inside')) for row in physical),
            supported_at_terminal=sum(bool((row['terminal'] or {}).get('supported')) for row in physical),
            placed_at_terminal=sum(bool((row['terminal'] or {}).get('placed')) for row in physical)),
        physical_stages=physical_summary(physical_rows(path/'physical_episodes.jsonl', rows)),
        optimizer_accounting=updates[-1]['optimization'], final_metrics=updates[-1]['metrics'])


PHYSICAL_FIELDS = ('physical_pickup', 'no_physical_pickup', 'holding_loss_before_opening',
    'loss_after_opening_outside', 'release_command', 'release_inside', 'inside_at_release',
    'inside_at_terminal', 'supported_at_terminal', 'placed_at_terminal')
PHYSICAL_DEFINITIONS = dict(
    physical_pickup='Recorded loaded hand contact with object bottom above support plus tolerance; latched once observed',
    holding_loss_before_opening='Recorded object_lost, measured pickup true, measured release_command false',
    loss_after_opening_outside='Recorded object_lost, measured pickup and release_command true, measured release_inside false',
    release_inside='Containment latch at the opening transition or subsequent intended release; distinct from endpoint containment',
    inside_at_release='Measured containment at the first policy endpoint after opening',
    unknown='Missing physical fields remain unknown; success or failure status does not fill them')


def physical_rows(path, rows):
    """Join existing physical logs, retaining terminal-only reference eval coverage."""
    logged = records(path)
    indexed = {row['case']['seed']: row for row in logged}
    assert len(indexed) == len(logged), 'Duplicate physical episode seed'
    result = []
    for row in rows:
        physical = indexed.get(row['case']['seed'])
        if physical is not None:
            assert physical['case'] == row['case'] and physical['success'] == row['success']
            source = 'physical_episodes.jsonl'
        else:
            physical = row.get('physical_outcome', {})
            source = 'saved_physical_outcome' if physical else 'saved_terminal_metrics_only'
        terminal, release = physical.get('terminal') or {}, physical.get('release') or {}
        metrics = terminal or row.get('metrics') or {}
        pickup = terminal.get('physical_pickup', row.get('physical_pickup'))
        opening, inside = terminal.get('release_command'), terminal.get('release_inside')
        reason = row.get('terminal_failure_reason') or row.get('reason') or row.get('status')
        lost = reason == 'object_lost'
        flags = dict(physical_pickup=pickup, no_physical_pickup=None if pickup is None else not pickup,
            holding_loss_before_opening=None if pickup is None or opening is None else bool(lost and pickup and not opening),
            loss_after_opening_outside=None if any(value is None for value in (pickup, opening, inside))
                else bool(lost and pickup and opening and not inside),
            release_command=opening, release_inside=inside, inside_at_release=release.get('inside'),
            inside_at_terminal=metrics.get('inside'), supported_at_terminal=metrics.get('supported'),
            placed_at_terminal=metrics.get('placed'))
        result.append(dict(case=row['case'], success=row['success'], plan_available=row.get('plan_available'),
                           reason=reason, source=source, flags=flags))
    return result


def physical_summary(rows):
    def summarize(group):
        return dict(episodes=len(group), successes=sum(row['success'] for row in group),
            planning_failures=sum(row['plan_available'] is False for row in group),
            sources=dict(Counter(row['source'] for row in group)),
            recorded_failures=dict(Counter(row['reason'] or 'unspecified' for row in group if not row['success'])),
            measurements={field: dict(
                true=sum(row['flags'][field] is True for row in group),
                false=sum(row['flags'][field] is False for row in group),
                unknown=sum(row['flags'][field] is None for row in group)) for field in PHYSICAL_FIELDS})
    return dict(overall=summarize(rows), by_object={kind: summarize(
        [row for row in rows if row['case']['object_type'] == kind])
        for kind in sorted({row['case']['object_type'] for row in rows})}, definitions=PHYSICAL_DEFINITIONS)


def paired_physical(candidate, reference):
    pairs = list(zip(candidate, reference))
    assert all(a['case'] == b['case'] for a, b in pairs), 'Physical comparison scenes differ'

    def summarize(group):
        measurements = {}
        for field in PHYSICAL_FIELDS:
            known = [(a, b) for a, b in group if a['flags'][field] is not None and b['flags'][field] is not None]
            measurements[field] = dict(paired_known=len(known), paired_unknown=len(group)-len(known),
                candidate_true=sum(a['flags'][field] for a, _ in known),
                reference_true=sum(b['flags'][field] for _, b in known),
                false_to_true_seeds=[a['case']['seed'] for a, b in known if a['flags'][field] and not b['flags'][field]],
                true_to_false_seeds=[a['case']['seed'] for a, b in known if b['flags'][field] and not a['flags'][field]])
        return dict(episodes=len(group), candidate_successes=sum(a['success'] for a, _ in group),
            reference_successes=sum(b['success'] for _, b in group),
            gained_seeds=[a['case']['seed'] for a, b in group if a['success'] and not b['success']],
            lost_seeds=[a['case']['seed'] for a, b in group if b['success'] and not a['success']],
            measurements=measurements)

    return dict(overall=summarize(pairs), by_object={kind: summarize(
        [(a, b) for a, b in pairs if a['case']['object_type'] == kind])
        for kind in sorted({a['case']['object_type'] for a, _ in pairs})})


def evaluation_rows(path, cases):
    directory = path/'evaluations'/CHECKPOINT
    summary = read(directory/'summary.json')
    assert summary['policies']['policy']['count'] == len(cases) == 100
    return [dict(case=case, **read(directory/f"{case['seed']}.json")) for case in cases], summary


def compare(output=OUT):
    output = Path(output)
    setup = assert_reference_inputs()
    checks = assert_initial_equivalent(output)
    training_rows = {name: [row for row in records(path/'episodes.jsonl') if row['step'] <= STEPS]
                     for name, path in (('candidate', output), ('reference', REFERENCE))}
    pairs = list(zip(training_rows['candidate'], training_rows['reference']))
    assert all(a['case'] == b['case'] for a, b in pairs), 'Training scene prefixes differ'
    candidate, candidate_summary = evaluation_rows(output, setup['cases'])
    reference, reference_summary = evaluation_rows(REFERENCE, setup['cases'])
    evaluation_pairs = list(zip(candidate, reference))
    gained = [a['case']['seed'] for a, b in evaluation_pairs if a['success'] and not b['success']]
    lost = [a['case']['seed'] for a, b in evaluation_pairs if b['success'] and not a['success']]
    training_physical = {name: physical_rows(path/'physical_episodes.jsonl', training_rows[name])
                         for name, path in (('candidate', output), ('reference', REFERENCE))}
    evaluation_physical = {name: physical_rows(path/'evaluations'/CHECKPOINT/'physical_episodes.jsonl', rows)
                          for name, path, rows in (('candidate', output, candidate), ('reference', REFERENCE, reference))}
    report = dict(status='complete', steps=STEPS, reference=str(REFERENCE), checks=checks,
        training={name: summarize_training(path) for name, path in
                  (('candidate', output), ('reference', REFERENCE))},
        matched_training_prefix=dict(episodes=len(pairs), candidate_successes=sum(a['success'] for a, _ in pairs),
            reference_successes=sum(b['success'] for _, b in pairs),
            unmatched_candidate=len(training_rows['candidate'])-len(pairs),
            unmatched_reference=len(training_rows['reference'])-len(pairs),
            physical_stages=paired_physical(training_physical['candidate'], training_physical['reference'])),
        evaluation=dict(candidate=candidate_summary, reference=reference_summary,
            gained_seeds=gained, lost_seeds=lost, net_success_change=len(gained)-len(lost),
            physical_stages={name: physical_summary(rows) for name, rows in evaluation_physical.items()},
            paired_physical_stages=paired_physical(evaluation_physical['candidate'], evaluation_physical['reference']),
            failures={name: dict(Counter(row.get('status') or 'unspecified' for row in rows if not row['success']))
                      for name, rows in (('candidate', candidate), ('reference', reference))}),
        interpretation='Final deterministic evaluation on the identical 100 scenes, including planning failures. '
            'Training outcomes are stochastic; equal decision budgets can complete different episode counts.')
    write_json(output/'comparison.json', report)
    return report


if __name__ == '__main__':
    print(json.dumps(compare(), indent=2))
