"""Fresh, physically calibrated acquisition training using the frozen study code."""
from copy import deepcopy
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import shutil
from unittest.mock import patch

from outputs.grasp_approach_fixed_20261113 import study as base
from outputs.grasp_approach_fixed_20261113.model import ProposalHead
from outputs.grasp_approach_fixed_20261113.optimization import ProposalOptimizer
from outputs.protected_force_20261109.contact_ablation import run as production_guard

from .training_measurements import TrainingMeasurements


ROOT = Path(__file__).parent
SOURCE_ROOT = base.ROOT
OUT = Path('runs/grasp_seating_20261113/acquisition')
SETUP = ROOT / 'setup.json'
REFERENCE = Path('runs/grasp_approach_fixed_20261113_corrected/validation/initial')
ENVIRONMENT = Path('configs/environment.yaml')
RUN_TRIAL = base.run_trial
SOURCE_FILES = ('study.py', 'environment.py', 'proposal.py', 'model.py', 'optimization.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_paths():
    return [*[SOURCE_ROOT / name for name in SOURCE_FILES], SOURCE_ROOT / 'settings.json',
            ROOT / 'actions.py', ROOT / 'training_measurements.py', SETUP, ENVIRONMENT,
            production_guard.HASHES, base.GENERATOR, base.INITIAL_EXECUTOR / 'policy.zip']


def approved_settings():
    calibration_path = ROOT / 'calibration.json'
    calibration = json.loads(calibration_path.read_text())
    if calibration.get('approved') is not True:
        raise ValueError('Physical calibration must be explicitly approved before training')
    if type(calibration.get('opening_correction', False)) is not bool:
        raise ValueError('opening_correction must be an explicit boolean')
    sources = calibration.get('source_artifacts', {})
    normalized = {Path(name).resolve(): value for name, value in sources.items()}
    if not {path.resolve() for path in source_paths()} <= normalized.keys():
        raise ValueError('Calibration is missing required frozen source artifacts')
    for path, expected in normalized.items():
        if digest(path) != expected:
            raise ValueError(f'Calibration source artifact changed: {path}')
    if digest(calibration['test_report']) != calibration.get('test_digest'):
        raise ValueError('Physical calibration test report changed')
    if digest(ENVIRONMENT) != calibration.get('environment_config_sha256'):
        raise ValueError('The authorized environment configuration changed')
    settings = json.loads((ROOT / 'settings.json').read_text())
    deviation = settings['head']['initial_std']
    if (len(deviation) != 19 or any(not math.isfinite(value) or value <= 0. for value in deviation)
            or deviation != calibration.get('initial_std')):
        raise ValueError('The 19 exploration deviations must match the approved physical calibration')
    expected_settings = json.loads((SOURCE_ROOT / 'settings.json').read_text())
    expected_settings['head']['initial_std'] = deviation
    if settings != expected_settings:
        raise ValueError('This experiment changes only the calibrated continuous exploration deviations')
    return settings, calibration


def experiment_identity(calibration):
    # Resolve the imported sources before base.ROOT points at this settings directory.
    identity = deepcopy(base.artifact_identity())
    identity['implementation'] = {str(SOURCE_ROOT / name): value
                                  for name, value in identity['implementation'].items()}
    identity['implementation'].update({str(ROOT / name): digest(ROOT / name)
                                      for name in ('train.py', 'actions.py', 'training_measurements.py',
                                                   'settings.json', 'setup.json')})
    identity['environment_config_sha256'] = calibration['environment_config_sha256']
    identity['calibration'] = dict(path=str(ROOT / 'calibration.json'),
        sha256=digest(ROOT / 'calibration.json'), test_report=calibration['test_report'],
        test_digest=calibration['test_digest'],
        opening_correction=calibration.get('opening_correction', False))
    return identity


def claim_run(identity):
    """An occupied output directory can resume only this exact new experiment."""
    origin = dict(experiment='grasp_seating_20261113', identity=identity)
    marker = OUT / 'origin.json'
    if OUT.exists() and any(OUT.iterdir()):
        if not marker.exists() or json.loads(marker.read_text()) != origin:
            raise ValueError('Existing output is not a matching grasp-seating run')
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        base.write(marker, origin)


def check_production(calibration):
    expected = json.loads(production_guard.HASHES.read_text())
    authorized = calibration['environment_config_sha256']
    if ENVIRONMENT.resolve() not in {Path(name).resolve() for name in expected}:
        raise ValueError('The preserved snapshot does not identify the environment configuration')
    changed = [name for name, value in expected.items() if digest(name) !=
        (authorized if Path(name).resolve() == ENVIRONMENT.resolve() else value)]
    if changed:
        raise AssertionError(f'Files differ from the authorized production snapshot: {changed}')


def measured_trial(job):
    collector = TrainingMeasurements()
    result = RUN_TRIAL(dict(job, on_step=collector))
    result['measurements'] = collector.summary()
    return result


def reuse_reference(bank, settings, calibration, identity):
    """Reuse a complete zero-action bank only under equivalent physical inputs."""
    target = OUT / 'validation/initial'
    receipt = OUT / 'reference_reuse.json'
    if (target / 'identity.json').exists():
        return
    source_file = REFERENCE / 'identity.json'
    source = json.loads(source_file.read_text()) if source_file.exists() else {}
    expected = dict(cases=bank, executor='analytical', criteria=settings['criteria'], head=None,
        setup=identity['setup'], generator_sha256=identity['generator_sha256'],
        executor_sha256=identity['executor_sha256'],
        implementation={name: digest(SOURCE_ROOT / name) for name in SOURCE_FILES})
    compatible = (calibration.get('zero_action_parity') is True and
                  all(source.get(name) == value for name, value in expected.items()))
    rows = []
    if compatible:
        for case in bank:
            path = REFERENCE / f"{case['seed']}.json"
            row = json.loads(path.read_text()) if path.exists() else {}
            record = row.get('record')
            zero = record is not None and len(record['action']) == 20 and not any(record['action'])
            failed_plan = record is None and row.get('result', {}).get('plan_available') is False
            if row.get('case') != case or row.get('executor') != 'analytical' or not (zero or failed_plan):
                compatible = False
                break
            rows.append(row)
    base.write(receipt, dict(reused=compatible, source=str(REFERENCE),
        source_identity_sha256=digest(source_file) if source_file.exists() else None,
        zero_action_parity=calibration.get('zero_action_parity', False),
        test_report=calibration['test_report'], test_digest=calibration['test_digest'],
        reason='matching zero-action physical inputs' if compatible else 'fresh reference required'))
    if compatible:
        target.mkdir(parents=True, exist_ok=True)
        for row in rows:
            name = f"{row['case']['seed']}.json"
            shutil.copyfile(REFERENCE / name, target / name)
        base.write(target / 'summary.json', base.summary(rows))
        base.write(target / 'identity.json', dict(cases=bank, executor='analytical',
            criteria=settings['criteria'], head=None, **identity))


def committed_history(completed):
    path = OUT / 'episodes.jsonl'
    raw = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    by_trial = {row['trial']: row for row in raw if row['trial'] <= completed}
    for row in raw:
        if row['trial'] > completed:
            base.append(OUT / 'discarded_uncommitted.jsonl', row)
    rows = [by_trial[index] for index in range(1, completed + 1)]
    path.write_text(''.join(json.dumps(base.plain(row)) + '\n' for row in rows))
    updates = OUT / 'updates.jsonl'
    if updates.exists():
        committed = {row['completed']: row for line in updates.read_text().splitlines()
                     if (row := json.loads(line))['completed'] <= completed}
        updates.write_text(''.join(json.dumps(committed[index]) + '\n' for index in sorted(committed)))
    return rows


def run(settings, calibration, identity):
    base.torch.set_num_threads(1)
    head = ProposalHead(**settings['head'])
    optimizer = ProposalOptimizer(head, settings['ppo'])
    development, training = base.cases(32, 1), base.cases(512, 3)
    seeds = [case['seed'] for case in development + training]
    assert len(set(seeds)) == len(seeds), 'Training and development scene streams overlap'
    protocol = dict(settings=settings, **identity, development=development,
        maximum_training_trials=512, evaluation_trials=[256, 512], full_task_training=False)
    protocol_file = OUT / 'protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError('The bounded study protocol changed')
    base.write(protocol_file, protocol)
    initial = OUT / 'heads/initial.pt'
    if not initial.exists():
        base.save_head(initial, head, optimizer, 0, settings['head'])
    checkpoints = sorted((OUT / 'heads').glob('trial_*.pt'))
    current, completed = (checkpoints[-1] if checkpoints else initial), 0
    saved = base.torch.load(current, map_location='cpu', weights_only=False)
    if saved['head_settings'] != settings['head'] or not 0 <= saved['completed'] <= 512 or saved['completed'] % 32:
        raise ValueError('Checkpoint is outside this proposal configuration or committed budget')
    head.load_state_dict(saved['head'])
    optimizer.load_state_dict(saved['optimizer'])
    completed = saved['completed']
    rows = committed_history(completed)
    path = OUT / 'validations.json'
    validations = json.loads(path.read_text()) if path.exists() else []
    if any(row['completed'] > completed for row in validations):
        raise ValueError('Validation history is ahead of the checkpoint')
    reuse_reference(development, settings, calibration, identity)
    with base.InlinePool(1, base.initialize_worker, (settings['criteria'], settings['head'])) as pool:
        reference = base.evaluate(pool, development, OUT / 'validation/initial')
        while True:
            if completed in (256, 512) and not any(row['completed'] == completed for row in validations):
                candidate = base.evaluate(pool, development, OUT / f'validation/trial_{completed:04d}', current)
                validations.append(dict(completed=completed, **base.compare(reference, candidate)))
                base.write(path, validations)
            if completed == 512:
                break
            batch = []
            requests = base.jobs(training[completed:completed+32], current, deterministic=False,
                                 start=completed, version=optimizer.updates)
            for row in pool.map(base.run_trial, requests):
                base.append(OUT / 'episodes.jsonl', row)
                batch.append(row)
                base.write(OUT / 'status.json', dict(phase='acquisition_training',
                    committed_trials=completed, observed_trials=completed+len(batch),
                    summary=base.summary(rows+batch)))
                if len(batch) % 8 == 0:
                    print(f'TRAIN {completed+len(batch)}/512 successes={base.summary(rows+batch)["successes"]}', flush=True)
            records = [row['record'] for row in batch if row['record'] is not None]
            metrics = optimizer.update(records)
            completed += len(batch)
            current = OUT / f'heads/trial_{completed:04d}.pt'
            base.append(OUT / 'updates.jsonl', dict(completed=completed, **metrics))
            base.save_head(current, head, optimizer, completed, settings['head'])
            rows.extend(batch)
            base.write(OUT / 'status.json', dict(phase='acquisition_training',
                committed_trials=completed, observed_trials=completed, summary=base.summary(rows)))
    best = max(validations, key=lambda row: (row['candidate']['successes'], row['candidate']['pickups']))
    base.write(OUT / 'result.json', dict(status='complete', completed_trials=completed,
        validations=validations, development_gate_passed=any(row['passed'] for row in validations),
        selected_checkpoint=str(OUT / f"heads/trial_{best['completed']:04d}.pt"),
        confirmation_started=False, transfer_started=False, full_task_training_started=False))
    base.write(OUT / 'status.json', dict(phase='complete', committed_trials=completed,
        observed_trials=completed, summary=base.summary(rows)))


def main():
    with patch.object(base, 'SETUP', SETUP):
        settings, calibration = approved_settings()
        identity = experiment_identity(calibration)
        claim_run(identity)
        check_production(calibration)
        with ExitStack() as stack:
            stack.enter_context(patch.multiple(base, ROOT=ROOT, OUT=OUT,
                artifact_identity=lambda: deepcopy(identity), run_trial=measured_trial))
            if calibration.get('opening_correction', False):
                from outputs.grasp_approach_fixed_20261113 import proposal
                from .actions import edit_proposals
                stack.enter_context(patch.object(proposal, 'edit_proposals', edit_proposals))
            run(settings, calibration, identity)
        check_production(calibration)


if __name__ == '__main__':
    main()
