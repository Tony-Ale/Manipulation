"""Bounded acquisition study; no production changes or full-task training."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import binomtest

from controller.grasp_network import Generator
from environment.cases import sample_case
from outputs.grasp_approach_20261113.evaluation import write
from outputs.protected_force_20261109.contact_ablation.run import check_production

ROOT = Path(__file__).parent
OUT = Path('runs/grasp_approach_fixed_20261113')
OLD = Path('runs/grasp_approach_study_20261113')
SETUP = Path('outputs/cup_no_carton_fresh50k_20261110/settings.json')
GENERATOR = Path('outputs/cup_no_carton_fresh50k_20261110/bootstrap/grasp_generator.pt')
INITIAL_EXECUTOR = OLD / 'initial/checkpoints/initial'


class InlinePool:
    """One simulator without duplicating PyTorch into a worker process."""
    def __init__(self, workers, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if WORKER['normalizer'] is not None:
            WORKER['normalizer'].close()

    def map(self, function, requests):
        return map(function, requests)


def plain(value):
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def append(path, row):
    with Path(path).open('a', encoding='utf8') as stream:
        stream.write(json.dumps(plain(row), allow_nan=False) + '\n')


def configuration():
    setup = json.loads(SETUP.read_text())
    setup['environment']['viewer']['mode'] = 'off'
    setup['config']['force_learning'] = None
    assert setup['controller']['grasp']['refinement_level'] == 1
    assert not setup['controller']['planning_checks']
    assert not setup['controller']['acquisition']['verification']
    return setup


def artifact_identity():
    return dict(setup=configuration(),
        generator_sha256=hashlib.sha256(GENERATOR.read_bytes()).hexdigest(),
        executor_sha256=hashlib.sha256((INITIAL_EXECUTOR / 'policy.zip').read_bytes()).hexdigest(),
        implementation={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                        for name in ('study.py', 'environment.py', 'proposal.py', 'model.py', 'optimization.py')})


def cases(count, stream):
    """Private balanced streams, disjoint by construction of the random source."""
    setup = configuration()
    random = np.random.default_rng(np.random.SeedSequence([43, 0xAC02, stream]))
    result = []
    families = setup['environment']['objects']['types']
    for index in range(count):
        domain = deepcopy(setup['environment'])
        domain['objects']['types'] = [families[index % len(families)]]
        result.append(sample_case(domain, int(random.integers(2**32))))
    return result


def initialize_worker(criteria, head_settings):
    global WORKER
    torch.set_num_threads(1)
    from .model import ProposalHead
    saved = torch.load(GENERATOR, map_location='cpu', weights_only=False)
    network = Generator(saved['config'])
    network.load_state_dict(saved['state'])
    network.eval().requires_grad_(False)
    WORKER = dict(setup=configuration(), criteria=criteria, generator=network,
                  head=ProposalHead(**head_settings).eval(), head_path=None,
                  executor=None, normalizer=None)


def run_trial(job):
    from .environment import AcquisitionEnv
    from .proposal import ProposalSource
    cache = WORKER
    setup = cache['setup']
    path = job.get('head')
    if path and cache['head_path'] != path:
        saved = torch.load(path, map_location='cpu', weights_only=False)
        cache['head'].load_state_dict(saved['head'])
        cache['head_path'] = path
    source = ProposalSource(head=cache['head'], deterministic=job['deterministic'],
        action=job.get('action', None if path else np.zeros(20)), seed=job['sample_seed'])
    source.version = job.get('version', 0)
    executor = job.get('executor', 'analytical')
    if executor == 'learned' and cache['executor'] is None:
        from outputs.grasp_approach_20261113.run import load
        model, normalizer, _ = load(INITIAL_EXECUTOR, setup)
        model.policy.eval().requires_grad_(False)
        cache['executor'], cache['normalizer'] = model, normalizer
    env = AcquisitionEnv(setup['environment'], setup['controller'], setup['config'],
        grasp_network=cache['generator'], case=job['case'], proposal_source=source,
        executor=executor, criteria=cache['criteria'])
    started = time.perf_counter()
    trace = []
    try:
        observation, _ = env.reset(seed=job['case']['seed'])
        while True:
            action = np.zeros(14)
            if executor == 'learned':
                action, _ = cache['executor'].predict(
                    cache['normalizer'].normalize_obs(observation), deterministic=True)
            observation, _, done, truncated, info = env.step(action)
            if job.get('on_step') is not None:
                job['on_step'](env, observation, info)
            if job.get('trace') and env.plan_available:
                trace.append(dict(time=env.source_time,
                    alignment=env.grasp_feedback['alignment'].tolist(),
                    loads=env.grasp_feedback['inner_load'].tolist(),
                    relative_velocity=env.grasp_feedback['relative_velocity'].tolist(),
                    tilt=info['metrics']['tilt_degrees'],
                    hold_start=env.hold_start, lift_end=env.lift_end,
                    object=env.scene.pose('carton').tolist(),
                    wrist=env.scene.pose('grasp').tolist()))
            if done or truncated:
                break
        reward = ((1. if info['acquisition_success'] else -1.)
            + info['mean_grasp_quality']
            - setup['config']['reward']['collision_weight'] * info['collision_seconds'])
        record = info.pop('proposal_record', None)
        if record is not None:
            record['return'] = reward
        return plain(dict(case=job['case'], trial=job.get('trial'), executor=executor,
            seconds=time.perf_counter()-started, result=info, proposal_return=reward,
            record=record, trace=trace if job.get('trace') else None))
    finally:
        env.close()


def jobs(bank, head=None, deterministic=True, executor='analytical', start=0, version=0, trace=False):
    return [dict(case=case, trial=start+i+1, head=None if head is None else str(head),
        deterministic=deterministic, executor=executor, version=version, trace=trace,
        sample_seed=int(np.random.SeedSequence([43, 0xAC03, start+i]).generate_state(1)[0]))
        for i, case in enumerate(bank)]


def summary(rows):
    output = dict(count=len(rows), successes=sum(r['result']['acquisition_success'] for r in rows),
        pickups=sum(r['result']['physical_pickup'] for r in rows), families={}, failures={},
        direct_successes=0, fallback_successes=0, fallback_trials=0, requested_modes={},
        missed_pickups=0, holding_failures=0)
    for row in rows:
        family = row['case']['object_type']
        item = output['families'].setdefault(family, dict(count=0, successes=0, pickups=0))
        item['count'] += 1
        item['successes'] += int(row['result']['acquisition_success'])
        item['pickups'] += int(row['result']['physical_pickup'])
        info = row['result']
        fallback = (info.get('executed_rank') is not None and
                    info.get('requested_mode') != info.get('executed_rank'))
        output['fallback_trials'] += int(fallback)
        output['fallback_successes' if fallback else 'direct_successes'] += int(info['acquisition_success'])
        mode = str(info.get('requested_mode'))
        output['requested_modes'][mode] = output['requested_modes'].get(mode, 0) + 1
        if not row['result']['acquisition_success']:
            key = row['result']['status']
            output['failures'][key] = output['failures'].get(key, 0) + 1
            if info.get('plan_available'):
                output['holding_failures' if info['physical_pickup'] else 'missed_pickups'] += 1
    output['seconds'] = sum(r['seconds'] for r in rows)
    return output


def compare(reference, candidate):
    assert [r['case'] for r in reference] == [r['case'] for r in candidate]
    old = np.array([r['result']['acquisition_success'] for r in reference], int)
    new = np.array([r['result']['acquisition_success'] for r in candidate], int)
    rescued = int(np.sum((old == 0) & (new == 1)))
    lost = int(np.sum((old == 1) & (new == 0)))
    random = np.random.default_rng(4304)
    gains = (new-old)[random.integers(len(old), size=(10000, len(old)))].mean(1)
    a, b = summary(reference), summary(candidate)
    change = {f: b['families'][f]['successes']-v['successes'] for f, v in a['families'].items()}
    lower, upper = np.quantile(gains, [.025, .975])
    return dict(reference=a, candidate=b, rescued=rescued, lost=lost, net=rescued-lost,
        family_changes=change, paired_gain_ci95=[float(lower), float(upper)],
        exact_one_sided_p=float(binomtest(rescued, rescued+lost, .5, alternative='greater').pvalue)
            if rescued+lost else 1.,
        passed=bool(lower > 0 and change['cup'] > 0 and change['l_block'] > 0
            and all(v >= 0 for v in change.values())))


def evaluate(pool, bank, output, head=None, executor='analytical', trace=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(cases=bank, executor=executor, criteria=WORKER['criteria'],
        head=None if head is None else hashlib.sha256(Path(head).read_bytes()).hexdigest(),
        **artifact_identity())
    identity_file = output / 'identity.json'
    if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
        raise ValueError('Evaluation checkpoint, scoring or scene bank changed')
    write(identity_file, identity)
    requests = jobs(bank, head, executor=executor, trace=trace)
    rows = []
    for job in requests:
        saved = output / f"{job['case']['seed']}.json"
        if saved.exists():
            row = json.loads(saved.read_text())
            if row['case'] != job['case'] or row['executor'] != executor:
                raise ValueError('Evaluation identity mismatch')
            rows.append(row)
        else:
            rows.append(None)
    missing = [i for i, row in enumerate(rows) if row is None]
    for i, row in zip(missing, pool.map(run_trial, [requests[i] for i in missing])):
        rows[i] = row
        write(output / f"{row['case']['seed']}.json", row)
        finished = [r for r in rows if r is not None]
        write(output / 'summary.json', summary(finished))
        print(f'EVAL {output.name}: {len(finished)}/{len(bank)} successes={summary(finished)["successes"]}', flush=True)
    write(output / 'summary.json', summary(rows))
    return rows


def save_head(path, head, optimizer, completed, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(dict(head=head.state_dict(), optimizer=optimizer.state_dict(),
        completed=completed, head_settings=settings), temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    check_production()
    # The host has 8GB RAM. A single-process simulator avoids the earlier study's OOMs.
    if args.workers != 1:
        raise ValueError('This study uses one simulator on the current 8GB host')
    pool_class = InlinePool
    if args.calibrate:
        known = []
        counts = {}
        for path in sorted((OLD / 'pretraining/evaluations/initial').glob('*.json')):
            row = json.loads(path.read_text())
            if 'case' not in row or not row['result'].get('acquisition_success'):
                continue
            family = row['case']['object_type']
            if counts.get(family, 0) < 2:
                known.append(row['case']); counts[family] = counts.get(family, 0)+1
        criteria = dict(max_pad_angle_degrees=90., min_inner_load=0.)
        head_settings = dict(initial_std=[.01]*19)
        with pool_class(args.workers, initializer=initialize_worker,
                initargs=(criteria, head_settings)) as pool:
            evaluate(pool, known, OUT / 'calibration', trace=True)
        return
    settings = json.loads((ROOT / 'settings.json').read_text())
    if (OUT / 'result.json').exists():
        print((OUT / 'result.json').read_text(), flush=True)
        return
    from .model import ProposalHead
    from .optimization import ProposalOptimizer
    head = ProposalHead(**settings['head'])
    optimizer = ProposalOptimizer(head, settings['ppo'])
    dev, confirmation, training = cases(32, 1), cases(100, 2), cases(2048, 3)
    all_seeds = [c['seed'] for c in dev+confirmation+training]
    assert len(set(all_seeds)) == len(all_seeds)
    protocol = dict(settings=settings, **artifact_identity(),
        initial_executor=str(INITIAL_EXECUTOR), development=dev, confirmation=confirmation,
        maximum_training_trials=2048, full_task_training=False)
    protocol_file = OUT / 'protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError('Experiment settings or artifacts changed; do not mix a resumed study')
    write(protocol_file, protocol)
    completed = 0
    initial = OUT / 'heads/initial.pt'
    if not initial.exists():
        save_head(initial, head, optimizer, 0, settings['head'])
    with pool_class(args.workers, initializer=initialize_worker,
            initargs=(settings['criteria'], settings['head'])) as pool:
        reference = evaluate(pool, dev, OUT / 'validation/initial')
        best, best_score = None, None
        rows, validations = [], []
        current = initial
        saved_heads = sorted((OUT / 'heads').glob('trial_*.pt'))
        if saved_heads:
            current = saved_heads[-1]
            saved = torch.load(current, map_location='cpu', weights_only=False)
            if saved['head_settings'] != settings['head']:
                raise ValueError('Cannot resume with different head settings')
            head.load_state_dict(saved['head'])
            optimizer.load_state_dict(saved['optimizer'])
            completed = saved['completed']
            by_trial = {r['trial']: r for line in (OUT / 'episodes.jsonl').read_text().splitlines()
                        if (r := json.loads(line))['trial'] <= completed}
            rows = [by_trial[i] for i in range(1, completed+1)]
            updates_path = OUT / 'updates.jsonl'
            if updates_path.exists():
                committed = {r['completed']: r for line in updates_path.read_text().splitlines()
                             if (r := json.loads(line))['completed'] <= completed}
                updates_path.write_text(''.join(json.dumps(committed[k])+'\n' for k in sorted(committed)))
            if (OUT / 'validations.json').exists():
                validations = json.loads((OUT / 'validations.json').read_text())
                selected = max(validations, key=lambda v: (v['candidate']['successes'], v['candidate']['pickups']))
                best = OUT / f"heads/trial_{selected['completed']:04d}.pt"
                best_score = (selected['candidate']['successes'], selected['candidate']['pickups'])
        selected_file = OUT / 'selection.json'
        if selected_file.exists():
            selected = json.loads(selected_file.read_text())
            best, best_score = Path(selected['checkpoint']), selected['score']
            completed = selected['completed']
        while completed < 2048 and not selected_file.exists():
            requested = jobs(training[completed:completed+32], current, deterministic=False,
                             start=completed, version=optimizer.updates)
            batch = list(pool.map(run_trial, requested))
            rows.extend(batch)
            for row in batch:
                append(OUT / 'episodes.jsonl', row)
            records = [r['record'] for r in batch if r['record'] is not None]
            if records:
                metrics = optimizer.update(records)
                append(OUT / 'updates.jsonl', dict(completed=completed+len(batch), **metrics))
            completed += len(batch)
            current = OUT / f'heads/trial_{completed:04d}.pt'
            save_head(current, head, optimizer, completed, settings['head'])
            recent = summary(rows[-128:])
            write(OUT / 'status.json', dict(phase='acquisition_training', completed=completed,
                summary=summary(rows), recent128=recent))
            print(f'TRAIN {completed}: recent={recent["successes"]}/{recent["count"]} families={recent["families"]}', flush=True)
            if completed % 256 == 0:
                result = evaluate(pool, dev, OUT / f'validation/trial_{completed:04d}', current)
                paired = compare(reference, result)
                validations.append(dict(completed=completed, **paired))
                write(OUT / 'validations.json', validations)
                score = (paired['candidate']['successes'], paired['candidate']['pickups'])
                if best_score is None or score > best_score:
                    best, best_score = current, score
                if completed >= 512:
                    # More experience is conditional on physical gains, not reward alone.
                    best_validation = max(validations, key=lambda r: (r['candidate']['successes'], r['candidate']['pickups']))
                    improved = (best_validation['net'] >= 2 and
                        best_validation['family_changes']['cup']+best_validation['family_changes']['l_block'] > 0)
                    stagnant = (len(validations) >= 4 and
                        max(v['candidate']['successes'] for v in validations[-2:]) <=
                        max(v['candidate']['successes'] for v in validations[:-2]))
                    if not improved or stagnant or paired['passed']:
                        break
        write(OUT / 'selection.json', dict(checkpoint=str(best), completed=completed,
            score=best_score, full_task_training=False))
        before = evaluate(pool, confirmation, OUT / 'confirmation/initial')
        after = evaluate(pool, confirmation, OUT / 'confirmation/trained', best)
        confirmation_result = compare(before, after)
        write(OUT / 'confirmation/comparison.json', confirmation_result)
        old_force = evaluate(pool, dev, OUT / 'transfer/initial', executor='learned')
        new_force = evaluate(pool, dev, OUT / 'transfer/trained', best, executor='learned')
        transfer = compare(old_force, new_force)
        write(OUT / 'transfer/comparison.json', transfer)
    check_production()
    write(OUT / 'result.json', dict(completed_trials=completed,
        acquisition=confirmation_result, transfer=transfer,
        qualifies_for_full_training=confirmation_result['passed'] and transfer['passed'],
        full_task_training_started=False, production_unchanged=True))
    write(OUT / 'status.json', dict(phase='complete', completed=completed,
        full_task_training_started=False))


if __name__ == '__main__':
    main()
