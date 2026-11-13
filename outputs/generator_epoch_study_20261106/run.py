"""Scene-held-out generator learning curves; no physical evaluation or PPO updates."""
import argparse
from collections import Counter
import csv
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from rl.grasp_learning import GraspLearner

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'ranked_refresh100k_20261106'
RUN = Path('runs') / SOURCE.name


def split_scenes(records):
    """Keep every variant/label from one scene in the same stratified split."""
    records = deepcopy(records)
    rng = np.random.default_rng(42)
    held = set()
    for family in sorted({r['family'] for r in records}):
        seeds = sorted({r['seed'] for r in records if r['family'] == family})
        if len(seeds) < 2:
            raise ValueError(f'Need separate train/holdout scenes for {family}')
        held.update(int(s) for s in rng.permutation(seeds)[:max(1, round(len(seeds) / 4))])
    for r in records:
        r['split'] = 'holdout' if r['seed'] in held else 'train'
    return records


def prepare():
    saved = torch.load(SOURCE / 'buffer_at_refresh.pt', weights_only=True)
    baseline = torch.load(ROOT.parent / 'baseline90_halfmm_20261105/dataset.pt', weights_only=True)['examples']
    records = [dict(seed=e['case']['seed'], family=e['case']['object_type'], source='baseline') for e in baseline]
    rows = list(csv.DictReader((RUN / 'grasp_episodes.csv').open()))
    records += [dict(seed=int(r['seed']), family=r['object_type'], source='ppo') for r in rows
                if int(r['step']) <= 50176 and r['label'] == 'accepted']
    assert len(records) == len(saved['buffer']) == 186
    for example, sample in zip(baseline, saved['buffer'][:128]):
        assert all(torch.equal(a, b) for a, b in zip(example['sample'], sample))
    assert not {r['seed'] for r in records} & set(range(96001, 96101))
    records = split_scenes(records)
    report = dict(examples=len(records), records=records,
        counts={s: dict(Counter(r['family'] for r in records if r['split'] == s)) for s in ('train', 'holdout')},
        split='Private seed42, approximately25% scenes per family; all surface variants stay together',
        physical_policy=str(RUN / 'checkpoints/before_generator_refresh'),
        planning_checks=False, acquisition_verification=False, analytical_fallback=False,
        modes=4, production_changes=False)
    path = ROOT / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == report
    path.write_text(json.dumps(report, indent=2))
    return saved, records


@torch.no_grad()
def score(network, buffer, records, split):
    totals = {}
    for family in sorted({r['family'] for r in records}):
        indices = [i for i, r in enumerate(records) if r['split'] == split and r['family'] == family]
        metrics = []
        for i in indices:
            points, context, target = buffer[i]
            context = context[None].expand(len(points), -1)
            target = target[None].expand(len(points), -1)
            condition = network.condition(points, context)
            predictions = network.predict(condition)
            errors = (predictions - ((target - network.mean) / network.scale)[:, None]).square()
            best = errors.mean(-1).argmin(-1)
            ranked = network.mode_probabilities(condition).argmax(-1)
            row = torch.arange(len(points))
            metrics.append(dict(loss=float(network.losses(points, context, target).mean()),
                best_mode_grasp_mse=float(errors[row, best, :30].mean()),
                best_mode_placement_mse=float(errors[row, best, 30:].mean()),
                top_ranked_mse=float(errors[row, ranked].mean())))
        totals[family] = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
    return dict(by_family=totals, balanced_loss=float(np.mean([x['loss'] for x in totals.values()])))


def train(max_epochs, *, check_every=500, schedule_epochs=None):
    torch.set_num_threads(1)
    saved, records = prepare()
    assert not (ROOT / 'curve.json').exists(), 'Preserve completed study; do not overwrite'
    config = deepcopy(saved['settings'])
    config['pretrain_epochs'] = schedule_epochs or max_epochs
    learner = GraspLearner(config, 42)
    learner.buffer = [tuple(v.numpy().copy() for v in sample) for sample, r in zip(saved['buffer'], records)
                      if r['split'] == 'train']
    learner.phase = 'pretraining'
    learner.prepare_pretraining()  # Target scaling sees training labels only.
    curve = []
    for end in range(0, max_epochs + 1, check_every):
        if end:
            learner.update(check_every)
        result = dict(epochs=end, updates=learner.updates,
            train=score(learner.network, saved['buffer'], records, 'train'),
            holdout=score(learner.network, saved['buffer'], records, 'holdout'))
        curve.append(result)
        if end:
            torch.save(dict(config=config['model'], state=learner.network.state_dict(),
                epochs=end, updates=learner.updates), ROOT / f'epoch_{end:06d}.pt')
        (ROOT / 'curve.json').write_text(json.dumps(curve, indent=2))
        print(f"Epoch {end}: train {result['train']['balanced_loss']:.6f}, "
              f"holdout {result['holdout']['balanced_loss']:.6f}", flush=True)
    best = sorted(curve[1:], key=lambda r: r['holdout']['balanced_loss'])[:2]
    report = dict(status='numerical_complete', best_epochs=[r['epochs'] for r in best],
        max_epochs=max_epochs, check_every=check_every,
        learning_rate_schedule=f"Same cosine recipe over {config['pretrain_epochs']} epochs",
        note='Prediction-loss candidates only; physical task success determines practical benefit')
    (ROOT / 'selection.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train'))
    parser.add_argument('--epochs', type=int, default=6000)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    else:
        train(args.epochs)
