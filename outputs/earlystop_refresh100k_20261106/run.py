"""Repeat ranked PPO; initial and refreshed generators use scene-held-out early stopping."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import torch

from rl.grasp_learning import GraspLearner
from outputs.generator_epoch_study_20261106.run import score, split_scenes
from outputs.ranked_refresh100k_20261106 import run as shared

ROOT = Path(__file__).resolve().parent
RUN = Path('runs') / ROOT.name
SOURCE = ROOT / 'initial'
DATA = ROOT.parent / 'baseline90_halfmm_20261105/dataset.pt'
BASE_PREPARE = shared.prepare
STOPPING = dict(check_every=50, patience_checks=10, max_epochs=3000,
    selection='Lowest family-balanced held-out loss; restore matching optimizer and shuffle state')


def baseline_records():
    examples = torch.load(DATA, weights_only=True)['examples']
    return [dict(seed=e['case']['seed'], family=e['case']['object_type'], source='baseline') for e in examples]


def fit_generator(learner, records, output, *, check_every=50, patience_checks=10, max_epochs=3000):
    """Fit on train scenes only; retain all replay labels for future checkpoints."""
    output.mkdir(parents=True, exist_ok=True)
    records = split_scenes(records)
    full = learner.buffer
    assert len(records) == len(full)
    tensors = [tuple(torch.from_numpy(v) for v in sample) for sample in full]
    learner.buffer = [sample for sample, record in zip(full, records) if record['split'] == 'train']
    learner.phase = 'pretraining'
    learner.prepare_pretraining()
    history, best, best_state, stale = [], float('inf'), None, 0
    best_epoch = 0
    for end in range(check_every, max_epochs + 1, check_every):
        learner.update(check_every)
        row = dict(epoch=end, train=score(learner.network, tensors, records, 'train'),
                   holdout=score(learner.network, tensors, records, 'holdout'))
        history.append(row)
        loss = row['holdout']['balanced_loss']
        if loss < best:
            best, best_epoch, stale = loss, end, 0
            best_state = deepcopy(dict(network=learner.network.state_dict(),
                optimizer=learner.optimizer.state_dict(), scheduler=learner.scheduler.state_dict(),
                rng=learner.rng.bit_generator.state, updates=learner.updates))
        else:
            stale += 1
        (output / 'curve.json').write_text(json.dumps(history, indent=2))
        print(f'Generator {output.name}: epoch {end}, holdout {loss:.6f}, '
              f'best {best:.6f} at {best_epoch}, patience {stale}/{patience_checks}', flush=True)
        if stale >= patience_checks:
            break
    learner.network.load_state_dict(best_state['network'])
    learner.optimizer.load_state_dict(best_state['optimizer'])
    learner.scheduler.load_state_dict(best_state['scheduler'])
    learner.rng.bit_generator.state = best_state['rng']
    learner.epochs = learner.pretrain_epochs = best_epoch
    learner.updates = best_state['updates']
    learner.buffer = full
    report = dict(best_epoch=best_epoch, stopped_epoch=history[-1]['epoch'],
        best_holdout_loss=best, stopping=STOPPING,
        reason='patience_exhausted' if stale >= patience_checks else 'epoch_limit',
        counts={s: dict(Counter(r['family'] for r in records if r['split'] == s)) for s in ('train', 'holdout')},
        records=records, replay_examples=len(full))
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    return best


def pretrain():
    SOURCE.mkdir(exist_ok=True)
    assert not (SOURCE / 'pretrained_generator.pt').exists(), 'Preserve trained generator'
    settings = json.loads((shared.SOURCE / 'settings.json').read_text())
    config = deepcopy(settings['rl']['grasp_generator'])
    config.update(buffer_capacity=500, resume=None)
    examples = torch.load(DATA, weights_only=True)['examples']
    learner = GraspLearner(config, 42)
    learner.buffer = [tuple(v.numpy().copy() for v in e['sample']) for e in examples]
    learner.samples = learner.baseline_successes = learner.replay_revision = len(examples)
    fit_generator(learner, baseline_records(), ROOT / 'initial_fit')
    learner.finish_pretraining()
    learner.phase = 'ready'
    learner.save(SOURCE / 'pretrained_generator.pt')
    (SOURCE / 'settings.json').write_text(json.dumps(settings, indent=2))
    for name in ('cases.json', 'force_data.json'):
        copyfile(shared.SOURCE / name, SOURCE / name)


def prepare(arm='corrected'):
    settings = BASE_PREPARE(arm)
    path = ROOT / 'protocol.json'
    report = json.loads(path.read_text())
    report.update(initial_generator='Fresh baseline128 supervised fit with held-out early stopping',
                  generator_stopping=STOPPING, generator_refresh='Fresh fit with held-out early stopping')
    path.write_text(json.dumps(report, indent=2))
    return settings


class EarlyStopRefresh(shared.RefreshLearner):
    def fit_refresh(self, fresh):
        rows = list(csv.DictReader((RUN / 'grasp_episodes.csv').open()))
        records = baseline_records() + [dict(seed=int(r['seed']), family=r['object_type'], source='ppo')
            for r in rows if r['label'] == 'accepted' and int(r['step']) <= shared.SWITCH]
        return fit_generator(fresh, records, ROOT / 'refresh_fit')


def main(stage):
    torch.set_num_threads(1)
    if stage == 'pretrain':
        pretrain()
        return
    with patch.object(shared, 'ROOT', ROOT), patch.object(shared, 'RUN', RUN), \
         patch.object(shared, 'SOURCE', SOURCE), patch.object(shared, 'prepare', prepare), \
         patch.object(shared, 'RefreshLearner', EarlyStopRefresh):
        if stage == 'all':
            with patch.object(shared.shared, 'ROOT', ROOT):
                shared.shared.all_stages(stages=('pretrain', 'prepare', 'train', 'evaluate'), module=__spec__.name)
        else:
            {'prepare': prepare, 'train': shared.train, 'evaluate': shared.evaluate}[stage]()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('all', 'pretrain', 'prepare', 'train', 'evaluate'))
    main(parser.parse_args().stage)
