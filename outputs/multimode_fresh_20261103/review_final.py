"""Replay final execution failures; inspect initialization only for planning failures."""
import csv
import json

import numpy as np

from rl.env import ResidualEnv
from . import view_loss


def review_failures(run, root, step):
    view_loss.RUN = run
    reference = view_loss.configure(run/'checkpoints'/f'final_step_{step:09d}')
    cases = {str(c['seed']):c for c in json.loads((root/'cases.json').read_text())}
    rows = list(csv.DictReader((run/'evaluations/episodes.csv').open(newline='')))
    failed = [r for r in rows if r['step']==str(step) and r['policy_success']=='0']
    output = root/'final_review'
    output.mkdir(exist_ok=True)
    findings = []
    try:
        for row in failed:
            case = cases[row['seed']]
            item = dict(seed=row['seed'],family=row['object_type'])
            if row['policy_planned']=='0':
                env = ResidualEnv(reference.ENVIRONMENT,reference.CONTROLLER,reference.CONFIG,
                    case=case,grasp_network=reference.ACTOR.grasp_generator)
                try:
                    env.reset(seed=int(case['seed']))
                    assert not env.plan_available
                    item.update(kind='planning',error=env.error)
                finally:
                    env.close()
            else:
                path = output/row['seed']
                paired = root/'force_change_review'/row['seed']/'ppo'
                if not (path/'result.json').exists() and (paired/'result.json').exists():
                    # This paired replay used the same final checkpoint and case.
                    path = paired
                if (path/'result.json').exists():
                    result = json.loads((path/'result.json').read_text())
                    trace = np.load(path/'trace.npz')['measurements']
                else:
                    result,trace = view_loss.review(case,path)
                item.update(kind='execution',max_height_change=float(trace[:,4].max()-trace[0,4]),
                    three_pad_decisions=int(np.all(trace[:,5:8]>0,axis=1).sum()),
                    secure_airborne_seconds=result['result']['secure_airborne_seconds'],
                    final_metrics=result['result']['metrics'],frames=str(path/'sequence.png'))
            findings.append(item)
            reference.write(output/'measurements.json',findings)
            print(row['seed'],item['kind'],flush=True)
    finally:
        reference.NORMALIZER.close()


if __name__ == '__main__':
    review_failures(view_loss.RUN,view_loss.ROOT,100352)
