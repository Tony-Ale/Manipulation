"""Fill deficient baseline groups with new successful scenes; retain existing data."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from environment.cases import sample_case
from rl.env import ResidualEnv
from rl.force_learning import teacher_episode
from outputs.extended76_fresh_20261103.run import write

ROOT = Path(__file__).resolve().parent


def collect(job):
    index, case = job
    path = ROOT/'collection'/f'{index:05d}.json'
    if path.exists():
        return json.loads(path.read_text())
    torch.set_num_threads(1)
    settings = json.loads((ROOT/'settings.json').read_text())
    controller = deepcopy(settings['controller'])
    controller['analytical_placement_search'] = True  # Teacher collection only, as previously agreed.
    env = ResidualEnv(settings['environment'],controller,settings['rl'],case=case,
                      collect_grasps=True,learned_force=False)
    try:
        obs,_ = env.reset(seed=case['seed'])
        info,effort = teacher_episode(env,obs)
        example = info.pop('grasp_example',None)
        path.parent.mkdir(exist_ok=True)
        torch.save(effort,path.with_suffix('.pt'))
        if example is not None:
            np.savez_compressed(path.with_suffix('.npz'),points=example[0],context=example[1],target=example[2])
        row = dict(case=case,success=info['success'],usable=example is not None,
                   label=info.get('grasp_label'),error=info.get('error'))
        write(path,row)
        return row
    finally:
        env.close()


def main():
    settings = json.loads((ROOT.parent/'multimode_fresh_20261103/settings.json').read_text())
    write(ROOT/'settings.json',settings)
    inventory = json.loads((ROOT/'inventory.json').read_text())
    files = [r['file'] for r in inventory['examples']]
    counts = Counter(inventory['counts'])
    target = max(counts.values())
    attempts = Counter()
    rng = np.random.default_rng(20261105)
    index = 0
    with ProcessPoolExecutor(max_workers=2) as pool:
        while min(counts.values()) < target:
            reserved, jobs = counts.copy(), []
            for _ in range(2):
                needed = [f for f in counts if reserved[f]<target and attempts[f]<4*target]
                if not needed:
                    break
                family = min(needed,key=lambda f:reserved[f])
                while True:
                    case = sample_case(settings['environment'],int(rng.integers(2**32)))
                    if case['object_type']==family:
                        break
                jobs.append((index,case));index+=1
                attempts[family]+=1;reserved[family]+=1
            if not jobs:
                raise RuntimeError(f'Collection budget reached; retained counts: {dict(counts)}')
            for job,row in zip(jobs,pool.map(collect,jobs)):
                if row['usable']:
                    counts[row['case']['object_type']]+=1
                    files.append(str(ROOT/'collection'/f'{job[0]:05d}.npz'))
                write(ROOT/'data.json',dict(count=len(files),initial=76,files=files,
                    attempts=93+index,expansion_episodes=58+index,counts=dict(counts),
                    collection_seed=20261105,new_attempts=dict(attempts),target_per_family=target,
                    source='baseline_only'))
                print('Baseline collection:',dict(counts),'attempts:',dict(attempts),flush=True)
    write(ROOT/'collection_complete.json',dict(examples=len(files),counts=dict(counts),new_episodes=index,
                                             source='baseline_only'))


if __name__ == '__main__':
    main()
