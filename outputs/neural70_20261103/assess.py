"""Matched policy diagnosis with one neural generator and unchanged scoring."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from rl.env import ResidualEnv
from rl.splits import prepare_validation_cases
from rl.training import load_agent
from controller.grasp_network import Generator
from outputs.neural_grasp_placement_20261102 import study as reference

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent/'extended76_fresh_20261103'
CURRENT = Path('runs/extended76_fresh_ppo_20261103/checkpoints/step_000025000')
REFERENCE = Path('runs/production_fresh_staged_20261102d/checkpoints/final_step_000050176')
TRACE = []


class RecordedEnv(ResidualEnv):
    def step(self, action):
        result = super().step(action)
        info, feedback = result[-1], self.grasp_feedback
        metrics = info['metrics']
        TRACE.append(np.r_[self.source_time, self.scene.data.time,
            self.scene.data.xpos[self.scene.body_ids['carton']],
            feedback['inner_load'], feedback['alignment'], feedback['relative_velocity'],
            metrics['tilt_degrees'], metrics['inside'], metrics['supported'], metrics['released'],
            metrics['placed'], self.previous_action].astype(np.float32))
        return result


def setup(models=None, generator=None, output=None):
    global MODELS, NETWORK, ROOT
    if output is not None:
        ROOT = Path(output)
    torch.set_num_threads(1)
    s = json.loads((PREVIOUS/'settings.json').read_text())
    reference.ENVIRONMENT, reference.CONTROLLER, reference.CONFIG = s['environment'], s['controller'], s['rl']
    assert not reference.CONTROLLER['planning_checks']
    assert not reference.CONTROLLER['acquisition']['verification']
    assert not reference.CONTROLLER['analytical_placement_search']
    MODELS = {name:load_agent(path, lambda: ResidualEnv(s['environment'], s['controller'], s['rl']))
              for name,path in (models or [('current25',CURRENT),('reference',REFERENCE)])}
    saved = torch.load(generator or CURRENT/'grasp_generator.pt', map_location='cpu', weights_only=True)
    NETWORK = Generator(saved['config']).eval()
    NETWORK.load_state_dict(saved['state'])
    reference.ResidualEnv = RecordedEnv


def assess(case):
    rows = {}
    for name, (reference.ACTOR, reference.NORMALIZER) in MODELS.items():
        path = ROOT/name/f"{case['seed']}.json"
        if path.exists():
            rows[name] = json.loads(path.read_text())
            continue
        TRACE.clear()
        result, _ = reference.execute(case, NETWORK)
        # One case bank; results retain physical outcomes without repeated inputs.
        result.pop('case')
        result['result'].pop('case', None)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix('.npz'), measurements=np.asarray(TRACE))
        reference.write(path, result)
        rows[name] = result
    return dict(seed=case['seed'], family=case['object_type'], results=rows)


def main():
    s = json.loads((PREVIOUS/'settings.json').read_text())
    cases = prepare_validation_cases(s['environment'], s['rl'])
    reference.write(ROOT/'cases.json', cases)
    rows = []
    with ProcessPoolExecutor(max_workers=2, initializer=setup) as pool:
        for row in pool.map(assess, cases):
            rows.append(row)
            scores = {name:sum(r['results'][name]['result']['success'] for r in rows)
                      for name in ('current25','reference')}
            print(f'{len(rows)}/50 scenes: {scores}', flush=True)
    summary = {}
    for name in ('current25','reference'):
        summary[name] = {family:dict(
            episodes=sum(r['family']==family for r in rows),
            successes=sum(r['results'][name]['result']['success'] for r in rows if r['family']==family),
            planning_failures=sum(not r['results'][name]['result']['plan_available']
                                 for r in rows if r['family']==family))
            for family in sorted({r['family'] for r in rows})}
    reference.write(ROOT/'assessment.json', summary)


if __name__ == '__main__':
    main()
