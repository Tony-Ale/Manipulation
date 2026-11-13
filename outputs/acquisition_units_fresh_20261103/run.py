"""Fresh acquisition/effort learning using existing baseline data and native controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np
import torch
import yaml

from rl import force_learning, training
from rl.env import ResidualEnv
from environment.cases import validate_sampling_domain
from outputs.neural70_20261103.assess import RecordedEnv, TRACE
from outputs.mug_frozen_fresh_20261103.run import FrozenGenerator
from outputs.mug_frozen_fresh_20261103.pose_policy import PosePolicy

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'mug_frozen_fresh_20261103'


class TrainingEnv(RecordedEnv):
    """Record existing feedback and executed actions; write only completed failures."""
    def __init__(self, *args, trace_root, **kwargs):
        self.trace_root = Path(trace_root)
        super().__init__(*args, **kwargs)

    def reset(self, **kwargs):
        TRACE.clear()
        self.recorded_rewards, self.recorded_done, self.recorded_phase = [], [], []
        return super().reset(**kwargs)

    def step(self, action):
        self.recorded_phase.append(bool(self.controller and self.controller.acquisition.started is not None))
        result = super().step(action)
        _, reward, terminated, truncated, info = result
        self.recorded_rewards.append(reward)
        self.recorded_done.append((terminated, truncated))
        if (terminated or truncated) and not info['success']:
            self.trace_root.mkdir(parents=True, exist_ok=True)
            path = self.trace_root / f'{self._episode:05d}_{self.case["seed"]}'
            np.savez_compressed(path.with_suffix('.npz'), measurements=np.asarray(TRACE),
                rewards=np.asarray(self.recorded_rewards), done=np.asarray(self.recorded_done),
                effort_phase=np.asarray(self.recorded_phase))
            path.with_suffix('.json').write_text(json.dumps(dict(case=self.case,
                status=info.get('status'), error=info.get('error'), metrics=info['metrics'],
                neural_proposal_rank=info.get('neural_proposal_rank')), indent=2))
        return result


def prepare():
    bootstrap = ROOT / 'bootstrap'
    bootstrap.mkdir(parents=True, exist_ok=True)
    if not (ROOT / 'settings.json').exists():
        settings = json.loads((SOURCE / 'settings.json').read_text())
        settings['rl']['experiment'].update(name='acquisition_units_fresh', run_id=ROOT.name)
        settings['rl']['grasp_generator']['resume'] = str(bootstrap / 'grasp_generator.pt')
        (ROOT / 'settings.json').write_text(json.dumps(settings, indent=2))
        copyfile(SOURCE / 'cases.json', ROOT / 'cases.json')
    if not (bootstrap / 'grasp_generator.pt').exists():
        copyfile(Path('runs/mug_frozen_fresh_20261103/bootstrap/grasp_generator.pt'),
                 bootstrap / 'grasp_generator.pt')
    if not (bootstrap / 'force_teacher.pt').exists():
        episodes = torch.load(Path('outputs/extended76_fresh_20261103/bootstrap/force_teacher.pt'), weights_only=True)
        directory = Path('outputs/mug_repair_20261103/collection')
        episodes += [torch.load(path, weights_only=True) for path in sorted(directory.glob('*.pt'))]
        # Use the ordinary baseline task-success flag; no new grasp thresholds.
        episodes = [episode for episode in episodes if episode['success'] and episode['samples']]
        seeds = {episode['seed'] for episode in episodes}
        assert len(seeds) == len(episodes)
        assert not seeds & {case['seed'] for case in json.loads((ROOT / 'cases.json').read_text())}
        torch.save(episodes, bootstrap / 'force_teacher.pt')
        (ROOT / 'force_data.json').write_text(json.dumps(dict(source='baseline_only',
            episodes=len(episodes), counts=dict(Counter(e['family'] for e in episodes)),
            samples=sum(len(e['samples']) for e in episodes), normal50_overlap=0), indent=2))


def train(*, policy_class=PosePolicy, extra_provenance=None):
    prepare()
    torch.set_num_threads(1)
    settings = json.loads((ROOT / 'settings.json').read_text())
    environment, controller, config = [settings[key] for key in ('environment', 'controller', 'rl')]
    validate_sampling_domain(environment)
    assert not controller['planning_checks'] and not controller['acquisition']['verification']
    assert not controller['analytical_placement_search']
    assert config['grasp_generator']['source'] == 'neural'
    output = Path(config['experiment']['output_root']) / config['experiment']['run_id']
    paths = {}
    (ROOT / 'configs').mkdir(exist_ok=True)
    for name, value in (('environment', environment), ('controller', controller), ('rl', config)):
        path = ROOT / 'configs' / f'{name}.yaml'
        path.write_text(yaml.safe_dump(value, sort_keys=False))
        paths[name] = path
    learner = FrozenGenerator(config['grasp_generator'], config['seed'])
    ordinary_fit = force_learning.fit_force
    def fit(*args, **kwargs):
        report = ordinary_fit(*args, **kwargs)
        policy = args[0].policy
        torch.save(dict(weight=policy.action_net.weight[7:].detach().clone(),
                        bias=policy.action_net.bias[7:].detach().clone()),
                   output / 'bootstrap/warmup_force_head.pt')
        return report
    # Constructor substitution is scoped to this experiment/process; production
    # policy code and protected checkpoints are unchanged.
    with patch.object(training, 'ForcePolicy', policy_class), patch.object(force_learning, 'fit_force', fit):
        training.train(lambda: TrainingEnv(environment, controller, config, grasp_network=learner.network,
            collect_grasps=False, trace_root=output / 'training_failures'), config, output,
            provenance={**training.training_provenance(environment, controller, config),
                        'generator_frozen': True, 'force_data': json.loads((ROOT / 'force_data.json').read_text()),
                        **(extra_provenance or {})},
            make_eval_env=lambda case: ResidualEnv(environment, controller, config, case=case,
                grasp_network=learner.network),
            evaluation_cases=json.loads((ROOT / 'cases.json').read_text()), grasp_learner=learner,
            config_paths=paths)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train'))
    {'prepare': prepare, 'train': train}[parser.parse_args().stage]()
