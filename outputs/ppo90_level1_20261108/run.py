"""Fresh PPO; baseline-only scratch generator and teacher bootstrap, level one."""
from copy import deepcopy
import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import torch

import rl.training as training
from environment.config import write_json
from rl.grasp_learning import GraspLearner
from outputs.level1_frozen_gen100k_20261108.run import FrozenGenerator
from .candidate import JointPolicy, DenseEnv, wrist_units

OUT = Path(__file__).resolve().parent
SOURCE = Path('runs/level1_frozen_gen100k_20261108')
RUN = Path('runs/ppo90_level1_joint_20261108b')
BUILD = training.build_agent


def build(*args, **kwargs):
    model, env = BUILD(*args, **kwargs)
    return wrist_units(model), env


class Callback(training.TrainingCallback):
    def _on_step(self):
        for info in self.locals['infos']:
            self.logger.record_mean('reward/dense_progress', info.get('reward_terms',{}).get('dense_progress',0.))
        return super()._on_step()


def main(*, policy_type=JointPolicy, env_type=DenseEnv, run=RUN, bootstrap=None):
    torch.set_num_threads(1)
    manifest=json.loads((SOURCE/'manifest.json').read_text())
    environment,controller=manifest['resolved_environment'],manifest['resolved_controller']
    assert controller['grasp']['refinement_level']==1
    config=json.loads((SOURCE/'configuration.json').read_text())
    config['total_timesteps']=100000
    config['validation'].update(every_steps=25000,episodes=100)
    cases=json.loads((OUT.parent/'level1_frozen_gen100k_20261108/cases.json').read_text())
    destination=OUT/'bootstrap' if bootstrap is None else Path(bootstrap)
    destination.mkdir(exist_ok=True)
    pretrained=destination/'grasp_generator.pt'
    if not pretrained.exists():
        saved=torch.load(SOURCE/'bootstrap/grasp_generator.pt',weights_only=True)
        learner=GraspLearner(deepcopy(saved['settings']),config['seed'])
        learner.buffer=[tuple(v.numpy().copy() for v in sample) for sample in saved['buffer']]
        learner.records=deepcopy(saved['records'])
        assert len(learner.buffer)==128 and all(r['source']=='baseline' for r in learner.records)
        learner.samples=learner.baseline_successes=learner.replay_revision=128
        learner.baseline_attempts=saved['baseline_attempts']
        learner.fit();learner.finish_pretraining();learner.phase='ready';learner.save(pretrained)
    teacher=destination/'force_teacher.pt'
    if not teacher.exists():
        copyfile(SOURCE/'bootstrap/force_teacher.pt',teacher)
    config['grasp_generator']['resume']=pretrained.as_posix()
    write_json(OUT/f'{run.name}_settings.json',dict(environment=environment,controller=controller,rl=config,
        learning='All actor, critic and geometry parameters train throughout PPO',
        action_units='Exact action scales and calibrated exploration are stored in the policy bundle',
        reward=env_type.reward_description,
        initialization='Fresh policy; scratch generator fit using baseline-only128; baseline-only effort warm-up',
        baseline_changed=False))
    learner=FrozenGenerator(config['grasp_generator'],config['seed'])
    with patch.object(training,'ForcePolicy',policy_type),patch.object(training,'build_agent',build), \
         patch.object(training,'TrainingCallback',Callback):
        training.train(lambda:env_type(environment,controller,config,collect_grasps=True,
                        grasp_network=learner.network),config,output=run,
            provenance={**training.training_provenance(environment,controller,config),
                'fresh_ppo':True,'baseline_only_bootstrap':True,'baseline_changed':False},
            make_eval_env=lambda case:env_type(environment,controller,config,case=case,
                        collect_grasps=False,grasp_network=learner.network),
            grasp_learner=learner,evaluation_cases=cases)


if __name__=='__main__':main()
