"""Fresh PPO with the clean baseline generator held fixed; production is unchanged."""
import json
from pathlib import Path
from shutil import copyfile

import torch

from rl.grasp_learning import GraspLearner
from outputs.extended76_fresh_20261103 import run as runner


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'mug_clean_fresh_20261103'
TEACHER = Path('runs/mug_clean_fresh_20261103/bootstrap')


class FrozenGenerator(GraspLearner):
    def online_update(self, *, final=False):
        # Keep ordinary episode collection and checkpointing, but never optimize.
        return None


def main():
    settings = json.loads((SOURCE / 'settings.json').read_text())
    settings['rl']['experiment'].update(name='mug_frozen_fresh', run_id=ROOT.name)
    for key in ('planning_checks', 'analytical_placement_search'):
        assert settings['controller'][key] is False
    assert settings['controller']['acquisition']['verification'] is False
    assert settings['rl']['grasp_generator']['source'] == 'neural'
    bootstrap = ROOT / 'bootstrap'
    bootstrap.mkdir(exist_ok=True)
    for name in ('grasp_generator.pt', 'force_teacher.pt'):
        copyfile(TEACHER / name, bootstrap / name)
    cases = json.loads((SOURCE / 'cases.json').read_text())
    (ROOT / 'cases.json').write_text(json.dumps(cases, indent=2))
    (ROOT / 'settings.json').write_text(json.dumps(settings, indent=2))
    (ROOT / 'protocol.json').write_text(json.dumps(dict(
        change='Disable online generator optimization only',
        initialization='Fresh PPO and supervised force fit; same baseline-pretrained generator',
        reference='runs/mug_clean_fresh_20261103',
        ppo_steps=settings['rl']['total_timesteps'], evaluation_cases=len(cases)), indent=2))
    runner.ROOT = ROOT
    runner.PPO_RUN = Path('runs') / ROOT.name
    runner.GraspLearner = FrozenGenerator
    runner.prepare_validation_cases = lambda environment, config: cases
    runner.ppo()
    initial = torch.load(bootstrap / 'grasp_generator.pt', weights_only=True)
    final = torch.load(runner.PPO_RUN / 'checkpoints/final_step_000050176/grasp_generator.pt',
                       weights_only=True)
    assert final['online_blocks'] == 0
    assert all(torch.equal(value, final['state'][key]) for key, value in initial['state'].items())
    (ROOT / 'generator_unchanged.json').write_text(json.dumps(dict(
        identical_parameters=True, online_updates=0, epochs=final['epochs']), indent=2))


if __name__ == '__main__':
    main()
