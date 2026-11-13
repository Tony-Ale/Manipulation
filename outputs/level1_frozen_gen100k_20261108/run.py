"""Fresh baseline bootstrap and frozen-generator PPO using the normal pipeline."""
from pathlib import Path
from unittest.mock import patch

import torch

import rl.training as training
from environment.cases import prepare_sampling, validate_sampling_domain
from environment.config import load_yaml, write_json
from rl.config import load_config
from rl.env import ResidualEnv
from rl.grasp_learning import GraspLearner
from rl.splits import prepare_test_cases


OUT = Path(__file__).resolve().parent
RUN = Path('runs') / OUT.name


class FrozenGenerator(GraspLearner):
    def refresh_due(self, step):
        return False

    def online_update(self, *, final=False):
        return None


class ScheduledEvaluation(training.TrainingCallback):
    def _evaluate(self, checkpoint=None):
        if self.num_timesteps not in (25000, 50000, 100000):
            return None
        return super()._evaluate(checkpoint=checkpoint)


def main():
    torch.set_num_threads(1)
    config = load_config()
    config['total_timesteps'] = 100000
    config['grasp_generator']['resume'] = None
    config['validation'].update(every_steps=25000, episodes=100)
    environment = prepare_sampling(load_yaml('configs/environment.yaml'))
    environment['viewer']['mode'] = 'off'
    validate_sampling_domain(environment)
    controller = load_yaml('configs/controller.yaml')
    assert controller['grasp']['refinement_level'] == 1
    cases = prepare_test_cases(environment, config)
    write_json(OUT/'cases.json', cases)
    write_json(OUT/'settings.json', dict(environment=environment, controller=controller, rl=config,
               generator_updates=False, evaluation_steps=[25000, 50000, 100000]))
    learner = FrozenGenerator(config['grasp_generator'], config['seed'])
    with patch.object(training, 'TrainingCallback', ScheduledEvaluation):
        training.train(
            lambda: ResidualEnv(environment, controller, config, collect_grasps=True,
                                grasp_network=learner.network), config, output=RUN,
            provenance={**training.training_provenance(environment, controller, config),
                        'generator_frozen_after_pretraining': True, 'evaluation_split': 'test',
                        'evaluation_steps': [25000, 50000, 100000]},
            make_eval_env=lambda case: ResidualEnv(environment, controller, config, case=case,
                                                   grasp_network=learner.network),
            make_collection_env=lambda: ResidualEnv(environment,
                {**controller, 'analytical_placement_search': True}, config,
                collect_grasps=True, learned_force=False),
            grasp_learner=learner, evaluation_cases=cases,
            config_paths={'environment': 'configs/environment.yaml',
                          'controller': 'configs/controller.yaml', 'rl': 'configs/rl.yaml'})


if __name__ == '__main__':
    main()
