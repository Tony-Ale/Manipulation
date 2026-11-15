"""Historical LearningForcePolicy recipe, fresh PPO and a frozen existing generator."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from math import ceil
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import torch
import rl.env as env_module
import rl.training as training
from controller.grasp_network import Generator
from environment.cases import prepare_sampling, validate_sampling_domain
from environment.config import load_yaml, write_json
from rl.callbacks import TrainingCallback, isolated_randomness, save_policy_bundle
from rl.ppo import LoggedPPO
from rl.splits import prepare_test_cases
from outputs.level1_frozen_gen100k_20261108.run import FrozenGenerator
from outputs.force_features_fresh_20261104.policy import LearningForcePolicy
from outputs.force_features_fresh_20261104.reward import grasp_objective
from outputs.learning_decline_20261105.approach import SafeApproachEnv
from outputs.mug_clean_fresh_20261103 import snapshot_eval

ROOT = Path(__file__).resolve().parent
RUN = Path('runs') / ROOT.name
HISTORICAL = Path('runs/earlystop_refresh100k_20261106')
SOURCE = Path('outputs/cup_no_carton_fresh50k_20261110')
EVALUATIONS = [ceil(step / 1024) * 1024 for step in (50000, 100000, 150000, 200000)]


class PostUpdatePPO(LoggedPPO):
    def train(self):
        super().train()
        if self.num_timesteps in EVALUATIONS:
            checkpoint = RUN / 'checkpoints' / f'postupdate_{self.num_timesteps:09d}'
            with isolated_randomness():
                save_policy_bundle(self, self.get_env(), checkpoint, 'post_update')
                cases = json.loads((ROOT / 'cases.json').read_text())
                print(f'Evaluating {self.num_timesteps}: 100 scenes', flush=True)
                snapshot_eval.evaluate(RUN, cases, RUN / 'evaluations' / checkpoint.name,
                                      'current', self.grasp_generator, checkpoint=checkpoint)


class ScheduledCallback(TrainingCallback):
    def _evaluate(self, checkpoint=None):
        # Evaluation runs after the corresponding PPO update, not inside rollout collection.
        return None

    def _on_training_start(self):
        super()._on_training_start()
        assert self.model.num_timesteps == 0
        assert type(self.model.policy) is LearningForcePolicy
        assert self.model.force_training_steps == 12288
        assert self.model.policy.observation_space['state'].shape == (203,)
        save_policy_bundle(self.model, self.training_env, RUN / 'checkpoints/initial', 'initial')
        print('Fresh PPO verified: LearningForcePolicy, 203 state channels, frozen generator.', flush=True)


def main(*, seed=42, experiment_provenance=None, total_timesteps=200000):
    torch.set_num_threads(1)
    if RUN.exists():
        raise FileExistsError(f'Refusing to overwrite or resume {RUN}')
    config = json.loads((HISTORICAL / 'configuration.json').read_text())
    config['seed'] = seed
    controller = json.loads((HISTORICAL / 'manifest.json').read_text())['resolved_controller']
    controller['grasp']['refinement_level'] = 4
    environment = json.loads((SOURCE / 'settings.json').read_text())['environment']
    current = load_yaml('configs/environment.yaml')['objects']
    for family in environment['objects']['types']:
        environment['objects'][family]['dimensions'] = deepcopy(current[family]['dimensions'])
        environment['objects'][family]['variation_percent'] = {'min': -20, 'max': 20}
    environment['viewer']['mode'] = 'off'
    environment = prepare_sampling(environment)
    validate_sampling_domain(environment)
    assert environment['objects']['types'] == ['bottle', 'triangular_prism', 'cup', 'l_block']
    assert environment['objects']['cup']['dimensions']['radius'] == .0375
    assert all(environment['objects'][f]['variation_percent'] == {'min': -20, 'max': 20}
               for f in environment['objects']['types'])
    config['experiment'].update(name=ROOT.name, run_id=ROOT.name)
    config['total_timesteps'] = total_timesteps
    config['validation'].update(every_steps=50000, episodes=100)
    config['test'].update(seed=96001, episodes=100, output=str(RUN / 'evaluations'))
    generator_path = SOURCE / 'bootstrap/grasp_generator.pt'
    saved = torch.load(generator_path, weights_only=True, map_location='cpu')
    config['grasp_generator'] = deepcopy(saved['settings'])
    config['grasp_generator']['source'] = 'neural'
    bootstrap = ROOT / 'bootstrap/grasp_generator.pt'
    config['grasp_generator']['resume'] = str(bootstrap)
    learner = FrozenGenerator(config['grasp_generator'], config['seed'])
    learner.load(generator_path)
    learner.phase = 'ready'  # Reuse generator weights only; never resume PPO.
    learner.network.requires_grad_(False)
    learner.save(bootstrap)
    copyfile(SOURCE / 'combined_force_teacher.pt', bootstrap.parent / 'force_teacher.pt')
    cases = prepare_test_cases(environment, config)
    write_json(ROOT / 'cases.json', cases)
    write_json(ROOT / 'settings.json', dict(config=config, environment=environment, controller=controller))
    provenance = dict(historical_reference=str(HISTORICAL), fresh_ppo=True,
        generator_frozen=True, generator_source=str(generator_path),
        generator_sha256=hashlib.sha256(generator_path.read_bytes()).hexdigest(),
        force_teacher_source=str(SOURCE / 'combined_force_teacher.pt'),
        evaluation_steps=EVALUATIONS, evaluation_split='test',
        intentional_changes=['Four current objects and nominal dimensions', '+/-20% variation',
                             'Existing generator frozen throughout; no 50k refresh',
                             f'{total_timesteps} requested steps'])
    provenance.update(experiment_provenance or {})
    write_json(ROOT / 'protocol.json', provenance)
    original_generate = Generator.generate
    with ExitStack() as stack:
        for obj, name, value in (
            (training, 'ForcePolicy', LearningForcePolicy),
            (training, 'LoggedPPO', PostUpdatePPO),
            (training, 'TrainingCallback', ScheduledCallback),
            (env_module, 'grasp_objective', grasp_objective),
            (snapshot_eval, 'ResidualEnv', SafeApproachEnv),
            (Generator, 'generate', lambda self, p, c, n: original_generate(self, p, c, self.proposals)),
        ):
            stack.enter_context(patch.object(obj, name, value))
        training.train(
            lambda: SafeApproachEnv(environment, controller, config, grasp_network=learner.network,
                                    collect_grasps=True), config, output=RUN,
            provenance={**training.training_provenance(environment, controller, config), **provenance},
            make_eval_env=lambda case: SafeApproachEnv(environment, controller, config, case=case,
                                                       grasp_network=learner.network),
            evaluation_cases=cases, grasp_learner=learner)
    assert all(torch.equal(value, saved['state'][key])
               for key, value in learner.network.state_dict().items()), 'Frozen generator changed'


if __name__ == '__main__':
    from outputs.historical92_four_objects_200k_20261113.run import main
    main()
