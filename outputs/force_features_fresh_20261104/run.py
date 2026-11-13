"""Fresh force-feature learning with continuous grasp guidance after handoff."""
import argparse
import io
import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch
import zipfile

import torch

from rl import force_learning, training
import rl.env as adapter
from rl.callbacks import isolated_randomness, save_policy_bundle
from rl.ppo import LoggedPPO
from outputs.acquisition_units_fresh_20261103 import run as runner
from .policy import LearningForcePolicy
from .reward import grasp_objective

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'acquisition_units_fresh_20261103'
RUN = Path('runs') / ROOT.name


class PhasePPO(LoggedPPO):
    def train(self):
        super().train()
        if self.num_timesteps == getattr(self, 'force_training_steps', None):
            with isolated_randomness():
                save_policy_bundle(self, self.get_env(),
                    RUN / 'checkpoints' / f'force_step_{self.num_timesteps:09d}', 'force_stage_end')


def prepare():
    if (ROOT / 'settings.json').exists():
        return
    (ROOT / 'bootstrap').mkdir(exist_ok=True)
    for filename in ('force_teacher.pt', 'grasp_generator.pt'):
        copyfile(SOURCE / 'bootstrap' / filename, ROOT / 'bootstrap' / filename)
    for filename in ('force_data.json', 'cases.json'):
        copyfile(SOURCE / filename, ROOT / filename)
    settings = json.loads((SOURCE / 'settings.json').read_text())
    settings['rl']['experiment'].update(name='force_features_fresh', run_id=ROOT.name)
    settings['rl']['grasp_generator']['resume'] = str(ROOT / 'bootstrap/grasp_generator.pt')
    (ROOT / 'settings.json').write_text(json.dumps(settings, indent=2))


def train(*, policy_class=LearningForcePolicy, objective=grasp_objective, extra_provenance=None):
    if RUN.exists():
        raise FileExistsError(f'Preserve existing trial: {RUN}')
    prepare()
    ordinary_fit = force_learning.fit_force

    def fit(model, *args, **kwargs):
        report = ordinary_fit(model, *args, **kwargs)
        # Supervised fitting deliberately freezes its representation on return.
        # Re-enable it for the first PPO stage, as in the qualified experiment.
        model.policy.set_learning_stage('force')
        reference = torch.load(Path('runs') / SOURCE.name / 'bootstrap/warmup_force_head.pt', weights_only=True)
        assert torch.equal(model.policy.action_net.weight[7:], reference['weight'])
        assert torch.equal(model.policy.action_net.bias[7:], reference['bias'])
        with zipfile.ZipFile(Path('runs') / SOURCE.name / 'checkpoints/step_000025000/policy.zip') as archive:
            state = torch.load(io.BytesIO(archive.read('policy.pth')), weights_only=True)
        assert all(torch.equal(value, state['force_net.'+key])
                   for key, value in model.policy.force_net.state_dict().items())
        (ROOT / 'common_force_initialization.json').write_text(json.dumps(dict(
            identical_warmup_weights=True, force_backbone_trainable=True), indent=2))
        return report

    runner.ROOT = ROOT
    with patch.object(force_learning, 'fit_force', fit), patch.object(training, 'LoggedPPO', PhasePPO), \
            patch.object(adapter, 'grasp_objective', objective):
        provenance = dict(
            force_feature_learning='First12288 PPO steps, then frozen; gripping readout remains trainable',
            reward_implementation=objective.__module__+'.'+objective.__name__,
            reward_change='Continuous pose/contact/security guidance independent of scheduled handoff; unchanged loss budget')
        runner.train(policy_class=policy_class, extra_provenance={**provenance, **(extra_provenance or {})})


def review():
    from outputs.acquisition_units_fresh_20261103 import review_final as shared
    shared.ROOT, shared.RUN = ROOT, RUN
    with patch.object(adapter, 'grasp_objective', grasp_objective):
        shared.main()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train', 'review'))
    {'prepare': prepare, 'train': train, 'review': review}[parser.parse_args().stage]()
