"""Fresh contact-observation PPO with sequential post-update 50k evaluations."""
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import torch
from stable_baselines3.common.save_util import load_from_zip_file

from environment.config import write_json
from rl import training
from outputs.merged_million_20261112 import run as periodic
from outputs.protected_force_20261109 import merged50k as shared
from outputs.protected_force_20261109.contact_ablation import run as contacts
from outputs.protected_force_20261109.contact_mechanics.features import ContactFeatures
from outputs.protected_force_20261109.optimizer_coupling.algorithm import SplitLossPPO

ROOT = Path(__file__).parent
OUT = Path('runs/contact_observations_fresh1m_20261113')
REFERENCE = Path('runs/merged_contact_inputs_fresh50k_20261112')
ORIGINAL_VERIFY = shared.verify_execution


class PeriodicContactPPO(SplitLossPPO):
    def train(self):
        super().train()
        if self.num_timesteps not in periodic.schedule():
            return
        checkpoint = OUT / 'checkpoints' / f'step_{self.num_timesteps:09d}'
        if not checkpoint.exists():
            shared.save(self, self.get_env(), checkpoint.name)
        cases = json.loads((ROOT / 'settings.json').read_text())['cases']
        periodic.evaluate(OUT, cases, None, 'policy', self.grasp_generator, checkpoint=checkpoint)


def verify(model, *args, **kwargs):
    ORIGINAL_VERIFY(model, *args, **kwargs)
    _, saved, _ = load_from_zip_file(REFERENCE / 'checkpoints/initial/policy.zip', device='cpu')
    contacts.assert_exact(model.policy.state_dict(), saved['policy'], 'fresh_contact_policy')
    assert model.num_timesteps == 0 and not model.policy.optimizer.state
    assert not torch.count_nonzero(model.policy.features_extractor.contact_projection)
    assert model.policy.features_extractor.contact_projection.requires_grad
    assert not model.policy.reference_encoder.contact_projection.requires_grad
    config = json.loads((OUT / 'configuration.json').read_text())
    expected = json.loads((REFERENCE / 'configuration.json').read_text())
    expected['total_timesteps'] = periodic.STEPS
    expected['validation'] = config['validation']
    assert config == expected
    manifest = json.loads((OUT / 'manifest.json').read_text())
    reference = json.loads((REFERENCE / 'manifest.json').read_text())
    contacts.assert_controller_compatible(manifest['resolved_controller'], reference['resolved_controller'])
    for key in ('resolved_environment', 'terminal_failure'):
        assert manifest[key] == reference[key]
    manifest['ppo_algorithm'] = 'SplitLossPPO: one task actor and primary critic; separately clipped gradients'
    manifest['requested_timesteps'] = periodic.REQUESTED
    manifest['rollout_completed_target'] = periodic.STEPS
    write_json(OUT / 'manifest.json', manifest)
    write_json(OUT / 'experiment.json', dict(
        fresh_ppo=True, resume=None, initial_policy_matches_contact_experiment=True,
        initial_optimizer_entries=0, contact_features=36, generator_frozen=True,
        evaluation_steps=periodic.schedule(), evaluation_scenes=100,
        production_files_verified=contacts.check_production()))
    print('Verified fresh contact policy, optimizer, physical contracts and reference settings.', flush=True)


def main():
    if OUT.exists():
        raise FileExistsError(f'Refusing to overwrite or resume {OUT}')
    contacts.check_production()
    with ExitStack() as stack:
        for obj, name, value in (
            (periodic, 'ROOT', ROOT), (periodic, 'OUT', OUT),
            (periodic, 'Native92Env', contacts.ContactMeasuredEnv),
            (shared, 'OUT', OUT), (shared, 'STEPS', periodic.STEPS),
            (shared, 'GENERATOR', periodic.GENERATOR), (shared, 'TEACHER', periodic.TEACHER),
            (shared, 'MergedPPO', PeriodicContactPPO),
            (shared, 'Episodes', contacts.AblationEpisodes),
            (shared, 'verify_execution', verify),
            (training, 'GeometryFeatures', ContactFeatures),
            (periodic.snapshot_eval, 'evaluate', periodic.evaluate),
        ):
            stack.enter_context(patch.object(obj, name, value))
        setup = periodic.prepare()
        shared.main(policy_class=contacts.Native92Policy,
                    env_class=contacts.ContactMeasuredEnv, native92=True,
                    setup=setup, terminal_settings=contacts.SETTINGS)


if __name__ == '__main__':
    from outputs.contact_million_20261113.run import main
    main()
