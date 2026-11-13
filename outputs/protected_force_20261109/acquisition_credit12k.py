"""Fresh acquisition-local credit screen; production files are not modified."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from environment.config import write_json
from stable_baselines3.common.save_util import load_from_zip_file
from outputs.mug_clean_fresh_20261103 import snapshot_eval
from . import merged50k as shared
from .acquisition_credit import AcquisitionPolicy, AcquisitionEnv, AcquisitionPPO
from .terminal_failure50k import SETTINGS
from .coordinated12k import historical_screen

OUT = Path('runs/merged_acquisition_credit_corrected_fresh12k_20261112')
SETUP = Path('outputs/cup_no_carton_fresh50k_20261110/settings.json')
REFERENCE = Path('runs/merged_terminal_failure_corrected_fresh50k_20261111')
original_verify = shared.verify_execution


def verify(model, factory, bank, *, output=None, **kwargs):
    output = OUT if output is None else Path(output)
    _, parameters, _ = load_from_zip_file(REFERENCE/'checkpoints/initial/policy.zip', device='cpu')
    for name, value in parameters['policy'].items():
        torch.testing.assert_close(model.policy.state_dict()[name], value, rtol=0, atol=0)
    original_verify(model, factory, bank, **kwargs)
    probe = {k:v[:64] for k,v in bank.items()}
    model.policy.zero_grad(set_to_none=True)
    (model.policy.local_value(probe)-1.).square().mean().backward()
    assert model.policy.acquisition_value.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.policy.force_net.parameters())
    model.policy.zero_grad(set_to_none=True)
    checks = json.loads((output/'contracts.json').read_text())
    checks.update(common_initial_weights_bit_exact=True, local_value_has_gradient=True)
    write_json(output/'contracts.json', checks)


def defer(*args, output=None, **kwargs):
    output = OUT if output is None else Path(output)
    write_json(output/'evaluation_status.json', dict(status='pending_training_screen',
        reason='Physical comparison follows only if pickup and overall training outcomes improve.'))


def main(*, steps=12288, output=None, env_class=AcquisitionEnv, objective=None):
    output = OUT if output is None else Path(output)
    setup = json.loads(SETUP.read_text())
    if steps <= 0 or steps % setup['config']['ppo']['n_steps']:
        raise ValueError('Use a positive whole-rollout training budget')
    if objective is None:
        objective = dict(name='acquisition',
            acquisition_reward='Existing quality integrated over acquisition, potential difference, plus worst observed airborne security at lift end',
            boundary='Existing demonstration lift_off end, or earlier episode termination',
            episode_metric='acquisition_score: worst observed airborne security, or zero without a completed lift')
    metadata = dict(source='https://arxiv.org/abs/2509.14816', adaptation=True,
        actor='One unchanged 14-action actor; full-task and local clipped surrogates',
        auxiliary_weight=1., auxiliary_value_weight='same vf_coef as task critic',
        task_reward_unchanged=True, action_mapping_unchanged=True, production_changed=False,
        training_reference=historical_screen(), **objective)
    algorithm = f"SB3 clipped PPO with separate {objective['name']} advantage and value head; one actor"

    def verify_run(*args, **kwargs):
        verify(*args, output=output, **kwargs)
        # Authoritative objective metadata exists before the first PPO update.
        write_json(output/'experiment.json', metadata)

    def defer_run(*args, **kwargs):
        defer(*args, output=output, **kwargs)

    with (patch.object(shared, 'OUT', output), patch.object(shared, 'STEPS', steps),
          patch.object(shared, 'GENERATOR', SETUP.parent/'bootstrap/grasp_generator.pt'),
          patch.object(shared, 'TEACHER', SETUP.parent/'combined_force_teacher.pt'),
          patch.object(shared, 'MergedPPO', AcquisitionPPO),
          patch.object(shared, 'verify_execution', verify_run), patch.object(snapshot_eval, 'evaluate', defer_run)):
        shared.main(policy_class=AcquisitionPolicy, env_class=env_class,
                    native92=True, setup=setup, terminal_settings=SETTINGS)
    manifest = json.loads((output/'manifest.json').read_text())
    manifest.update(status='training_complete_screen_pending', ppo_algorithm=algorithm,
        local_objective=objective['name'], environment_class=f'{env_class.__module__}.{env_class.__name__}')
    write_json(output/'manifest.json', manifest)


if __name__ == '__main__':
    from outputs.protected_force_20261109.acquisition_credit12k import main as run
    run()
