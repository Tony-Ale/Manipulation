"""Fresh merged PPO on the recent four-object domain; sequential 50k evaluations."""
from contextlib import ExitStack
import hashlib
import json
from math import ceil
from pathlib import Path
from unittest.mock import patch

from environment.config import write_json
from rl.callbacks import isolated_randomness
from outputs.mug_clean_fresh_20261103 import snapshot_eval
from outputs.protected_force_20261109 import merged50k as shared
from outputs.protected_force_20261109.merged_native92 import (
    Native92Env, Native92Policy, assert_controller_compatible)

ROOT = Path(__file__).parent
OUT = Path('runs/merged_native92_four_objects_fresh1m_20261112')
SETUP = Path('outputs/cup_no_carton_fresh50k_20261110/settings.json')
REQUESTED = 1_000_000
INTERVAL = 50_000
ROLLOUT = 1024
STEPS = ceil(REQUESTED / ROLLOUT) * ROLLOUT
GENERATOR = SETUP.parent / 'bootstrap/grasp_generator.pt'
TEACHER = SETUP.parent / 'combined_force_teacher.pt'
ORIGINAL_EVALUATE = snapshot_eval.evaluate


def schedule():
    return [ceil(step / ROLLOUT) * ROLLOUT
            for step in range(INTERVAL, REQUESTED + 1, INTERVAL)]


def evaluate(run, cases, output, name, network, *, checkpoint, **kwargs):
    # The shared runner's final evaluation reuses the last periodic evaluation.
    output = OUT / 'evaluations' / checkpoint.name
    status = output / 'status.json'
    if status.exists() and json.loads(status.read_text())['status'] == 'complete':
        return
    print(f'EVALUATING {checkpoint.name}: 100 fixed scenes', flush=True)
    with isolated_randomness(), patch.object(snapshot_eval, 'ResidualEnv', Native92Env):
        ORIGINAL_EVALUATE(run, cases, output, name, network, checkpoint=checkpoint, **kwargs)
    summary = json.loads((output / 'summary.json').read_text())['policies'][name]
    assert summary['count'] == 100
    write_json(status, dict(status='complete', checkpoint=str(checkpoint), **summary))
    print(f"EVALUATED {checkpoint.name}: {summary['successes']}/100", flush=True)


class PeriodicMergedPPO(shared.MergedPPO):
    def train(self):
        super().train()
        if self.num_timesteps not in schedule():
            return
        checkpoint = OUT / 'checkpoints' / f'step_{self.num_timesteps:09d}'
        if not checkpoint.exists():
            shared.save(self, self.get_env(), checkpoint.name)
        cases = json.loads((ROOT / 'settings.json').read_text())['cases']
        evaluate(OUT, cases, None, 'current', self.grasp_generator, checkpoint=checkpoint)


def prepare():
    setup = json.loads(SETUP.read_text())
    old = json.loads(Path('runs/merged_native92_effort_fresh50k_20261110/configuration.json').read_text())
    normalized = dict(setup['config'], force_learning=None)
    assert normalized == old, 'Four-object recipe differs from merged training settings'
    env = setup['environment']
    assert set(env['objects']['types']) == {'cup', 'bottle', 'triangular_prism', 'l_block'}
    for family in env['objects']['types']:
        bounds = env['objects'][family]['variation_percent']
        assert bounds['min'] == -20 and 0 < bounds['max'] <= 20
    assert setup['controller']['grasp']['refinement_level'] == 1
    assert setup['config']['ppo']['n_steps'] == ROLLOUT
    assert len(setup['cases']) == len({case['seed'] for case in setup['cases']}) == 100
    reference = json.loads(Path('runs/merged_contact_inputs_fresh50k_20261112/manifest.json').read_text())
    assert env == reference['resolved_environment']
    assert_controller_compatible(setup['controller'], reference['resolved_controller'])
    current_cases = json.loads(Path('outputs/protected_force_20261109/contact_ablation/evaluations/contacts/identity.json').read_text())['cases']
    assert setup['cases'] == current_cases
    setup['environment']['viewer']['mode'] = 'off'
    setup['config']['total_timesteps'] = STEPS
    setup['config']['validation']['every_steps'] = INTERVAL
    setup['config']['validation']['episodes'] = 100
    setup['config']['grasp_generator']['resume'] = None
    write_json(ROOT / 'settings.json', setup)
    write_json(ROOT / 'protocol.json', dict(
        fresh_ppo=True, resume=None, seed=43, requested_steps=REQUESTED,
        rollout_completed_steps=STEPS, evaluation_steps=schedule(),
        generator_frozen=True, generator=str(GENERATOR),
        baseline_teacher_data=str(TEACHER), force_warmup_fresh=True,
        learning_sequence='Fresh supervised force warm-up, protected reference, joint correction PPO',
        inputs={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (SETUP, GENERATOR, TEACHER)}))
    return setup


def main():
    setup = prepare()
    if OUT.exists():
        raise FileExistsError(f'Refusing to resume or overwrite {OUT}')
    with ExitStack() as stack:
        for obj, name, value in (
            (shared, 'OUT', OUT), (shared, 'STEPS', STEPS),
            (shared, 'GENERATOR', GENERATOR), (shared, 'TEACHER', TEACHER),
            (shared, 'MergedPPO', PeriodicMergedPPO),
            (snapshot_eval, 'evaluate', evaluate),
        ):
            stack.enter_context(patch.object(obj, name, value))
        shared.main(policy_class=Native92Policy, env_class=Native92Env,
                    native92=True, setup=setup)


if __name__ == '__main__':
    from outputs.merged_million_20261112.run import main
    main()
