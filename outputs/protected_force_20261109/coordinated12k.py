"""Fresh 12,288-step coordinate-acquisition screen; no automatic evaluation."""
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from environment.config import write_json
from rl import training
from rl.actions import FingerEffortResidual, NativeResidual
from outputs.mug_clean_fresh_20261103 import snapshot_eval
from . import merged50k as shared
from .coordinated_acquisition import CoordinatedEnv
from .coordinated_policy import CoordinatedPolicy
from .terminal_failure50k import SETTINGS


OUT = Path('runs/merged_coordinated_acquisition_fresh12k_20261112')
SETUP = Path('outputs/cup_no_carton_fresh50k_20261110/settings.json')
REFERENCE = Path('runs/merged_terminal_failure_corrected_fresh50k_20261111')


def historical_screen():
    rows = [json.loads(line) for line in (REFERENCE/'episodes.jsonl').read_text().splitlines()]
    rows = [row for row in rows if row['step'] <= 12288]
    counts = Counter(row['case']['object_type'] for row in rows)
    wins = Counter(row['case']['object_type'] for row in rows if row['success'])
    return dict(source=str(REFERENCE/'episodes.jsonl'), through_step=12288,
        episodes=len(rows), successes=sum(row['success'] for row in rows),
        by_family={name: dict(episodes=counts[name], successes=wins[name]) for name in sorted(counts)},
        interpretation='Historical training prefix only, not a matched final 12k evaluation; no reference 12k checkpoint exists.')


def verify_execution(model, factory, observation, **kwargs):
    loaded, normalizer = training.load_agent(OUT/'checkpoints/initial', factory)
    reference, reference_normalizer = training.load_agent(REFERENCE/'checkpoints/initial', factory)
    env = factory()
    try:
        for name, value in reference.policy.state_dict().items():
            torch.testing.assert_close(model.policy.state_dict()[name], value, rtol=0, atol=0)
        probe = {key: value[:64] for key, value in observation.items()}
        with torch.no_grad():
            expected = model.policy.get_distribution(probe).distribution
            actual = loaded.policy.get_distribution(probe).distribution
            torch.testing.assert_close(expected.mean, actual.mean, rtol=0, atol=0)
            torch.testing.assert_close(expected.stddev, actual.stddev, rtol=0, atol=0)
        obs, _ = env.reset(seed=43)
        assert env.plan_available, env.error
        phases = set()
        while True:
            env.residual.begin_action()
            effort = bool(obs['state'][198] > .5)
            assert env.residual.effort_active == effort
            phases.add('effort' if effort else 'position')
            probe_action = np.linspace(-.2, .2, 14)
            native = env.residual.coordinates_to_joint(probe_action)
            expected_map = FingerEffortResidual if effort else NativeResidual
            np.testing.assert_array_equal(env.residual.apply(env.nominal_command, probe_action),
                expected_map.apply(env.residual, env.nominal_command, native))
            if effort:
                np.testing.assert_array_equal(native, probe_action)
            else:
                restored = env.residual.coordinates_to_joint(env.residual.joint_to_coordinates(probe_action))
                np.testing.assert_allclose(restored, probe_action, atol=1e-14)
            action = model.predict(obs, deterministic=True)[0]
            obs, reward, done, truncated, info = env.step(action)
            np.testing.assert_allclose(reward, sum(info['reward_terms'].get(key, 0.) for key in
                ('success', 'shaping', 'collision', 'secure_grasp', 'contact_loss', 'slip',
                 'dense_progress', 'execution_failure', 'terminal_failure')), atol=1e-6)
            if done or truncated:
                break
        assert phases == {'position', 'effort'}
        checks = json.loads((OUT/'contracts.json').read_text())
        checks.update(checkpoint_reload_bit_exact=True, initial_weights_match_reference=True,
            physical_phase_alignment=True, coordinate_native_command_mapping=True,
            physical_reward_sum_verified=True, verification_episode_success=bool(info['success']))
        write_json(OUT/'contracts.json', checks)
        write_json(OUT/'experiment.json', dict(
            reference=str(REFERENCE), fresh_ppo=True, shared_initial_weights=True, seed=43,
            position_actions='Three closure coordinates and four shape coordinates; no accumulator.',
            basis='Inverse native action toward observed generated closing pose from observed nominal command.',
            covariance='Per finger, closure variance weight equals joint count; shape weights one; preserve total native action variance.',
            variance_budget_units='normalized native joint actions before asymmetric joint-target map and clipping',
            unchanged=['reward', 'wrist control', 'loaded-finger effort', 'release', 'generator', 'force warmup', 'gSDE renewal'],
            production_changed=False, automatic_evaluation=False, training_screen_reference=historical_screen()))
    finally:
        env.close()
        normalizer.close()
        reference_normalizer.close()


def defer_evaluation(*args, **kwargs):
    write_json(OUT/'evaluation_status.json', dict(status='not_requested',
        reason='This short training screen does not automatically launch a physical evaluation.'))


def main():
    setup = json.loads(SETUP.read_text())
    with (patch.object(shared, 'OUT', OUT), patch.object(shared, 'STEPS', 12288),
          patch.object(shared, 'GENERATOR', SETUP.parent/'bootstrap/grasp_generator.pt'),
          patch.object(shared, 'TEACHER', SETUP.parent/'combined_force_teacher.pt'),
          patch.object(shared, 'verify_execution', verify_execution),
          patch.object(snapshot_eval, 'evaluate', defer_evaluation)):
        shared.main(policy_class=CoordinatedPolicy, env_class=CoordinatedEnv,
            native92=True, setup=setup, terminal_settings=SETTINGS)
    manifest = json.loads((OUT/'manifest.json').read_text())
    manifest.update(status='training_complete_screen_pending', training_screen_reference=historical_screen())
    write_json(OUT/'manifest.json', manifest)


if __name__ == '__main__':
    from outputs.protected_force_20261109.coordinated12k import main as run
    run()
