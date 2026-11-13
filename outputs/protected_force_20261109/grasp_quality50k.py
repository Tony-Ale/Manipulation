"""Matched side experiment: task failure credit and local grasp credit separated."""
import json
from pathlib import Path
from unittest.mock import patch

import torch
from stable_baselines3.common.save_util import load_from_zip_file

from . import acquisition_credit12k as runner
from . import merged50k as shared
from .grasp_hold12k import OBJECTIVE as HOLD_OBJECTIVE
from .grasp_hold_credit import GraspHoldEnv


OUT = Path('runs/merged_grasp_quality_credit_fresh50k_20261112')
REFERENCE = Path('runs/merged_grasp_hold_credit_fresh50k_20261112')
OBJECTIVE = dict(HOLD_OBJECTIVE,
    name='separate_grasp_quality',
    grasp_hold_reward='Unchanged through-release quality, potential and approach disturbance; no copied local terminal failure penalty. Full-task failure remains -10.',
    measurement_sampling='Existing physical metrics at the first policy endpoint after opening, and at episode end; no extra physics or contact queries')


class GraspQualityEnv(GraspHoldEnv):
    include_local_failure_penalty = False

    def reset(self, **kwargs):
        self.release_measurement = None
        return super().reset(**kwargs)

    def measurement(self, info):
        return dict(simulation_seconds=info['simulation_seconds'], source_time=self.source_time,
            **info['metrics'], stable_seconds=info['stable_seconds'],
            final_graph_match=info['final_graph_match'],
            physical_pickup=self.holding_failure.picked,
            release_inside=self.holding_failure.release_started,
            release_command=self.controller.release is not None)

    def step(self, action):
        result = super().step(action)
        _, _, terminated, truncated, info = result
        if self.plan_available:
            if self.release_measurement is None and self.controller.release is not None:
                self.release_measurement = self.measurement(info)
            if terminated or truncated:
                info['physical_outcome'] = dict(release=self.release_measurement,
                    terminal=self.measurement(info))
        elif terminated or truncated:
            info['physical_outcome'] = dict(release=None, terminal=None)
        return result


class PhysicalEpisodes(shared.Episodes):
    def _on_step(self):
        result = super()._on_step()
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                shared.append_record(shared.OUT/'physical_episodes.jsonl', dict(
                    step=self.num_timesteps, case=info['case'], success=info['success'],
                    reason=info.get('terminal_failure_reason'), **info['physical_outcome']))
        return result


def main():
    original_verify = runner.verify

    def verify(*args, output, **kwargs):
        original_verify(*args, output=output, **kwargs)
        model = args[0]
        _, saved, _ = load_from_zip_file(REFERENCE/'checkpoints/initial/policy.zip', device='cpu')
        current = model.policy.state_dict()
        assert current.keys() == saved['policy'].keys()
        for name, value in saved['policy'].items():
            torch.testing.assert_close(current[name], value, rtol=0, atol=0)
        assert model.num_timesteps == 0 and not model.policy.optimizer.state
        assert json.loads((output/'configuration.json').read_text()) == json.loads(
            (REFERENCE/'configuration.json').read_text())
        manifest = json.loads((output/'manifest.json').read_text())
        reference = json.loads((REFERENCE/'manifest.json').read_text())
        for key in ('resolved_environment', 'resolved_controller', 'generator', 'teacher_data'):
            assert manifest[key] == reference[key], key
        checks = json.loads((output/'contracts.json').read_text())
        checks.update(matched_hold_initial_policy_bit_exact=True,
                      fresh_local_critic=True, fresh_empty_optimizer=True,
                      matched_environment_controller_config=True)
        shared.write_json(output/'contracts.json', checks)

    def reference():
        episodes = [json.loads(line) for line in (REFERENCE/'episodes.jsonl').read_text().splitlines()]
        return dict(source=str(REFERENCE), steps=50176, episodes=len(episodes),
                    successes=sum(row['success'] for row in episodes),
                    comparison='Same seeded scene stream; compare both step-matched and scene-matched outcomes')

    with (patch.object(runner, 'verify', verify), patch.object(runner, 'historical_screen', reference),
          patch.object(shared, 'Episodes', PhysicalEpisodes)):
        runner.main(steps=50176, output=OUT, env_class=GraspQualityEnv, objective=OBJECTIVE)


if __name__ == '__main__':
    from outputs.protected_force_20261109.grasp_quality50k import main as run
    run()
