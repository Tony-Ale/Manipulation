"""Merged side recipe with the 92% arm/acquisition action interface."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from environment.config import write_json
from rl.actions import PhaseResidual
from rl.force_policy import ForcePolicy
from stable_baselines3.common.save_util import load_from_zip_file
from rl import training
from outputs.ppo90_level1_20261108.balanced import BalancedEnv
from . import merged50k as shared
from outputs.merged_best_100k_corrections.fingers import pressure_command

OUT = Path('runs/merged_native92_effort_fresh50k_20261110')


def assert_controller_compatible(current, reference):
    """Allow the experimental finger switch while checking native settings exactly."""
    current, reference = dict(current), dict(reference)
    for settings in (current, reference):
        enabled = settings.pop('unloaded_finger_correction', True)
        if type(enabled) is not bool:
            raise ValueError('unloaded_finger_correction must be true or false')
    assert current == reference, 'Native controller settings differ from the reference'


class Native92Env(shared.MergedEnv):
    def __init__(self, environment_config, controller_config, rl_config, *args, **kwargs):
        controller_config = deepcopy(controller_config)
        enabled = controller_config.pop('unloaded_finger_correction', True)
        if type(enabled) is not bool:
            raise ValueError('unloaded_finger_correction must be true or false')
        self.unloaded_finger_correction = enabled
        self._finger_controller = None
        super().__init__(environment_config, controller_config, rl_config, *args, **kwargs)

    def _prepare_command(self):
        hold = self.controller.acquisition
        if hold is not self._finger_controller:
            if self.unloaded_finger_correction:
                hold.pressure_command = MethodType(pressure_command, hold)
            self._finger_controller = hold
        super()._prepare_command()

    def reset(self, **kwargs):
        result = BalancedEnv.reset(self, **kwargs)
        if self.plan_available:
            # The historical 92% path keeps effort units through release.
            self.residual = PhaseResidual(self.scene, acquired=lambda:
                self.controller.acquisition.started is not None)
        return result

    def step(self, action):
        # Pass arm actions directly to the existing native residual map.
        observation, reward, terminated, truncated, info = BalancedEnv.step(self, action)
        if terminated and not info['completed'] and info['plan_available']:
            cost = -self.rl_config['reward']['success']*self.control_gamma**max(self.executed_control_steps-1, 0)
            info['reward_terms']['execution_failure'] = cost
            reward += cost
        return observation, reward, terminated, truncated, info


class Native92Policy(shared.MergedPolicy):
    def set_phase(self, observation):
        # PosePolicy in the 92% experiment used these native position units
        # and unity pre-acquisition noise gain. Holding retains effort units.
        ForcePolicy.set_phase(self, observation)


def check():
    """Exercise the changed interface without starting a training run."""
    torch.set_num_threads(1)
    directory = shared.ROOT/'native92_release_validation'
    directory.mkdir(exist_ok=True)
    source = Path('runs/merged_cartesian_effort_fresh50k_20261110')
    manifest = json.loads((source/'manifest.json').read_text(encoding='utf-8-sig'))
    config = json.loads((source/'configuration.json').read_text())
    generator = None
    factory = lambda: Native92Env(manifest['resolved_environment'], manifest['resolved_controller'], config,
                                  grasp_network=generator)
    model, env = training.load_agent(source/'checkpoints/initial', factory)
    generator = model.grasp_generator
    try:
        policy = Native92Policy(model.observation_space, model.action_space, model.lr_schedule,
                                use_sde=True, **model.policy_kwargs)
        policy.load_state_dict(model.policy.state_dict())
        calibration = json.loads(Path('assets/models/learned_force_grasp/calibration.json').read_text())
        with torch.no_grad():
            policy.action_net.scale[:7].copy_(torch.tensor(calibration['mean_scale'][:7]))
            policy.release_gain.copy_(torch.tensor(calibration['release_gain']))
            policy.original_finger_scale.copy_(torch.tensor(calibration['mean_scale'][7:]))
        _, historical, _ = load_from_zip_file(
            'runs/earlystop_refresh100k_20261106/checkpoints/initial_step_000000000/policy.zip', device='cpu')
        for name in ('release_gain', 'original_finger_scale'):
            torch.testing.assert_close(getattr(policy, name), historical['policy'][name], rtol=0, atol=0)
        model.policy, model.policy_class = policy, Native92Policy
        model.sde_sample_freq = calibration['sde_sample_freq']
        assert model.num_timesteps == 0 and not policy.optimizer.state
        bank = torch.load(Path('outputs/ppo90_level1_20261108/conditional_variance_update_probe_bounded_physical_readout_arm_reference_complete_credit/real_rollout.pt'), weights_only=False)['observation']
        probe = {k:v[:64].clone() for k,v in bank.items()}
        probe['state'][:,198] = 0.
        policy.set_phase(probe)
        torch.testing.assert_close(policy.position_scale, policy.action_net.scale[7:].expand_as(policy.position_scale))
        torch.testing.assert_close(policy.action_dist.phase_gain, torch.ones_like(policy.action_dist.phase_gain))
        torch.testing.assert_close(policy.action_net.scale[:7], torch.tensor(calibration['mean_scale'][:7]))
        physical = factory()
        try:
            physical.reset(seed=43)
            assert physical.plan_available and not hasattr(physical, 'arm_coordinates')
            action = np.linspace(-.2, .2, 14)
            physical.residual.begin_action()
            command = physical.residual.apply(physical.nominal_command, action)
            centre = physical.nominal_command[physical.residual.actuators[:7]].clip(
                physical.residual.lower[:7], physical.residual.upper[:7])
            expected = centre+action[:7]*np.where(action[:7]>=0,
                physical.residual.upper[:7]-centre, centre-physical.residual.lower[:7])
            np.testing.assert_allclose(command[physical.residual.actuators[:7]], expected)
        finally:
            physical.close()
        shared.OUT = directory
        write_json(directory/'manifest.json', manifest)
        write_json(directory/'configuration.json', config)
        shared.verify(policy, bank)
        shared.save(model, env, 'initial')
        shared.verify_execution(model, factory, bank, release_effort=True)
        checks = json.loads((directory/'contracts.json').read_text())
        checks.update(native_arm_mapping=True, acquisition_units_match92=True,
                      acquisition_noise_gain_matches92=True, cartesian_mapping_removed=True,
                      release_calibration_matches92=True,
                      ppo_training_started=False)
        write_json(directory/'contracts.json', checks)
        print(json.dumps(checks), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.check:
        check()
    else:
        shared.OUT = shared.ROOT/'native92_fresh_launch_audit' if args.prepare_only else OUT
        shared.main(policy_class=Native92Policy, env_class=Native92Env, native92=True,
                    prepare_only=args.prepare_only)


if __name__ == '__main__':
    from outputs.protected_force_20261109.merged_native92 import main as run
    run()
