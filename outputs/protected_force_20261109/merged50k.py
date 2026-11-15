"""Side experiment: Cartesian acquisition, protected effort control, ordinary PPO."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.save_util import load_from_zip_file

from controller.grasp_network import Generator
from environment.config import write_json
from rl import training
from rl.actions import PhaseResidual
from rl.actions import NativeResidual, FingerEffortResidual
from rl.callbacks import isolated_randomness, save_policy_bundle
from rl.force_learning import fit_force, calibrate_exploration
from rl.ppo import LoggedPPO
from outputs.ppo90_level1_20261108.cartesian_residual import CartesianGripEnv
from outputs.ppo90_level1_20261108.force_state_policy import CurrentForceState
from .policy import ProtectedForcePolicy
from .rescue_scratch import append_record

ROOT = Path(__file__).parent
OUT = Path('runs/merged_cartesian_effort_fresh50k_20261110')
INITIAL73 = Path('outputs/ppo90_level1_20261108/fresh_seed43_bootstrap/initial')
GENERATOR = INITIAL73/'grasp_generator.pt'
TEACHER = Path('runs/production_level4_reused128_fresh25k_audit_20261109/bootstrap/force_teacher.pt')
STEPS = 50176


class MergedEnv(CartesianGripEnv):
    def holding(self):
        demo = self.controller.plan.demonstration
        duration = np.ptp(demo.times)
        progress = np.float32(np.clip((self.source_time-demo.times[0])/duration, 0., 1.))
        release = np.float32((demo.events['release']['start_seconds']-demo.times[0]-self.dt)/duration)
        return self.controller.acquisition.started is not None and progress < release

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        if self.plan_available:
            # Retain the Cartesian adapter and reward wrapper; execute fingers
            # through the existing position/acquisition and effort/holding map.
            self.residual = PhaseResidual(self.scene, acquired=self.holding)
            self.arm_coordinates.native = self.residual
        return result


class MergedPolicy(ProtectedForcePolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.force_net = CurrentForceState(self.force_net).requires_grad_(False)
        self.reference_encoder = deepcopy(self.features_extractor).requires_grad_(False)
        self.register_buffer('acquisition_unit', self.action_net.scale[7:].clone())
        self.register_buffer('acquisition_noise', torch.ones(7, device=self.device))
        # Reconstruct the same trainable parameter groups during checkpoint load.
        self.set_learning_stage(self.learning_stage)

    def set_learning_stage(self, stage):
        super().set_learning_stage(stage)
        if hasattr(self, 'reference_encoder'):
            self.reference_encoder.requires_grad_(False)
            self.features_extractor.requires_grad_(stage == 'joint')
            self.optimizer = self.optimizer_class(
                [p for p in self.parameters() if p.requires_grad],
                lr=self.optimizer.param_groups[0]['lr'], **self.optimizer_kwargs)

    def extract_features(self, observation, *args, **kwargs):
        features = MultiInputActorCriticPolicy.extract_features(self, observation, *args, **kwargs)
        with torch.no_grad():
            self.force_latent = self.force_net(self.reference_encoder(observation))
        self.task_latent = self.task_net(features)
        return features

    def set_phase(self, observation):
        super().set_phase(observation)
        if hasattr(self, 'acquisition_unit'):
            self.position_scale = self.acquisition_unit.expand_as(self.position_scale)
            self.action_dist.phase_gain[:, 7:] *= torch.where(
                self.acquired, torch.ones_like(self.position_scale), self.acquisition_noise)


def save(model, env, name):
    destination = OUT/'checkpoints'/name
    if getattr(model, 'grasp_learner', None) is None:
        from outputs.level1_frozen_gen100k_20261108.run import FrozenGenerator
        saved = torch.load(GENERATOR, weights_only=True)
        learner = FrozenGenerator(saved['settings'], model.seed)
        learner.load(GENERATOR)
        if getattr(model, 'grasp_generator', None) is not None:
            learner.network.load_state_dict(model.grasp_generator.state_dict())
        learner.phase = 'ppo'
        model.grasp_learner = learner
    with isolated_randomness():
        save_policy_bundle(model, env, destination, 'post_update')


class MergedPPO(LoggedPPO):
    def train(self):
        super().train()
        append_record(OUT/'updates.jsonl', dict(step=self.num_timesteps,
            optimization=self.optimization_stats,
            metrics={k:float(v) for k,v in self.logger.name_to_value.items()
                     if isinstance(v, (int, float, np.number))}))
        if self.num_timesteps in (25600, STEPS):
            save(self, self.get_env(), f'step_{self.num_timesteps:09d}')


class Episodes(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rows = []

    def _on_step(self):
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                row = dict(step=self.num_timesteps, case=info['case'], success=info['success'],
                           plan_available=info['plan_available'], status=info['status'])
                for key in ('terminal_failure_reason','physical_pickup','simulation_seconds','reward_terms'):
                    if key in info:
                        row[key]=info[key]
                self.rows.append(row)
                append_record(OUT/'episodes.jsonl', row)
                recent = self.rows[-100:]
                print(f"EPISODE {len(self.rows)} step={self.num_timesteps} "
                      f"{info['case']['object_type']} success={info['success']} "
                      f"last100={sum(r['success'] for r in recent)}/{len(recent)}", flush=True)
        return True


def verify(policy, observation):
    bank = {k:v[:256].clone() for k,v in observation.items()}
    frozen = {k:v.clone() for k,v in policy.state_dict().items()
              if k.startswith(('reference_encoder.', 'force_net.', 'reference_weight', 'reference_bias'))}
    for phase in ('acquisition', 'holding', 'release'):
        bank['state'][:,198] = float(phase != 'acquisition')
        bank['state'][:,102] = float(policy.release_progress)+.01 if phase == 'release' else .1
        policy.reset_noise(len(bank['state']))
        action, _, logp = policy(bank)
        _, checked, _ = policy.evaluate_actions(bank, action)
        torch.testing.assert_close(logp, checked, rtol=1e-4, atol=2e-4)
        policy.zero_grad(set_to_none=True)
        mean = policy.get_distribution(bank).distribution.mean
        mean.sum().backward()
        assert policy.arm_delta.weight.grad is not None and policy.arm_delta.weight.grad.abs().sum() > 0
        head = policy.position_head if phase == 'acquisition' else policy.action_net if phase == 'holding' else policy.release_delta
        assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in policy.force_net.parameters())
        if phase == 'holding':
            expected = torch.nn.functional.linear(policy.force_latent,
                policy.reference_weight, policy.reference_bias)*policy.action_net.scale[7:]*policy.force_mean_gain
            torch.testing.assert_close(mean[:,7:], expected)
    assert all(torch.equal(v, policy.state_dict()[k]) for k,v in frozen.items())
    policy.zero_grad(set_to_none=True)
    policy.optimizer.state.clear()
    policy.reset_noise()
    write_json(OUT/'contracts.json', dict(phases_checked=['acquisition','holding','release'],
        sampled_log_probability_matches=True, reference_frozen=True,
        zero_correction_reproduces_supervised_effort=True, all_control_heads_have_gradients=True,
        initial_optimizer_entries=0, initial_ppo_steps=0))


def verify_execution(model, factory, observation, *, release_effort=False, extra_reward_terms=()):
    loaded, normalizer = training.load_agent(OUT/'checkpoints/initial', factory)
    physical = factory()
    try:
        probe = {k:v[:64] for k,v in observation.items()}
        with torch.no_grad():
            expected = model.policy.get_distribution(probe).distribution
            actual = loaded.policy.get_distribution(probe).distribution
            torch.testing.assert_close(expected.mean, actual.mean, rtol=0, atol=0)
            torch.testing.assert_close(expected.stddev, actual.stddev, rtol=0, atol=0)
        frozen = {k:v.clone() for k,v in loaded.policy.state_dict().items()
                  if k.startswith(('reference_encoder.', 'force_net.', 'reference_weight', 'reference_bias'))}
        loaded.policy.optimizer.zero_grad()
        loaded.policy.get_distribution(probe).distribution.mean.sum().backward()
        loaded.policy.optimizer.step()
        assert all(torch.equal(v, loaded.policy.state_dict()[k]) for k,v in frozen.items())
        obs, _ = physical.reset(seed=43)
        phases = set()
        while True:
            state = obs['state']
            holding = bool(state[198] > .5 and state[102] < np.float32(model.policy.release_progress.item()))
            assert physical.holding() == holding
            phase = 'acquisition' if state[198] < .5 else 'holding' if holding else 'release'
            phases.add(phase)
            effort = bool(state[198] > .5) if release_effort else holding
            physical.residual.begin_action()
            assert physical.residual.effort_active == effort
            action = np.linspace(-.2, .2, 14)
            expected_map = FingerEffortResidual if effort else NativeResidual
            expected_action = action if effort else np.clip(
                action*getattr(physical.residual, 'acquisition_gain', 1.), -1., 1.)
            np.testing.assert_array_equal(physical.residual.apply(physical.nominal_command, action),
                expected_map.apply(physical.residual, physical.nominal_command, expected_action))
            action = model.predict(obs, deterministic=True)[0]
            obs, reward, done, truncated, info = physical.step(action)
            np.testing.assert_allclose(reward, sum(info['reward_terms'].get(k, 0.) for k in
                ('success','shaping','collision','secure_grasp','contact_loss','slip',
                 'dense_progress','execution_failure','terminal_failure') + tuple(extra_reward_terms)), atol=1e-6)
            assert physical.residual.effort_active == effort
            if done or truncated:
                break
        assert phases == {'acquisition', 'holding', 'release'} or info.get('terminal_failure_reason') in {'missed_pickup','object_lost'}
        checks = json.loads((OUT/'contracts.json').read_text())
        checks.update(checkpoint_reload_bit_exact=True, reference_frozen_after_adam=True,
            physical_episode_phase_alignment=True, acquisition_position_mapping=True,
            release_mapping='effort' if release_effort else 'position',
            physical_reward_sum_verified=True,
            generator_matches_73_initial=True)
        write_json(OUT/'contracts.json', checks)
    finally:
        normalizer.close()
        physical.close()


def main(*, policy_class=MergedPolicy, env_class=MergedEnv, native92=False, prepare_only=False, setup=None,terminal_settings=None):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=False)
    previous = Path('runs/ppo73_repeat_size20_fresh100k_20261110')
    manifest = json.loads((previous/'manifest.json').read_text(encoding='utf-8-sig'))
    environment, controller = manifest['resolved_environment'], manifest['resolved_controller']
    config = json.loads((ROOT/'acquisition_features50k/configuration.json').read_text())
    if setup is not None:
        environment, controller, config = deepcopy(setup['environment']), deepcopy(setup['controller']), deepcopy(setup['config'])
    if native92:
        from environment.config import load_yaml
        defaults = load_yaml(Path(__file__).with_name('merged_controller.yaml'))
        controller.setdefault('unloaded_finger_correction', defaults['unloaded_finger_correction'])
    config.update(seed=43, total_timesteps=STEPS)
    build_config = deepcopy(config)
    config['force_learning'] = None
    config['grasp_generator']['resume'] = None
    write_json(OUT/'configuration.json', config)
    record = dict(status='force_warmup', fresh_ppo=True, fresh_force_warmup=True,
        teacher_data=str(TEACHER), initial_ppo_steps=0, resolved_environment=environment,
        resolved_controller=controller, requested_timesteps=STEPS, actual_timesteps=0,
        generator_frozen=True, generator=str(GENERATOR), rollout_steps=1024,
        ppo_algorithm='Standard LoggedPPO/SB3; no pooled collections or post-step backtracking',
        learning_sequence='Baseline force warm-up, then joint correction learning',
        arm_control='92% native joint residuals' if native92 else '73% Cartesian wrist residuals',
        release_control='92% effort mapping and calibration' if native92 else '73% position mapping and calibration',
        acquisition_exploration='92% native position units and rollout noise refresh' if native92 else
            '73% physical units; regular gSDE refresh every16 decisions')
    write_json(OUT/'manifest.json', record)
    if terminal_settings is not None:
        record['terminal_failure']=terminal_settings
        write_json(OUT/'terminal_failure.json',terminal_settings)
        write_json(OUT/'manifest.json',record)
    saved = torch.load(GENERATOR, weights_only=True)
    generator = Generator(saved['config']).eval()
    generator.load_state_dict(saved['state'])
    generator.requires_grad_(False)
    factory = lambda: env_class(environment, controller, config, grasp_network=generator)
    model = env = None
    try:
        with patch.object(training, 'ForcePolicy', policy_class), patch.object(training, 'LoggedPPO', MergedPPO):
            model, env = training.build_agent(factory, build_config)
        assert model.num_timesteps == 0 and not model.policy.optimizer.state
        model.learning_rate = 3e-4
        episodes = [e for e in torch.load(TEACHER, weights_only=True) if e['success'] and e['samples']]
        report = fit_force(model, episodes, seed=config['seed'])
        model.learning_rate = config['ppo']['learning_rate']
        write_json(OUT/'force_pretraining.json', report)
        policy = model.policy
        # Baseline examples have zero arm residuals. Match the 73% reference's
        # removal of coefficients for this unobserved input variation.
        assert all(torch.count_nonzero(s['state'][105:112]) == 0 for e in episodes for s in e['samples'])
        with torch.no_grad():
            policy.force_net.base[0].weight[:,105:112].zero_()
            if not native92:
                _, prior_parameters, _ = load_from_zip_file(INITIAL73/'policy.zip', device='cpu')
                for name in ('release_gain', 'original_finger_scale'):
                    getattr(policy, name).copy_(prior_parameters['policy'][name])
        policy.reference_encoder.load_state_dict(policy.features_extractor.state_dict())
        policy.install_reference()
        policy.set_learning_stage('joint')
        model.policy_kwargs['learning_stage'] = 'joint'
        bank = torch.load(Path('outputs/ppo90_level1_20261108/conditional_variance_update_probe_bounded_physical_readout_arm_reference_complete_credit/real_rollout.pt'), weights_only=False)['observation']
        if not native92:
            with torch.no_grad():
                policy.action_net.scale[:7].fill_(.1)
                target = torch.as_tensor(model.force_initial_std, device=model.device)
                target[:7] = .02
                calibrate_exploration(policy, policy.features_extractor(bank), target_std=target)
                units = json.loads(Path('outputs/ppo90_level1_20261108/acquisition_units.json').read_text())['target_std']
                policy.acquisition_unit.copy_(torch.tensor(units, device=model.device))
                early = bank['state'][:,198] < .5
                inputs = {k:v[early] for k,v in bank.items()}
                std = policy.get_distribution(inputs).distribution.stddev[:,7:].median(0).values
                policy.acquisition_noise.copy_(policy.acquisition_unit/std)
        verify(policy, bank)
        if not native92:
            model.sde_sample_freq = 16
        model.grasp_generator = generator
        model.set_logger(configure(str(OUT), ['csv']))
        save(model, env, 'initial')
        with isolated_randomness():
            verify_execution(model, factory, bank, release_effort=native92)
        if prepare_only:
            record['status'] = 'validated_initialization'
            return
        record['status'] = 'running'
        write_json(OUT/'manifest.json', record)
        print(f'START fresh merged PPO{STEPS};1024-step rollouts;8 optimizer steps per update', flush=True)
        model.learn(STEPS, callback=Episodes())
        record['status'] = 'evaluating'
        write_json(OUT/'manifest.json', record)
        from outputs.mug_clean_fresh_20261103 import snapshot_eval
        cases = (setup['cases'] if setup is not None else
                 json.loads(Path('outputs/ppo90_level1_20261108/repeat_size20_cases.json').read_text()))
        with patch.object(snapshot_eval, 'ResidualEnv', env_class), isolated_randomness():
            snapshot_eval.evaluate(OUT, cases, OUT/'evaluations'/f'final{STEPS//1000}k', 'current', generator,
                                  checkpoint=OUT/f'checkpoints/step_{STEPS:09d}')
        record['status'] = 'complete'
    except BaseException as error:
        record.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        record['actual_timesteps'] = model.num_timesteps if model else 0
        write_json(OUT/'manifest.json', record)
        if env is not None:
            env.close()


if __name__ == '__main__':
    # Use the importable class identity for SB3 checkpoint serialization.
    from outputs.protected_force_20261109.merged50k import main as run
    run()
