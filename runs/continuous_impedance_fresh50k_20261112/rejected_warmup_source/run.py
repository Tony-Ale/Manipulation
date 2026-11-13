"""Isolated continuous-impedance experiment; reuse scenes, reward and generator."""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from controller.grasp_network import Generator
from environment.config import write_json
from environment.scene import Scene
from rl.callbacks import isolated_randomness
from rl.training import load_agent
from outputs.protected_force_20261109 import merged50k as shared
from outputs.protected_force_20261109.contact_ablation.run import check_production
from outputs.protected_force_20261109.contact_mechanics.features import ContactFeatures
from outputs.protected_force_20261109.grasp_quality50k import PhysicalEpisodes
from outputs.protected_force_20261109.optimizer_coupling.algorithm import SplitLossPPO
from .env import ContinuousImpedanceEnv
from .policy import ImpedancePolicy, calibrate_noise

ROOT = Path(__file__).resolve().parent
OUT = Path('runs/continuous_impedance_fresh50k_20261112')
REFERENCE = Path('runs/merged_contact_inputs_fresh50k_20261112')
SETUP = Path('outputs/cup_no_carton_fresh50k_20261110/settings.json')
GENERATOR = SETUP.parent/'bootstrap/grasp_generator.pt'
TEACHER = SETUP.parent/'combined_force_teacher.pt'
STEPS = 50176


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def inputs():
    setup = read(SETUP)
    setup['config'] = read(REFERENCE/'configuration.json')
    saved = torch.load(GENERATOR, weights_only=True, map_location='cpu')
    generator = Generator(saved['config']).eval().requires_grad_(False)
    generator.load_state_dict(saved['state'])
    return setup, generator


def factory_for(setup, generator):
    return lambda case=None: ContinuousImpedanceEnv(setup['environment'], setup['controller'],
        setup['config'], case=case, grasp_network=generator)


class ImpedancePPO(SplitLossPPO):
    def train(self):
        # Reuse a few real rollout states; measuring output changes draws no RNG.
        observation = {key:torch.as_tensor(value.reshape((-1,)+value.shape[2:])[::16],
            device=self.device) for key,value in self.rollout_buffer.observations.items()}
        with torch.no_grad():
            before = self.policy.get_distribution(observation).distribution.mean.clone()
            weights = self.policy.action_net.weight.detach().clone()
        super().train()
        with torch.no_grad():
            distribution = self.policy.get_distribution(observation).distribution
            shared.append_record(OUT/'learning_effects.jsonl', dict(step=self.num_timesteps,
                action_mean_rms_change=(distribution.mean-before).square().mean(0).sqrt().tolist(),
                action_head_weight_change=(self.policy.action_net.weight-weights).norm(dim=1).tolist(),
                action_std_median=distribution.stddev.median(0).values.tolist()))


def build(factory, config):
    calibration = read('assets/models/learned_force_grasp/calibration.json')
    vector = DummyVecEnv([lambda: Monitor(factory())])
    env = VecNormalize(vector, norm_obs=False, norm_reward=False,
        gamma=config['ppo']['gamma'], norm_obs_keys=['state'])
    env.training = False
    policy = config['policy']
    scales = calibration['mean_scale'] + [1., 1., 1.]
    model = ImpedancePPO(ImpedancePolicy, env, **config['ppo'], use_sde=True,
        sde_sample_freq=calibration['sde_sample_freq'], seed=config['seed'], device=config['device'],
        policy_kwargs=dict(net_arch=dict(pi=policy['actor_layers'], vf=policy['critic_layers']),
            features_extractor_class=ContactFeatures,
            features_extractor_kwargs=dict(point_layers=policy['point_layers']),
            activation_fn=torch.nn.Tanh, log_std_init=-5., ortho_init=policy['ortho_init'],
            mean_scale=scales, variance_epsilon=calibration['variance_epsilon'],
            optimizer_class=torch.optim.Adam, optimizer_kwargs={}))
    return model, env, calibration['mean_scale'] + [.2, .2, .2]


class Episodes(PhysicalEpisodes):
    def __init__(self):
        super().__init__()
        self.started = time.monotonic()
        self.saturation, self.firmness, self.samples = np.zeros(7), np.zeros(3), 0
        self.reference = [json.loads(line) for line in (REFERENCE/'episodes.jsonl').read_text().splitlines()]

    def _on_step(self):
        result = super()._on_step()
        raw = self.training_env.venv.envs[0].unwrapped
        if raw.plan_available and not any(self.locals['dones']):
            adapter = raw.residual
            force = raw.scene.data.actuator_force[raw.scene.hand_u]
            self.saturation += np.isclose(force, adapter.force_lower, atol=1e-6) | np.isclose(force, adapter.force_upper, atol=1e-6)
            self.firmness += adapter.stiffness_scales(raw.previous_action)
            self.samples += 1
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                index = len(self.rows)-1
                if index < len(self.reference):
                    assert info['case'] == self.reference[index]['case'], 'Seeded scene stream differs'
                shared.append_record(OUT/'episode_metrics.jsonl', dict(step=self.num_timesteps,
                    case=info['case'], success=info['success'], ablation_metrics=info.get('ablation_metrics')))
        return result

    def _on_rollout_end(self):
        recent = self.rows[-100:]
        elapsed = time.monotonic()-self.started
        by_type = {}
        for row in self.rows:
            item = by_type.setdefault(row['case']['object_type'], dict(episodes=0, successes=0))
            item['episodes'] += 1
            item['successes'] += int(row['success'])
        counts = Counter(row.get('terminal_failure_reason') or ('success' if row['success'] else row['status']) for row in self.rows)
        write_json(OUT/'progress.json', dict(step=self.num_timesteps, episodes=len(self.rows),
            successes=sum(row['success'] for row in self.rows),
            last100_successes=sum(row['success'] for row in recent), last100_episodes=len(recent),
            by_type=by_type, outcomes=dict(counts), elapsed_seconds=elapsed,
            eta_seconds=elapsed*(STEPS-self.num_timesteps)/self.num_timesteps))
        shared.append_record(OUT/'control_metrics.jsonl', dict(step=self.num_timesteps,
            samples=self.samples, endpoint_force_saturation=(self.saturation/max(1,self.samples)).tolist(),
            mean_firmness=(self.firmness/max(1,self.samples)).tolist()))
        self.saturation[:], self.firmness[:], self.samples = 0., 0., 0


def context():
    stack = ExitStack()
    for name, value in dict(OUT=OUT, STEPS=STEPS, GENERATOR=GENERATOR, TEACHER=TEACHER).items():
        stack.enter_context(patch.object(shared, name, value))
    return stack


def prepare():
    from .warmup import fit
    from controller.demonstration.pipeline import prepare_demonstration
    check_production()
    OUT.mkdir(parents=True, exist_ok=False)
    setup, generator = inputs()
    write_json(OUT/'configuration.json', setup['config'])
    manifest = dict(status='preparing', initial_ppo_steps=0, fresh_ppo=True,
        resolved_environment=setup['environment'], resolved_controller=setup['controller'],
        generator=str(GENERATOR), teacher_data=str(TEACHER), generator_frozen=True,
        reference=str(REFERENCE), requested_timesteps=STEPS, action_count=17,
        minimum_stiffness_fraction=.25, initial_stiffness_fraction=.5,
        reward_changed=False, native_limits_changed=False,
        learning_sequence='Baseline warm-up of one actor, then joint PPO; no protected force branch',
        evaluation_scenes=100)
    write_json(OUT/'manifest.json', manifest)
    factory = factory_for(setup, generator)
    model, env, target_noise = build(factory, setup['config'])
    try:
        episodes = torch.load(TEACHER, weights_only=True, map_location='cpu')
        scene = Scene(setup['environment'], episodes[0]['case'])
        demo = prepare_demonstration(setup['controller'])
        grasp = demo.events['grasp']
        closed = grasp['start_seconds']+2*(grasp['end_seconds']-grasp['start_seconds'])
        progress = (closed-demo.times[0])/np.ptp(demo.times)
        report, warm_probe = fit(model, episodes, scene, seed=setup['config']['seed'],
            holding_progress_min=float(progress), return_probe=True)
        calibration = read('assets/models/learned_force_grasp/calibration.json')
        old_effort_std = np.asarray(calibration['mean_scale'][7:])*calibration['force_noise_gain']
        position_std = old_effort_std*np.asarray(report['conversion']['position_std_per_old_effort_std'])
        report['exploration'] = dict(position_std=position_std.tolist(),
            reference_effort_std=old_effort_std.tolist(),
            rule='Match training-teacher RMS native torque sensitivity at initial half stiffness')
        write_json(OUT/'warmup.json', report)
        target_noise[7:14] = report['exploration']['position_std']
        noise = calibrate_noise(model.policy, warm_probe, target_noise)
        # A fresh diagnostic reset is isolated from the training environment/RNG.
        with isolated_randomness():
            raw = factory()
            try:
                obs, _ = raw.reset(seed=43)
                probe, _ = model.policy.obs_to_tensor(obs)
                assert model.observation_space.contains(obs)
                model.policy.reset_noise(1)
                action, _, logp = model.policy(probe)
                _, checked, _ = model.policy.evaluate_actions(probe, action)
                torch.testing.assert_close(logp, checked)
            finally:
                raw.close()
        assert model.num_timesteps == 0 and not model.policy.optimizer.state
        model.grasp_generator = generator
        model.set_logger(configure(str(OUT), ['csv']))
        with context():
            shared.save(model, env, 'initial')
        loaded, norm = load_agent(OUT/'checkpoints/initial', factory)
        try:
            with torch.no_grad():
                before = model.policy.get_distribution(probe).distribution
                after = loaded.policy.get_distribution(probe).distribution
                torch.testing.assert_close(before.mean, after.mean, rtol=0, atol=0)
                torch.testing.assert_close(before.stddev, after.stddev, rtol=0, atol=0)
        finally:
            norm.close()
        write_json(OUT/'contracts.json', dict(log_prob_consistent=True,
            save_reload_exact=True, fresh_optimizer=True, state_features=206, action_count=17,
            noise=noise, production_hashes_checked=check_production()))
        manifest['status'] = 'prepared'
        write_json(OUT/'manifest.json', manifest)
    finally:
        env.close()


def train():
    check_production()
    gate = read(OUT/'physical_contracts.json')
    assert gate['passed'], 'Physical integration checks must pass first'
    setup, generator = inputs()
    factory = factory_for(setup, generator)
    model, env = load_agent(OUT/'checkpoints/initial', factory)
    # load_agent loads LoggedPPO by design; use the saved algorithm explicitly.
    model = ImpedancePPO.load(OUT/'checkpoints/initial/policy.zip', env=env, device='cpu')
    from outputs.level1_frozen_gen100k_20261108.run import FrozenGenerator
    saved = torch.load(GENERATOR, weights_only=True, map_location='cpu')
    model.grasp_learner = FrozenGenerator(saved['settings'], model.seed)
    model.grasp_learner.load(GENERATOR)
    model.grasp_learner.phase = 'ppo'
    model.grasp_generator = generator
    model.set_logger(configure(str(OUT), ['csv']))
    manifest = read(OUT/'manifest.json')
    manifest.update(status='training', started_unix=time.time())
    write_json(OUT/'manifest.json', manifest)
    try:
        with context():
            model.learn(STEPS, callback=Episodes())
        manifest['status'] = 'training_complete'
    except BaseException as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        manifest['actual_timesteps'] = model.num_timesteps
        write_json(OUT/'manifest.json', manifest)
        env.close()
        check_production()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'train'])
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    from outputs.protected_force_20261109.continuous_impedance import run
    getattr(run, arguments.action)()
