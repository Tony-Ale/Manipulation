"""Fresh PPO side trial with post-update checkpoints and real-update evidence."""
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from controller.grasp_network import Generator
from environment.config import write_json
from rl import training
from rl.env import ResidualEnv
from rl.ppo import LoggedPPO
from rl.callbacks import isolated_randomness
from rl.splits import source_hashes
from .action_conditioning import condition_mean

ROOT = Path(__file__).with_name('rescue_learning')
SOURCE = Path(__file__).with_name('acquisition_features50k')
OUT = ROOT/'scratch'


def append_record(path, record):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record)+'\n')


def checkpoint(model, normalizer, name):
    path = OUT/'checkpoints'/name
    path.mkdir(parents=True, exist_ok=False)
    with isolated_randomness():
        model.save(path/'policy.zip')
        normalizer.save(path/'normalization.pkl')
        shutil.copyfile(SOURCE/'checkpoint/grasp_generator.pt', path/'grasp_generator.pt')
        raw = normalizer.venv.envs[0].unwrapped
        torch.save({'torch': torch.get_rng_state(), 'scene_rng': raw.np_random.bit_generator.state,
                    'episodes': raw._episode}, path/'rng.pt')
    write_json(path/'manifest.json', {'status': 'complete', 'kind': 'post_update',
                                    'actual_timesteps': model.num_timesteps})


class AuditedPPO(LoggedPPO):
    def train(self):
        policy = self.policy
        before = {name: value.detach().clone() for name, value in policy.named_parameters()}
        observations = {key: torch.as_tensor(value[::16, 0], device=self.device)
                        for key, value in self.rollout_buffer.observations.items()}
        with torch.no_grad():
            distribution = policy.get_distribution(observations).distribution
            old_mean, old_std = distribution.mean.clone(), distribution.stddev.clone()
        gradients = {}
        audit_batches = self.num_timesteps in (1024, 12288, 25600, 50176, 100352)
        original_get = self.rollout_buffer.get
        active = {}
        minibatches = []

        def batches(batch_size=None):
            for batch in original_get(batch_size):
                with torch.no_grad():
                    logp = policy.get_distribution(batch.observations).log_prob(batch.actions)
                    advantage = batch.advantages
                    if self.normalize_advantage and len(advantage)>1:
                        advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                    record = {
                        'advantage': advantage.cpu().tolist(),
                        'acquired': (batch.observations['state'][:,198]>.5).cpu().tolist(),
                        'logp_change_before': (logp-batch.old_log_prob).cpu().tolist(),
                        'sample_outside_bounds': float((batch.actions.abs()>1).any(1).float().mean()),
                        'optimizer_step': False}
                    active.update(batch=batch, logp=logp, record=record)
                    minibatches.append(record)
                yield batch

        def after_step(optimizer, args, kwargs):
            if audit_batches:
                with torch.no_grad():
                    batch = active['batch']
                    logp = policy.get_distribution(batch.observations).log_prob(batch.actions)
                    active['record'].update(optimizer_step=True,
                        logp_change_update=(logp-active['logp']).cpu().tolist())

        def record_gradients(optimizer, args, kwargs):
            for name, parameter in policy.named_parameters():
                if parameter.grad is not None:
                    branch = name.split('.')[0]
                    gradients[branch] = gradients.get(branch, 0.)+float(parameter.grad.square().sum())

        hook = policy.optimizer.register_step_pre_hook(record_gradients)
        after_hook = policy.optimizer.register_step_post_hook(after_step)
        if audit_batches:
            self.rollout_buffer.get = batches
        try:
            super().train()
        finally:
            hook.remove()
            after_hook.remove()
            self.rollout_buffer.get = original_get
        if audit_batches:
            write_json(OUT/f'minibatches_{self.num_timesteps}.json', minibatches)
        with torch.no_grad():
            new = policy.get_distribution(observations).distribution
            movement = (new.mean-old_mean).abs().mean(0).tolist()
        changes = {}
        for name, value in policy.named_parameters():
            branch = name.split('.')[0]
            changes[branch] = max(changes.get(branch, 0.), float((value.detach()-before[name]).abs().max()))
        append_record(OUT/'updates.jsonl', {
            'step': self.num_timesteps, 'parameter_max_change': changes,
            'gradient_squared_sum': gradients, 'mean_action_change': movement,
            'std_before': old_std.mean(0).tolist(), 'optimizer': self.optimization_stats,
            'metrics': {key: float(value) for key, value in self.logger.name_to_value.items()
                        if key.startswith('train/') and isinstance(value, (int, float, np.number))}})
        if self.num_timesteps in (25600, 50176, 100352):
            checkpoint(self, self.get_env(), f'step_{self.num_timesteps:09d}')


class Ledger(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episodes = []
        self.rollout = []
        self.started = time.monotonic()

    def _on_step(self):
        info = self.locals['infos'][0]
        reward = float(self.locals['rewards'][0])
        terms = info['reward_terms']
        expected = sum(terms.get(key, 0.) for key in
                       ('success', 'shaping', 'collision', 'secure_grasp', 'contact_loss', 'slip'))
        np.testing.assert_allclose(reward, expected, atol=1e-6)
        state = self.locals['obs_tensor']['state'][0].detach().cpu().numpy()
        self.rollout.append({'seed': info['case']['seed'], 'acquired': bool(state[198]>.5),
                             'progress': float(state[102]), 'reward': reward,
                             'done': bool(self.locals['dones'][0]), 'terms': terms})
        if self.locals['dones'][0]:
            row = {key: info.get(key) for key in ('case', 'success', 'plan_available', 'status',
                                                 'metrics', 'collision_seconds', 'acquired')}
            row['step'] = self.num_timesteps
            self.episodes.append(row)
            append_record(OUT/'episodes.jsonl', row)
            recent = self.episodes[-100:]
            successes = sum(r['success'] for r in recent)
            print(f"EPISODE {len(self.episodes)} step={self.num_timesteps} "
                  f"{info['case']['object_type']} success={info['success']} "
                  f"last100={successes}/{len(recent)}", flush=True)
        return True

    def _on_rollout_end(self):
        buffer = self.model.rollout_buffer
        advantage = np.zeros_like(buffer.advantages)
        carry = np.zeros(buffer.n_envs)
        last_values = self.locals['values'].detach().cpu().numpy().flatten()
        for index in reversed(range(buffer.buffer_size)):
            live = 1.-(self.locals['dones'] if index == buffer.buffer_size-1 else buffer.episode_starts[index+1])
            value = last_values if index == buffer.buffer_size-1 else buffer.values[index+1]
            delta = buffer.rewards[index]+self.model.gamma*live*value-buffer.values[index]
            carry = delta+self.model.gamma*self.model.gae_lambda*live*carry
            advantage[index] = carry
        np.testing.assert_allclose(advantage, buffer.advantages, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(advantage+buffer.values, buffer.returns, atol=1e-5, rtol=1e-5)
        for index, row in enumerate(self.rollout):
            row.update(advantage=float(buffer.advantages[index, 0]),
                       value=float(buffer.values[index, 0]), return_=float(buffer.returns[index, 0]))
        # Persist selected complete rollouts for local credit review, all contracts.
        if self.num_timesteps in (1024, 12288, 25600, 50176, 100352):
            write_json(OUT/f'credit_{self.num_timesteps}.json', self.rollout)
        append_record(OUT/'contracts.jsonl', {'step': self.num_timesteps, 'reward': True,
                                             'gae': True, 'returns': True})
        self.rollout.clear()
        elapsed = time.monotonic()-self.started
        print(f"ROLLOUT {self.num_timesteps} elapsed={elapsed/60:.1f}min "
              f"ETA={(self.model._total_timesteps-self.num_timesteps)*elapsed/self.num_timesteps/60:.1f}min", flush=True)


def main():
    torch.set_num_threads(1)
    study = json.loads((ROOT/'study.json').read_text())
    settings = json.loads((ROOT/'scratch_plan.json').read_text())
    assert settings['diagnostic_rescue_complete']
    assert source_hashes() == study['production_hashes'], 'Production changed since study split'
    OUT.mkdir(exist_ok=False)
    config = json.loads((SOURCE/'configuration.json').read_text())
    config.update(seed=settings['seed'], total_timesteps=100352)
    config['ppo']['learning_rate'] = settings['learning_rate']
    config['force_learning']['learn_acquisition'] = True
    write_json(OUT/'configuration.json', config)
    saved = torch.load(SOURCE/'checkpoint/grasp_generator.pt', map_location='cpu', weights_only=True)
    generator = Generator(saved['config']).eval()
    generator.load_state_dict(saved['state'])
    generator.requires_grad_(False)
    factory = lambda: ResidualEnv(study['environment'], study['controller'], config, grasp_network=generator)
    model = normalizer = None
    manifest = {'status': 'preparing', 'fresh_ppo': True, 'supervised_ppo_initialization': False,
                'generator': str(SOURCE/'checkpoint/grasp_generator.pt'), 'generator_frozen': True,
                'resolved_environment': study['environment'], 'resolved_controller': study['controller'],
                'settings': settings}
    try:
        with patch.object(training, 'LoggedPPO', AuditedPPO):
            model, normalizer = training.build_agent(factory, config)
        assert not model.policy.optimizer.state and model.num_timesteps == 0
        assert model.policy.learning_stage == 'joint'
        assert all(p.requires_grad for p in model.policy.parameters())
        if settings['condition_mean']:
            condition_mean(model.policy)
        model.grasp_generator = generator
        model.set_logger(configure(str(OUT), ['csv']))
        manifest['status'] = 'running'
        write_json(OUT/'manifest.json', manifest)
        checkpoint(model, normalizer, 'initial')
        model.learn(100352, callback=Ledger())
        assert all(torch.equal(value, saved['state'][name]) for name, value in generator.state_dict().items())
        manifest.update(status='complete', actual_timesteps=model.num_timesteps)
    except BaseException as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(OUT/'manifest.json', manifest)
        if normalizer is not None:
            normalizer.close()


if __name__ == '__main__':
    main()
