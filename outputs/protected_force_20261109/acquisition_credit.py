"""Private two-value PPO experiment; native actions and task rewards unchanged.

Component critics are motivated by GCR-PPO (arXiv:2509.14816). This is a
smaller adaptation, without its gradient projection or priority machinery.
"""
from collections import namedtuple
import numpy as np
import torch
from stable_baselines3.common.buffers import DictRolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.utils import obs_as_tensor, explained_variance
from rl.reward import grasp_components
from .terminal_failure50k import TerminalEnv
from .merged_native92 import Native92Policy
from . import merged50k as shared


class AcquisitionEnv(TerminalEnv):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.local_active = bool(self.plan_available)
        self.local_potential = self.quality() if self.local_active else 0.
        self.lift_quality = 1.
        self.lift_seen = False
        self.local_outcome = None
        return result

    def quality(self):
        parts = grasp_components(self.grasp_feedback, self.environment_config['evaluation'])
        return (parts['pose'] + parts['contacts'] + parts['security']) / 3.

    def step(self, action):
        active, previous = self.local_active, self.local_potential
        obs, reward, terminated, truncated, info = super().step(action)
        local_reward = 0.
        boundary = False
        if active:
            quality = self.quality()
            lift = self.controller.plan.demonstration.events['lift_off']
            if self.source_time >= lift['start_seconds']:
                parts = grasp_components(self.grasp_feedback, self.environment_config['evaluation'])
                # The worst observed airborne quality rewards retention, not a
                # fleeting contact. Before pickup, no successful lift is assumed.
                pose = self.scene.pose('carton')
                bottom = float(np.min(self.scene.geometry.vertices @ pose[2, :3])+pose[2, 3])
                airborne = bottom > self.holding_failure.support_height+self.holding_failure.tolerance
                loaded = bool(np.any(self.grasp_feedback['inner_load'] > 0.))
                self.lift_seen |= bool(airborne and loaded)
                if self.lift_seen:
                    retained = float(airborne and self.grasp_feedback['pads_valid']) * parts['security']
                    self.lift_quality = min(self.lift_quality, retained)
            lift_complete = bool(self.source_time >= lift['end_seconds'] and not (terminated or truncated))
            boundary = bool(terminated or truncated or lift_complete)
            local_reward = self.rl_config['ppo']['gamma'] * (0. if boundary else quality) - previous
            # A bounded dense quality budget distinguishes imperfect pickups;
            # potential shaping alone telescopes away when every lift fails.
            duration = lift['end_seconds']-self.controller.plan.demonstration.times[0]
            local_reward += quality*self.executed_control_steps*self.dt/duration
            if boundary:
                score = self.lift_quality if lift_complete and self.lift_seen else 0.
                local_reward += score
                self.local_outcome = float(score)
                self.local_active = False
            self.local_potential = quality
        info['acquisition_credit'] = dict(active=active, boundary=boundary, reward=local_reward)
        if terminated or truncated:
            info['acquisition_score'] = self.local_outcome
        return obs, reward, terminated, truncated, info


class AcquisitionPolicy(Native92Policy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Copying avoids consuming RNG or changing the original initialization.
        from copy import deepcopy
        self.acquisition_value = deepcopy(self.value_net)
        torch.nn.init.zeros_(self.acquisition_value.weight)
        torch.nn.init.zeros_(self.acquisition_value.bias)
        self.set_learning_stage(self.learning_stage)

    def local_value(self, observation):
        features = self.extract_features(observation)
        return self.acquisition_value(self.mlp_extractor.forward_critic(features)).flatten()


def local_gae(rewards, values, active, boundary, last_value, gamma, lam):
    """No bootstrap across pickup completion, failure, or episode reset."""
    advantages = np.zeros_like(rewards)
    carry = np.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        following = last_value if t == len(rewards)-1 else values[t+1]
        continuation = active[t] & ~boundary[t]
        delta = rewards[t] + gamma * following * continuation - values[t]
        carry = (delta + gamma * lam * continuation * carry) * active[t]
        advantages[t] = carry
    return advantages, (advantages + values) * active


Batch = namedtuple('Batch', 'observations actions old_values old_log_prob advantages returns local_advantages local_returns active')


class AcquisitionBuffer(DictRolloutBuffer):
    def reset(self):
        super().reset()
        shape = (self.buffer_size, self.n_envs)
        self.local_rewards = np.zeros(shape, np.float32)
        self.local_values = np.zeros(shape, np.float32)
        self.local_active = np.zeros(shape, bool)
        self.local_boundary = np.zeros(shape, bool)

    def _get_samples(self, batch_inds, env=None):
        normal = super()._get_samples(batch_inds, env)
        extra = [self.to_torch(self.swap_and_flatten(x)[batch_inds].flatten())
                 for x in (self.local_advantages, self.local_returns, self.local_active)]
        return Batch(*normal, *extra)


class AcquisitionTrace(BaseCallback):
    def _on_step(self):
        buffer = self.model.rollout_buffer
        with torch.no_grad():
            value = self.model.policy.local_value(obs_as_tensor(self.model._last_obs, self.model.device))
        buffer.local_values[buffer.pos] = value.cpu().numpy()
        for i, info in enumerate(self.locals['infos']):
            credit = info['acquisition_credit']
            buffer.local_rewards[buffer.pos, i] = credit['reward']
            buffer.local_active[buffer.pos, i] = credit['active']
            buffer.local_boundary[buffer.pos, i] = credit['boundary']
            if self.locals['dones'][i]:
                record = dict(
                    step=self.num_timesteps, case=info['case'], success=info['success'],
                    reason=info.get('terminal_failure_reason'))
                if 'grasp_hold_return' in info:
                    record.update(grasp_hold_return=info['grasp_hold_return'],
                        local_boundary=info['grasp_hold']['boundary_reason'])
                else:
                    record['acquisition_score'] = info.get('acquisition_score')
                shared.append_record(shared.OUT/'acquisition_episodes.jsonl', record)
        return True

    def _on_rollout_end(self):
        buffer = self.model.rollout_buffer
        with torch.no_grad():
            last = self.model.policy.local_value(obs_as_tensor(self.model._last_obs, self.model.device)).cpu().numpy()
        buffer.local_advantages, buffer.local_returns = local_gae(
            buffer.local_rewards, buffer.local_values, buffer.local_active,
            buffer.local_boundary, last, self.model.gamma, self.model.gae_lambda)


class AcquisitionPPO(shared.MergedPPO):
    """SB3 clipped PPO with an additional masked acquisition surrogate/value."""
    auxiliary_weight = 1.  # Equal standardized objectives; experimental, not a physical constant.

    def __init__(self, *args, **kwargs):
        kwargs['rollout_buffer_class'] = AcquisitionBuffer
        super().__init__(*args, **kwargs)

    def learn(self, *args, callback=None, **kwargs):
        callbacks = [AcquisitionTrace()] + ([] if callback is None else [callback])
        return super().learn(*args, callback=CallbackList(callbacks), **kwargs)

    def train(self):
        # The order, KL gate, clipping, entropy and task advantage normalization
        # follow installed SB3 PPO.train; only the two local terms are additional.
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            raise ValueError('This side experiment requires the reference unclipped value loss')
        metrics = {k: [] for k in ('approx_kl', 'clip_fraction', 'value_loss', 'local_value_loss',
                                   'policy_gradient_loss', 'local_policy_loss', 'entropy_loss')}
        actual, stopped = 0, False
        for epoch in range(self.n_epochs):
            for batch in self.rollout_buffer.get(self.batch_size):
                values, logp, entropy = self.policy.evaluate_actions(batch.observations, batch.actions)
                local_values = self.policy.local_value(batch.observations)
                advantage = batch.advantages
                if self.normalize_advantage and len(advantage) > 1:
                    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                mask = batch.active
                local = batch.local_advantages[mask]
                if len(local) > 1:
                    local = (local-local.mean())/(local.std()+1e-8)
                ratio = (logp-batch.old_log_prob).exp()
                bounded = ratio.clamp(1-clip, 1+clip)
                actor = -torch.minimum(advantage*ratio, advantage*bounded).mean()
                local_actor = (-torch.minimum(local*ratio[mask], local*bounded[mask]).mean()
                               if mask.any() else logp.sum()*0.)
                critic = torch.nn.functional.mse_loss(values.flatten(), batch.returns)
                local_critic = (torch.nn.functional.mse_loss(local_values[mask], batch.local_returns[mask])
                                if mask.any() else local_values.sum()*0.)
                entropy_loss = -entropy.mean() if entropy is not None else logp.mean()
                loss = actor + self.auxiliary_weight*local_actor + self.ent_coef*entropy_loss + self.vf_coef*(critic+self.auxiliary_weight*local_critic)
                with torch.no_grad():
                    logratio = logp-batch.old_log_prob
                    kl = ((logratio.exp()-1)-logratio).mean().item()
                for key, value in dict(approx_kl=kl, clip_fraction=((ratio-1).abs()>clip).float().mean().item(),
                        value_loss=critic.item(), local_value_loss=local_critic.item(), policy_gradient_loss=actor.item(),
                        local_policy_loss=local_actor.item(), entropy_loss=entropy_loss.item()).items():
                    metrics[key].append(value)
                if self.target_kl is not None and kl > 1.5*self.target_kl:
                    stopped = True
                    break
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                actual += 1
            self._n_updates += 1
            if stopped:
                break
        planned = self.n_epochs * int(np.ceil(self.n_steps*self.n_envs/self.batch_size))
        previous = self.optimization_stats or {}
        total_actual = previous.get('total_actual', 0)+actual
        total_planned = previous.get('total_planned', 0)+planned
        self.optimization_stats = dict(actual=actual, planned=planned, early_stopped=stopped,
            total_actual=total_actual, total_planned=total_planned, updates=previous.get('updates', 0)+1,
            skipped_percent=100*(total_planned-total_actual)/total_planned)
        for key, values in metrics.items():
            self.logger.record('train/'+key, float(np.mean(values)))
        self.logger.record('train/explained_variance', explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()))
        self.logger.record('train/std', self.policy.log_std.exp().mean().item())
        shared.append_record(shared.OUT/'updates.jsonl', dict(step=self.num_timesteps,
            optimization=self.optimization_stats, metrics={k:float(v) for k,v in self.logger.name_to_value.items()
            if isinstance(v, (int,float,np.number))}))
        if self.num_timesteps in (25600, shared.STEPS):
            shared.save(self, self.get_env(), f'step_{self.num_timesteps:09d}')
