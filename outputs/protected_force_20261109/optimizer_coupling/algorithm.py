"""Private PPO experiment: task actor and primary critic clipped independently.

The shared encoder still receives both contributions, and Adam keeps ordinary
combined moments. This removes critic domination of the actor's clipping scale;
it does not guarantee actor descent or separate the shared representation.
"""
from math import ceil

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.utils import explained_variance

from outputs.protected_force_20261109 import merged50k as shared


def split_step(policy, actor_loss, critic_loss, max_grad_norm):
    """Clip each loss contribution before summing shared gradients; one Adam step.

    Actor loss includes entropy; critic loss already includes vf_coef. There is
    no second global clip: it would reintroduce the coupling being tested.
    """
    parameters = [p for p in policy.parameters() if p.requires_grad]
    actor = torch.autograd.grad(actor_loss, parameters, retain_graph=True, allow_unused=True)
    critic = torch.autograd.grad(critic_loss, parameters, allow_unused=True)
    contributions, metrics = [], {}
    for name, gradients in (('actor', actor), ('critic', critic)):
        norm = torch.nn.utils.get_total_norm(
            [g for g in gradients if g is not None], error_if_nonfinite=True)
        scale = (max_grad_norm/(norm+1e-6)).clamp(max=1.)
        contributions.append([None if g is None else g*scale for g in gradients])
        metrics[name+'_grad_norm'] = float(norm)
        metrics[name+'_clip_scale'] = float(scale)
    policy.optimizer.zero_grad(set_to_none=True)
    for parameter, actor_gradient, critic_gradient in zip(parameters, *contributions):
        parameter.grad = (critic_gradient if actor_gradient is None else actor_gradient
                          if critic_gradient is None else actor_gradient+critic_gradient)
    policy.optimizer.step()
    return metrics


class SplitLossPPO(shared.MergedPPO):
    """Ordinary SB3 rollout/GAE, one task surrogate and one primary value loss."""

    def train(self):
        # SB3 has no hook between its separate loss construction and global clip.
        # Keep its train order here; collection, GAE, serialization and callbacks
        # remain inherited. This experiment has no scheduled network freeze.
        if getattr(self, 'force_training_steps', None) is not None:
            raise ValueError('SplitLossPPO requires the joint-learning experiment')
        if hasattr(self.policy, 'acquisition_value'):
            raise ValueError('Use Native92Policy without the auxiliary critic')
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        clip_vf = None if self.clip_range_vf is None else self.clip_range_vf(self._current_progress_remaining)
        metrics, gradients = {}, {}
        actual, stopped = 0, False
        for epoch in range(self.n_epochs):
            epoch_kls = []
            for batch in self.rollout_buffer.get(self.batch_size):
                actions = batch.actions.long().flatten() if isinstance(self.action_space, spaces.Discrete) else batch.actions
                values, logp, entropy = self.policy.evaluate_actions(batch.observations, actions)
                values = values.flatten()
                advantage = batch.advantages
                if self.normalize_advantage and len(advantage) > 1:
                    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                ratio = (logp-batch.old_log_prob).exp()
                actor = -torch.minimum(advantage*ratio, advantage*ratio.clamp(1-clip, 1+clip)).mean()
                predicted = values if clip_vf is None else batch.old_values+(values-batch.old_values).clamp(-clip_vf, clip_vf)
                critic = torch.nn.functional.mse_loss(predicted, batch.returns)
                entropy_loss = logp.mean() if entropy is None else -entropy.mean()
                actor_loss, critic_loss = actor+self.ent_coef*entropy_loss, self.vf_coef*critic
                with torch.no_grad():
                    logratio = logp-batch.old_log_prob
                    kl = float(((logratio.exp()-1)-logratio).mean())
                epoch_kls.append(kl)
                for key, value in dict(policy_gradient_loss=actor.item(), value_loss=critic.item(),
                        entropy_loss=entropy_loss.item(), clip_fraction=float(((ratio-1).abs()>clip).float().mean())).items():
                    metrics.setdefault(key, []).append(value)
                if self.target_kl is not None and kl > 1.5*self.target_kl:
                    stopped = True
                    if self.verbose >= 1:
                        print(f'Early stopping at step {epoch} due to reaching max kl: {kl:.2f}')
                    break
                for key, value in split_step(self.policy, actor_loss, critic_loss, self.max_grad_norm).items():
                    gradients.setdefault(key, []).append(value)
                actual += 1
            self._n_updates += 1
            if stopped:
                break
        planned = self.n_epochs*ceil(self.rollout_buffer.buffer_size*self.rollout_buffer.n_envs/self.batch_size)
        previous = getattr(self, 'optimization_stats', None) or {}
        total_actual, total_planned = previous.get('total_actual', 0)+actual, previous.get('total_planned', 0)+planned
        updates, stops = previous.get('updates', 0)+1, previous.get('early_stops', 0)+int(stopped)
        self.optimization_stats = dict(actual=actual, planned=planned, early_stopped=stopped,
            total_actual=total_actual, total_planned=total_planned, updates=updates, early_stops=stops,
            early_stop_percent=100*stops/updates, skipped_percent=100*(total_planned-total_actual)/total_planned)
        for key, values in metrics.items():
            self.logger.record('train/'+key, float(np.mean(values)))
        for key, values in gradients.items():
            self.logger.record('train/'+key, float(np.mean(values)))
        self.logger.record('train/approx_kl', float(np.mean(epoch_kls)))
        self.logger.record('train/loss', float((actor_loss+critic_loss).detach()))
        self.logger.record('train/explained_variance', explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()))
        if hasattr(self.policy, 'log_std'):
            self.logger.record('train/std', self.policy.log_std.exp().mean().item())
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
        self.logger.record('train/clip_range', clip)
        if clip_vf is not None:
            self.logger.record('train/clip_range_vf', clip_vf)
        for name, value in dict(optimizer_steps=actual, planned_optimizer_steps=planned,
                kl_early_stopped=int(stopped), kl_early_stop_percent=100*stops/updates,
                skipped_optimizer_steps_percent=self.optimization_stats['skipped_percent']).items():
            self.logger.record('train/'+name, value)
        self.update_grasp_generator()
        shared.append_record(shared.OUT/'updates.jsonl', dict(step=self.num_timesteps,
            optimization=self.optimization_stats, metrics={k:float(v) for k,v in self.logger.name_to_value.items()
                if isinstance(v, (int, float, np.number))}))
        if self.num_timesteps in (25600, 50176, shared.STEPS):
            shared.save(self, self.get_env(), f'step_{self.num_timesteps:09d}')
