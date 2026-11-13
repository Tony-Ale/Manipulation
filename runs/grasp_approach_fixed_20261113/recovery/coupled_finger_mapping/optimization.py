"""PPO over fresh completed proposal decisions, with explicit per-decision credit."""
from copy import deepcopy
from math import ceil

import numpy as np
import torch


class ProposalOptimizer:
    def __init__(self, head, settings=None, seed=43):
        self.head = head
        self.settings = dict(learning_rate=1e-4, n_epochs=2, batch_size=16,
            clip_range=.2, vf_coef=.5, ent_coef=0., max_grad_norm=.5,
            target_kl=.2, normalize_advantage=True)
        self.settings.update(settings or {})
        self.optimizer = torch.optim.Adam(head.parameters(), lr=self.settings['learning_rate'])
        self.random = np.random.default_rng(seed)
        self.updates = 0

    def state_dict(self):
        return dict(optimizer=self.optimizer.state_dict(),
                    random=deepcopy(self.random.bit_generator.state), updates=self.updates)

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state['optimizer'])
        self.random.bit_generator.state = deepcopy(state['random'])
        self.updates = int(state['updates'])

    def reset_critic(self):
        parameters = list(self.head.critic.parameters())
        self.head.reset_critic()
        cleared = sum(parameter in self.optimizer.state for parameter in parameters)
        for parameter in parameters:
            self.optimizer.state.pop(parameter, None)
        self.optimizer.zero_grad(set_to_none=True)
        return dict(critic_parameters_reset=len(parameters), optimizer_states_cleared=cleared)

    def update(self, records):
        count = len(records)
        if not count:
            return dict(samples=0, actual=0, planned=0, update=self.updates, decisions=[])
        settings, device = self.settings, next(self.head.parameters()).device
        observations = torch.as_tensor(np.asarray([r['observation'] for r in records]),
                                       device=device, dtype=torch.float32)
        actions = torch.as_tensor(np.asarray([r['action'] for r in records]),
                                  device=device, dtype=torch.float32)
        old_logp = torch.tensor([r['log_prob'] for r in records], device=device, dtype=torch.float32)
        old_values = torch.tensor([r['value'] for r in records], device=device, dtype=torch.float32)
        returns = torch.tensor([r['return'] for r in records], device=device, dtype=torch.float32)
        if observations.ndim != 2 or actions.shape != (count, self.head.action_width):
            raise ValueError('Expected one observation and complete raw action per proposal')
        if not all(torch.isfinite(value).all() for value in
                   (observations, actions, old_logp, old_values, returns)):
            raise ValueError('Proposal records must contain finite observations, actions and returns')
        with torch.no_grad():
            initial_values, initial_logp, _ = self.head.evaluate(observations, actions)
        advantages = returns - old_values
        decisions = [dict(index=index, mode=int(actions[index, 0]), return_value=float(returns[index]),
            old_value=float(old_values[index]), advantage=float(advantages[index]),
            recomputed_value=float(initial_values[index]), old_log_prob=float(old_logp[index]),
            recomputed_log_prob=float(initial_logp[index]), applied_advantages=[])
            for index in range(count)]
        before = {name: parameter.detach().clone() for name, parameter in self.head.named_parameters()}
        metrics = {name: [] for name in ('policy_loss', 'value_loss', 'entropy',
                                        'approx_kl', 'clip_fraction', 'gradient_norm')}
        actual, stopped = 0, False
        planned = settings['n_epochs'] * ceil(count / settings['batch_size'])
        training = self.head.training
        self.head.train(True)
        try:
            for _ in range(settings['n_epochs']):
                order = self.random.permutation(count)
                for start in range(0, count, settings['batch_size']):
                    indices = torch.as_tensor(order[start:start + settings['batch_size']], device=device)
                    values, logp, entropy = self.head.evaluate(observations[indices], actions[indices])
                    advantage = advantages[indices]
                    if settings['normalize_advantage'] and len(indices) > 1:
                        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                    logratio = logp - old_logp[indices]
                    ratio = logratio.exp()
                    actor = -torch.minimum(advantage * ratio,
                        advantage * ratio.clamp(1 - settings['clip_range'], 1 + settings['clip_range'])).mean()
                    critic = torch.nn.functional.mse_loss(values, returns[indices])
                    loss = actor + settings['vf_coef'] * critic - settings['ent_coef'] * entropy.mean()
                    with torch.no_grad():
                        kl = float((ratio - 1 - logratio).mean())
                    for name, value in dict(policy_loss=actor, value_loss=critic,
                            entropy=entropy.mean(), approx_kl=kl,
                            clip_fraction=((ratio - 1).abs() > settings['clip_range']).float().mean()).items():
                        metrics[name].append(float(value.detach()) if isinstance(value, torch.Tensor) else value)
                    if settings['target_kl'] is not None and kl > 1.5 * settings['target_kl']:
                        stopped = True
                        break
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite proposal PPO loss')
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(self.head.parameters(),
                        settings['max_grad_norm'], error_if_nonfinite=True)
                    metrics['gradient_norm'].append(float(norm))
                    self.optimizer.step()
                    actual += 1
                    for index, applied in zip(indices.tolist(), advantage.detach().tolist()):
                        decisions[index]['applied_advantages'].append(applied)
                if stopped:
                    break
        finally:
            self.head.train(training)
            self.optimizer.zero_grad(set_to_none=True)
        changes = {name: float((parameter.detach() - before[name]).square().sum())
                   for name, parameter in self.head.named_parameters()}
        self.updates += 1
        records.clear()
        return dict(samples=count, actual=actual, planned=planned, skipped=planned - actual,
            early_stopped=stopped, update=self.updates, parameter_delta_l2=sum(changes.values())**.5,
            actor_parameter_delta_l2=sum(value for name, value in changes.items()
                if name.startswith(('actor.', 'mean.', 'mode_residual.')))**.5,
            critic_parameter_delta_l2=sum(value for name, value in changes.items()
                if name.startswith('critic.'))**.5,
            std_parameter_delta_l2=changes['log_std']**.5, decisions=decisions,
            **{name: float(np.mean(values)) if values else None for name, values in metrics.items()})
