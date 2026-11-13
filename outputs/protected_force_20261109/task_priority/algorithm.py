"""Side experiment: task-priority auxiliary Adam displacement; rewards unchanged.

Asymmetric projection follows the priority idea in GCR-PPO (arXiv:2509.14816),
applied here AFTER Adam to its auxiliary-induced displacement. Relative to a
same-state task-actor-only Adam step, the auxiliary cannot oppose the full-task
or holding-task first-order direction. Both critics remain in that reference.
Combined Adam moments are retained: this does not promise historical task-only
momentum, total-step descent, or physical success. Native control is unchanged.
"""
import numpy as np
import torch
from stable_baselines3.common.utils import explained_variance

from outputs.protected_force_20261109.acquisition_credit import AcquisitionPPO
from outputs.protected_force_20261109 import merged50k as shared


def project_halfspaces(auxiliary, directions):
    """Nearest auxiliary vector with nonnegative dot against up to two tasks."""
    if len(directions) > 2:
        raise ValueError('This experiment has exactly two task directions')
    if not all(torch.isfinite(value).all() for value in (auxiliary, *directions)):
        raise FloatingPointError('Non-finite actor gradient')
    a = auxiliary.detach().double()
    normals = [g.detach().double() for g in directions if torch.count_nonzero(g)]
    if not normals:
        return auxiliary
    normals = torch.stack([g / g.norm() for g in normals])
    products = normals @ a
    if bool((products >= 0).all()):
        return auxiliary
    # Enumerate the active sets of this tiny convex projection. Sequential
    # projections alone can reintroduce the first conflict when fixing the second.
    tolerance = 64 * torch.finfo(torch.float64).eps * max(float(a.norm()), 1.)
    candidates = [torch.zeros_like(a)]  # Always feasible, including opposing tasks.
    for normal, product in zip(normals, products):
        candidate = a - product * normal
        if bool((normals @ candidate >= -tolerance).all()):
            candidates.append(candidate)
    if len(normals) == 2:
        gram = normals @ normals.T
        candidate = a - normals.T @ (torch.linalg.pinv(gram, rtol=1e-12) @ products)
        if bool((normals @ candidate >= -tolerance).all()):
            candidates.append(candidate)
    best = min(candidates, key=lambda value: float((value-a).square().sum()))
    result = best.to(auxiliary.dtype)
    cast_tolerance = 8 * torch.finfo(auxiliary.dtype).eps * max(float(a.norm()), 1.)
    if not bool((normals @ result.double() >= -cast_tolerance).all()):
        raise ArithmeticError('Auxiliary projection failed its feasibility check')
    return result


def _blocks(named):
    """Existing control readouts and shared modules, not object/scene rules."""
    blocks = {}
    for index, (name, _) in enumerate(named):
        if name in ('action_net.weight', 'action_net.bias'):
            blocks.setdefault('arm', []).append((index, slice(0, 7)))
            blocks.setdefault('holding', []).append((index, slice(7, None)))
            continue
        group = next((key for prefix, key in (
            ('arm_delta.', 'arm'), ('position_head.', 'acquisition'),
            ('release_delta.', 'release'), ('task_net.', 'shared_task'),
            ('mlp_extractor.policy_net.', 'shared_policy'),
            ('features_extractor.', 'geometry')) if name.startswith(prefix)), None)
        if name in ('log_std', 'force_log_noise_adjustment'):
            group = 'noise'
        if group is not None:
            blocks.setdefault(group, []).append((index, slice(None)))
    return blocks


def project_auxiliary(named, task_grads, local_grads, holding_grads):
    """Project a gradient-signed auxiliary vector; untouched entries stay None."""
    corrections = [None] * len(named)
    metrics = {}
    blocks = _blocks(named)
    covered = {i for entries in blocks.values() for i, _ in entries}
    for index, gradient in enumerate(local_grads):
        if (index not in covered and gradient is not None and torch.count_nonzero(gradient)
                and (task_grads[index] is not None or holding_grads[index] is not None)):
            raise ValueError('Unclassified auxiliary actor parameter: '+named[index][0])
    for group, entries in blocks.items():
        def flatten(gradients):
            return torch.cat([(torch.zeros_like(named[i][1][part]) if gradients[i] is None
                               else gradients[i][part]).reshape(-1) for i, part in entries])
        task, local, holding = map(flatten, (task_grads, local_grads, holding_grads))
        projected = project_halfspaces(local, [task, holding])
        changed = not torch.equal(projected, local)
        metrics[group+'_projected'] = float(changed)
        metrics[group+'_task_dot_before'] = float(torch.dot(task, local))
        metrics[group+'_task_dot_after'] = float(torch.dot(task, projected))
        metrics[group+'_holding_dot_before'] = float(torch.dot(holding, local))
        metrics[group+'_holding_dot_after'] = float(torch.dot(holding, projected))
        if not changed:
            continue
        delta, offset = projected-local, 0
        for index, part in entries:
            shape = named[index][1][part].shape
            count = named[index][1][part].numel()
            segment = delta[offset:offset+count].reshape(shape)
            offset += count
            if not torch.count_nonzero(segment):
                continue
            if corrections[index] is None:
                corrections[index] = torch.zeros_like(named[index][1])
            corrections[index][part] += segment
    return corrections, metrics


def losses(policy, batch, *, clip, normalize_advantage, vf_coef, ent_coef, auxiliary_weight):
    """Same objectives and denominators as AcquisitionPPO, plus holding split."""
    values, logp, entropy = policy.evaluate_actions(batch.observations, batch.actions)
    local_values = policy.local_value(batch.observations)
    advantage = batch.advantages
    if normalize_advantage and len(advantage) > 1:
        advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
    mask = batch.active
    local = batch.local_advantages[mask]
    if len(local) > 1:
        local = (local-local.mean())/(local.std()+1e-8)
    ratio = (logp-batch.old_log_prob).exp()
    bounded = ratio.clamp(1-clip, 1+clip)
    surrogate = torch.minimum(advantage*ratio, advantage*bounded)
    actor = -surrogate.mean()
    holding = (batch.observations['state'][:,198] > .5) & (
        batch.observations['state'][:,102] < policy.release_progress)
    holding_actor = -(surrogate*holding).mean()
    local_actor = (-torch.minimum(local*ratio[mask], local*bounded[mask]).mean()
                   if mask.any() else logp.sum()*0.)
    critic = torch.nn.functional.mse_loss(values.flatten(), batch.returns)
    local_critic = (torch.nn.functional.mse_loss(local_values[mask], batch.local_returns[mask])
                    if mask.any() else local_values.sum()*0.)
    entropy_loss = -entropy.mean() if entropy is not None else logp.mean()
    total = actor + auxiliary_weight*local_actor + ent_coef*entropy_loss + vf_coef*(critic+auxiliary_weight*local_critic)
    with torch.no_grad():
        logratio = logp-batch.old_log_prob
        metrics = dict(approx_kl=float(((logratio.exp()-1)-logratio).mean()),
            clip_fraction=float(((ratio-1).abs()>clip).float().mean()),
            value_loss=float(critic), local_value_loss=float(local_critic),
            policy_gradient_loss=float(actor), local_policy_loss=float(local_actor),
            entropy_loss=float(entropy_loss))
    return total, actor, auxiliary_weight*local_actor, holding_actor, metrics


@torch.no_grad()
def adam_preview(optimizer, named, gradients, max_grad_norm):
    """Predict the configured CPU Adam step without altering params or moments."""
    if not isinstance(optimizer, torch.optim.Adam):
        raise TypeError('Task-priority comparison requires Adam')
    usable = [g for g in gradients if g is not None]
    norm = torch.nn.utils.get_total_norm(usable, error_if_nonfinite=True)
    scale = (max_grad_norm/(norm+1e-6)).clamp(max=1.)
    groups = {id(p): group for group in optimizer.param_groups for p in group['params']}
    result = []
    for (_, parameter), gradient in zip(named, gradients):
        if gradient is None:
            result.append(parameter.detach().clone())
            continue
        group = groups[id(parameter)]
        if group['weight_decay'] or any(group.get(key) for key in
                ('amsgrad', 'maximize', 'capturable', 'differentiable', 'fused')):
            raise ValueError('Unsupported Adam option for the matched preview')
        beta1, beta2 = group['betas']
        state = optimizer.state.get(parameter, {})
        step = float(state.get('step', 0.))+1
        grad = gradient*scale
        mean = state.get('exp_avg', torch.zeros_like(parameter)).clone().lerp_(grad, 1-beta1)
        variance = state.get('exp_avg_sq', torch.zeros_like(parameter)).clone()
        variance.mul_(beta2).addcmul_(grad, grad, value=1-beta2)
        denominator = (variance.sqrt()/((1-beta2**step)**.5)).add_(group['eps'])
        result.append(parameter.detach().clone().addcdiv_(mean, denominator,
            value=-group['lr']/(1-beta1**step)))
    return result


class TaskPriorityPPO(AcquisitionPPO):
    def _priority_step(self, loss, actor, local_actor, holding_actor):
        named = [(name, parameter) for name, parameter in self.policy.named_parameters() if parameter.requires_grad]
        parameters = [parameter for _, parameter in named]
        task = torch.autograd.grad(actor, parameters, retain_graph=True, allow_unused=True)
        holding = torch.autograd.grad(holding_actor, parameters, retain_graph=True, allow_unused=True)
        base = torch.autograd.grad(loss-local_actor, parameters, retain_graph=True, allow_unused=True)
        reference = adam_preview(self.policy.optimizer, named, base, self.max_grad_norm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.policy.optimizer.step()
        with torch.no_grad():
            # A displacement has the opposite sign to a loss gradient. Project
            # only Adam's additional movement caused by the auxiliary actor.
            extra = [expected-parameter for expected,parameter in zip(reference, parameters)]
            corrections, metrics = project_auxiliary(named, task, extra, holding)
            for parameter, correction in zip(parameters, corrections):
                if correction is not None:
                    parameter.sub_(correction)
            for group, entries in _blocks(named).items():
                for label, gradients in (('task', task), ('holding', holding)):
                    dot, roundoff = 0., 0.
                    for index, part in entries:
                        gradient = gradients[index]
                        if gradient is None:
                            continue
                        g = gradient[part].double()
                        current, expected = parameters[index][part], reference[index][part]
                        dot += float((g*(expected.double()-current.double())).sum())
                        roundoff += 8*torch.finfo(current.dtype).eps*float((g.abs()*torch.maximum(
                            current.double().abs(), expected.double().abs())).sum())
                    if dot < -roundoff:
                        raise ArithmeticError('Applied displacement violates task priority: '+group)
                    metrics[group+'_'+label+'_applied_dot'] = dot
        return metrics

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            raise ValueError('This comparison requires the reference unclipped value loss')
        metrics, priority = {}, {}
        actual, stopped = 0, False
        for epoch in range(self.n_epochs):
            for batch in self.rollout_buffer.get(self.batch_size):
                loss, actor, local, holding, values = losses(self.policy, batch, clip=clip,
                    normalize_advantage=self.normalize_advantage, vf_coef=self.vf_coef,
                    ent_coef=self.ent_coef, auxiliary_weight=self.auxiliary_weight)
                for key, value in values.items():
                    metrics.setdefault(key, []).append(value)
                if self.target_kl is not None and values['approx_kl'] > 1.5*self.target_kl:
                    stopped = True
                    break
                self.policy.optimizer.zero_grad()
                adjustment = self._priority_step(loss, actor, local, holding)
                for key, value in adjustment.items():
                    priority.setdefault(key, []).append(value)
                actual += 1
            self._n_updates += 1
            if stopped:
                break
        planned = self.n_epochs * int(np.ceil(self.n_steps*self.n_envs/self.batch_size))
        previous = self.optimization_stats or {}
        total_actual = previous.get('total_actual', 0)+actual
        total_planned = previous.get('total_planned', 0)+planned
        self.optimization_stats = dict(actual=actual, planned=planned, early_stopped=stopped,
            total_actual=total_actual, total_planned=total_planned,
            updates=previous.get('updates', 0)+1, skipped_percent=100*(total_planned-total_actual)/total_planned)
        for key, values in metrics.items():
            self.logger.record('train/'+key, float(np.mean(values)))
        for key, values in priority.items():
            self.logger.record('task_priority/'+key, float(np.mean(values)))
        self.logger.record('train/explained_variance', explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()))
        self.logger.record('train/std', self.policy.log_std.exp().mean().item())
        shared.append_record(shared.OUT/'updates.jsonl', dict(step=self.num_timesteps,
            optimization=self.optimization_stats, metrics={k:float(v) for k,v in self.logger.name_to_value.items()
                if isinstance(v, (int,float,np.number))}))
        if self.num_timesteps in (25600, shared.STEPS):
            shared.save(self, self.get_env(), f'step_{self.num_timesteps:09d}')
