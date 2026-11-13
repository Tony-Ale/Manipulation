"""Initialize the same PPO's effort branch from fresh analytical executions.

Only the teacher uses analytical preload. Labels invert the native action map;
the student's inputs contain the neutral command and its own previous action.
Rajeswaran et al., RSS 2018 motivates demonstration initialization before RL.
"""
from copy import deepcopy

import numpy as np
import torch

from .actions import FingerEffortResidual


def teacher_sample(env, observation, previous, adapter=None):
    """Read one decision's teacher effort without advancing or altering physics."""
    if not env.plan_available:
        return None
    hold = env.controller.acquisition
    release = env.controller.plan.demonstration.events['release']['start_seconds']
    if hold.started is None or env.source_time >= release:
        return None
    adapter = FingerEffortResidual(env.scene) if adapter is None else adapter
    desired = env.nominal_command
    neutral = desired.copy()
    ramp = np.clip((env.scene.data.time-hold.started)/hold.duration, 0., 1.)
    neutral[env.scene.hand_u] = hold.pressure_command(ramp*ramp*(3.-2.*ramp), preload_effort=np.zeros(7))
    action = adapter.inverse_effort(neutral, desired)
    low, high = neutral.copy(), neutral.copy()
    low[env.scene.hand_u], high[env.scene.hand_u] = adapter.lower[7:], adapter.upper[7:]
    center = adapter.effort(neutral)
    state = observation['state'].copy()
    state[68:75], state[105:119] = neutral[env.scene.hand_u], previous
    return dict(state=state, geometry=observation['geometry'].copy(), action=action,
                negative=center-adapter.effort(low), positive=adapter.effort(high)-center)


def teacher_episode(env, observation):
    """One ordinary zero-residual episode, also recording compact effort labels."""
    adapter = FingerEffortResidual(env.scene)
    previous, samples = np.zeros(14), []
    while True:
        sample = teacher_sample(env, observation, previous, adapter)
        previous = np.zeros(14)
        if sample is not None:
            previous[7:] = sample['action']
            samples.append({k:torch.from_numpy(np.asarray(v).astype(np.float32)) for k,v in sample.items()})
        observation, _, terminated, truncated, info = env.step(np.zeros(14, dtype=np.float32))
        if terminated or truncated:
            row = dict(seed=env.case['seed'], family=env.case['object_type'], case=env.case,
                       success=info['success'], acquired=info['acquired'], samples=samples)
            return info, row


def fit_force(model, episodes, *, epochs=512, patience=40, batch_size=256, seed=42):
    """Scene-held-out native-torque loss, matching the successful experiment.

    Actor background/encoder remain fixed; only the effort branch is fitted.
    Returned history reports fit and held-scene error, not physical success.
    """
    p = model.policy
    p.set_learning_stage('force')
    model.policy_kwargs['learning_stage'] = 'force'
    # Supervision learns the force representation; PPO subsequently refines
    # its readout without overwriting the physically qualified backbone.
    for parameter in p.force_net.parameters():
        parameter.requires_grad_(True)
    families = sorted({e['family'] for e in episodes if len(e['samples'])})
    hold = set()
    for family in families:
        seeds = sorted(e['seed'] for e in episodes if e['family'] == family and e['samples'])
        if len(seeds) < 2:
            raise ValueError(f'Need at least two force-data scenes for {family}')
        hold.update(seeds[-max(1, len(seeds)//4):])
    samples = [(e['seed'], sample) for e in episodes for sample in e['samples']]
    arrays = {k: torch.as_tensor(np.stack([sample[k] for _, sample in samples]),
                                dtype=torch.float32, device=model.device)
              for k in ('state', 'geometry', 'action', 'negative', 'positive')}
    with torch.no_grad():
        x = torch.cat([p.features_extractor({k: arrays[k][start:start+batch_size]
                                            for k in ('state', 'geometry')})
                       for start in range(0, len(samples), batch_size)])
    masks = torch.tensor([seed in hold for seed, _ in samples], device=model.device)
    train, validation = (~masks).nonzero().flatten(), masks.nonzero().flatten()
    if not len(train) or not len(validation):
        raise ValueError('Force initialization needs separate fit and holdout scenes')
    gain = p.action_net.scale[7:]*p.force_mean_gain
    negative, positive = arrays['negative'], arrays['positive']
    target = arrays['action']*torch.where(arrays['action'] >= 0., positive, negative)
    with torch.no_grad():
        average = target[train].mean(0)
        span = torch.where(average >= 0., positive[train].mean(0), negative[train].mean(0))
        p.action_net.bias[7:] = torch.where(span > 0., average/span, torch.zeros_like(average))/gain
    parameters = [*p.force_net.parameters(), p.action_net.weight, p.action_net.bias]
    optimizer = torch.optim.Adam(parameters, lr=model.learning_rate)
    rng = torch.Generator().manual_seed(seed)
    best, best_epoch, state, history = float('inf'), 0, None, []
    for epoch in range(1, epochs+1):
        order = train[torch.randperm(len(train), generator=rng).to(train.device)]
        for indices in order.split(batch_size):
            prediction = torch.nn.functional.linear(p.force_net(x[indices]),
                p.action_net.weight[7:], p.action_net.bias[7:])*gain
            effort = prediction.clamp(-1., 1.)*torch.where(prediction >= 0., positive[indices], negative[indices])
            loss = (effort-target[indices]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite native-effort pretraining loss')
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, model.max_grad_norm)
            optimizer.step()
        with torch.no_grad():
            prediction = torch.nn.functional.linear(p.force_net(x), p.action_net.weight[7:], p.action_net.bias[7:])*gain
            error = (prediction.clamp(-1., 1.)*torch.where(prediction >= 0., positive, negative)-target).square().mean(1)
            fit_error, hold_error = float(error[train].mean()), float(error[validation].mean())
        history.append(dict(epoch=epoch, fit_mse=fit_error, scene_holdout_mse=hold_error))
        if hold_error < best:
            best, best_epoch = hold_error, epoch
            state = (deepcopy(p.force_net.state_dict()), p.action_net.weight.detach().clone(),
                     p.action_net.bias.detach().clone())
        if epoch % 20 == 0:
            print(f'Force pretraining: epoch {epoch}, fit RMSE {fit_error**.5:.4f} Nm, '
                  f'scene-holdout RMSE {hold_error**.5:.4f} Nm', flush=True)
        if epoch-best_epoch >= patience:
            break
    p.force_net.load_state_dict(state[0])
    with torch.no_grad():
        p.action_net.weight.copy_(state[1]); p.action_net.bias.copy_(state[2])
    for parameter in parameters:
        p.optimizer.state.pop(parameter, None)
    for parameter in p.force_net.parameters():
        parameter.requires_grad_(False)
    exploration = calibrate_exploration(p, x[train], target_std=getattr(model, 'force_initial_std', None))
    return dict(best_epoch=best_epoch, scene_holdout_rmse_nm=best**.5, samples=len(samples),
                training_seeds=sorted({s for s, _ in samples}-hold), holdout_seeds=sorted(hold), history=history,
                exploration=exploration)


@torch.no_grad()
def calibrate_exploration(policy, features, *, target_std=None):
    """Set gSDE in existing action units using training-only actor activations.

    This changes variance, never deterministic commands or native action bounds.
    """
    latent = policy.mlp_extractor.forward_actor(features)
    variance = latent.square() @ policy.log_std.exp().square()
    base_std = (variance+policy.action_dist.epsilon).sqrt().median(dim=0).values
    if torch.any(variance.max(dim=0).values <= 0.):
        raise ValueError('Force data has no actor activation for gSDE calibration')
    reference = (policy.action_net.scale if target_std is None else
                 torch.as_tensor(target_std, dtype=base_std.dtype, device=base_std.device))
    if reference.shape != base_std.shape or not torch.isfinite(reference).all() or torch.any(reference <= 0.):
        raise ValueError('Expected one finite positive exploration standard deviation per action')
    adjustment = (reference/base_std).log()
    policy.log_std.add_(adjustment[None,:])
    policy.reset_noise()
    return dict(base_std_before=base_std.cpu().tolist(), target_base_std=reference.cpu().tolist(),
                log_std_adjustment=adjustment.cpu().tolist())
