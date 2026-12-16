"""Fit the frozen grip reference from baseline effort records.

Only the teacher uses analytical preload. Labels invert the native action map;
the student's inputs contain the neutral command and its own previous action.
Rajeswaran et al., RSS 2018 motivates demonstration initialization before RL.
"""
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch

from environment.cases import object_quotas, sample_case_geometry, sample_object_type
from .force_policy import ArmHandPolicy
from .splits import case_seeds


def collect_grip_data(env):
    """Collect completed pickups held to release on a separate seed stream."""
    count = env.rl_config['force_learning']['episodes']
    if count < 2 * len(env.environment_config['objects']['types']):
        raise ValueError('force_learning.episodes must allow a fit and holdout episode per object type')
    episodes = []
    print(f'Collecting baseline grip effort | {count} episodes', flush=True)
    for row, attempts in baseline_pickups(env, count, stream=1):
        episodes.append(row)
        if len(episodes) % 8 == 0 or len(episodes) == count:
            print(f'Grip data | {len(episodes)}/{count} accepted | {attempts} attempts', flush=True)
    return episodes


def baseline_pickups(env, count, *, stream):
    """Yield each accepted pickup with the simulator still at release."""
    environment, config = env.environment_config, env.rl_config
    types = environment['objects']['types']
    remaining = object_quotas(types, count)
    used = set(case_seeds(environment, config['validation']))
    used.update(case_seeds(environment, config['test']))
    rng = np.random.default_rng(np.random.SeedSequence(config['seed'], spawn_key=(stream,)))
    attempts = 0
    while any(remaining.values()):
        seed = int(rng.integers(2**32))
        kind = sample_object_type(types, np.random.default_rng(seed))
        if seed in used or not remaining[kind]:
            continue
        used.add(seed)
        attempts += 1
        observation, info = env.reset(seed=seed, sampled_case=sample_case_geometry(environment, seed),
                                      compute_reward=False, grip_only=True)
        if info['plan_available']:
            row = record_baseline_grip(env, observation)
            if row is not None:
                remaining[kind] -= 1
                yield row, attempts
        if attempts >= 10 * count and any(remaining.values()):
            raise RuntimeError(f'Insufficient baseline grip data after {attempts} attempts. Still needed {remaining}')


def baseline_grip_sample(env, observation, previous):
    """Read one pre-release effort label without advancing or altering physics."""
    hold = env.controller.acquisition
    if hold.started is None:
        return None
    desired = env.nominal_command
    neutral = desired.copy()
    ramp = np.clip((env.scene.data.time-hold.started)/hold.duration, 0., 1.)
    neutral[env.scene.hand_u] = hold.pressure_command(ramp*ramp*(3.-2.*ramp), preload_effort=np.zeros(7))
    action, negative, positive = env.residual.effort_label(neutral, desired)
    state = observation['state'][:ArmHandPolicy.state_size].copy()
    state[68:75], state[105:119] = neutral[env.scene.hand_u], previous
    return dict(state=state, action=action,
                negative=negative, positive=positive)


def record_baseline_grip(env, observation):
    """Keep the entire effort trace only if the baseline lifts and holds to release."""
    previous, samples = np.zeros(14), []
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    while True:
        sample = baseline_grip_sample(env, observation, previous)
        previous = np.zeros(14)
        if sample is not None:
            previous[7:] = sample['action']
            samples.append({k:torch.from_numpy(np.asarray(v).astype(np.float32)) for k,v in sample.items()})
        observation, _, terminated, truncated, info = env.step(action)
        if env.source_time >= env.offset.release:
            break
        if terminated or truncated:
            return None
        # Check contact at the same decision boundary as the next effort sample.
        if env.lift_rotation is not None and info['metrics']['released']:
            return None
    if not samples or not info['acquired'] or env.lift_rotation is None:
        return None
    return dict(seed=env.case['seed'], family=env.case['object_type'], samples=samples)


def split_grip_episodes(episodes):
    """Reserve the highest quarter of seeds per object type for validation."""
    families = defaultdict(list)
    for episode in episodes:
        if episode['samples']:
            families[episode['family']].append(episode)
    training, holdout = [], set()
    for family, rows in families.items():
        if len(rows) < 2:
            raise ValueError(f'Need at least two force-data scenes for {family}')
        rows.sort(key=lambda episode: episode['seed'])
        count = max(1, len(rows) // 4)
        training.extend(rows[:-count])
        holdout.update(row['seed'] for row in rows[-count:])
    return training, holdout


def fit_grip_reference(model, episodes, *, epochs=512, patience=40, batch_size=256, seed=42):
    """Fit grip effort and select the epoch with lowest torque error on held-out scenes."""
    p = model.policy
    # The supervised optimizer below owns only the force network and grip readout.
    for parameter in p.force_net.parameters():
        parameter.requires_grad_(True)
    _, hold = split_grip_episodes(episodes)
    samples = [(e['seed'], sample) for e in episodes for sample in e['samples']]
    arrays = {k: torch.as_tensor(np.stack([sample[k] for _, sample in samples]),
                                dtype=torch.float32, device=model.device)
              for k in ('state', 'action', 'negative', 'positive')}
    x = arrays['state']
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
        if epoch-best_epoch >= patience:
            break
        if epoch % 20 == 0 and epoch < epochs:
            print(f'Grip pretraining | epoch {epoch} | validation RMSE {hold_error**.5:.4f} Nm', flush=True)
    p.force_net.load_state_dict(state[0])
    with torch.no_grad():
        p.action_net.weight.copy_(state[1]); p.action_net.bias.copy_(state[2])
    for parameter in p.force_net.parameters():
        parameter.requires_grad_(False)
    exploration = calibrate_exploration(p, x[train], target_std=getattr(model, 'force_initial_std', None))
    print(f'Grip pretraining complete | best epoch {best_epoch} | validation RMSE {best**.5:.4f} Nm', flush=True)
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
