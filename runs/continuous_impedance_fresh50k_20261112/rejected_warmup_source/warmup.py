"""Convert the existing baseline effort teacher into continuous impedance labels."""
from copy import deepcopy

import mujoco
import numpy as np
import torch

from environment.scene import Scene
from .actions import ContinuousImpedanceResidual


def _bias_at(scene, data, state):
    """Robot inverse-dynamics bias only; this does not reconstruct contacts."""
    data.qpos[scene.joint_q] = state[:14]
    data.qvel[:] = 0.
    data.qvel[scene.joint_v] = state[14:28]
    mujoco.mj_kinematics(scene.model, data)
    mujoco.mj_comPos(scene.model, data)
    mujoco.mj_comVel(scene.model, data)
    mujoco.mj_rne(scene.model, data, 0, data.qfrc_bias)
    return data.qfrc_bias[scene.joint_v[7:]].copy()


def _robot_signature(scene):
    model = scene.model
    roots = np.unique(model.body_rootid[model.jnt_bodyid[
        [model.joint(name).id for name in scene.home]]])
    if model.body_rootid[model.body('carton').id] in roots or model.ntendon or model.neq:
        raise ValueError('Teacher conversion requires the independent native robot tree')
    bodies = np.flatnonzero(np.isin(model.body_rootid, roots))
    adapter = ContinuousImpedanceResidual(scene)
    return dict(names=tuple(model.body(int(i)).name for i in bodies),
        **{name: getattr(model, name)[bodies].copy() for name in
           ('body_mass', 'body_inertia', 'body_pos', 'body_quat', 'body_ipos', 'body_iquat')},
        gravity=model.opt.gravity.copy(), gain=adapter.gain, bias=adapter.bias,
        lower=adapter.lower, upper=adapter.upper,
        force_lower=adapter.force_lower, force_upper=adapter.force_upper)


def _check_family_dynamics(scene, episodes):
    """Assert that one native robot model suffices for qfrc_bias across families."""
    signature = _robot_signature(scene)
    representatives = {e['family']: e for e in episodes}
    probe = np.asarray(episodes[0]['samples'][0]['state'], dtype=float)
    data = mujoco.MjData(scene.model)
    mujoco.mj_copyData(data, scene.model, scene.data)
    expected = _bias_at(scene, data, probe)
    mujoco.mj_forward(scene.model, data)
    np.testing.assert_allclose(expected, data.qfrc_bias[scene.joint_v[7:]], atol=1e-12, rtol=0.)
    for episode in representatives.values():
        other = Scene(scene.config, case=episode['case'])
        actual = _robot_signature(other)
        for name, value in signature.items():
            if name == 'names':
                if actual[name] != value:
                    raise ValueError('Teacher families have different robot bodies')
            elif not np.array_equal(actual[name], value):
                raise ValueError(f'Teacher families have different native {name}')
        np.testing.assert_allclose(_bias_at(other, other.data, probe), expected,
                                   atol=1e-12, rtol=0.)
    return sorted(representatives)


def prepare_teacher(episodes, scene, *, holding_progress_min=None):
    """Return state206, geometry, torque targets and bounded position labels.

    Existing labels are effort corrections, so they are first reconstructed in
    Nm. Their equivalent equilibrium is computed at half native stiffness.
    Only the saved robot q/qdot are replayed; saved task/contact inputs are kept.
    """
    episodes = [e for e in episodes if e['samples']]
    if not episodes or any(not e['success'] for e in episodes):
        raise ValueError('Warm-up requires successful baseline teacher episodes')
    families = _check_family_dynamics(scene, episodes)
    hold = set()
    for family in families:
        seeds = sorted({int(e['seed']) for e in episodes if e['family'] == family})
        if len(seeds) < 2:
            raise ValueError(f'Need two separate teacher scenes for {family}')
        hold.update((family, seed) for seed in seeds[-max(1, len(seeds)//4):])
    samples = [(e, sample) for e in episodes for sample in e['samples']]
    old = {key: np.stack([np.asarray(s[key]) for _, s in samples]).astype(np.float64)
           for key in ('state', 'geometry', 'action', 'negative', 'positive')}
    if old['state'].shape[1:] != (203,) or old['action'].shape[1:] != (7,):
        raise ValueError('Expected legacy state203 and seven effort-action labels')
    if any(not np.isfinite(value).all() for value in old.values()):
        raise ValueError('Nonfinite teacher sample')
    adapter = ContinuousImpedanceResidual(scene)
    lower, upper = adapter.lower[7:], adapter.upper[7:]
    state = old['state']
    q, velocity = state[:, 7:14], state[:, 21:28]
    offset = adapter.bias[:, 0]+adapter.bias[:, 1]*q+adapter.bias[:, 2]*velocity
    center = np.clip(adapter.gain*state[:, 68:75]+offset,
                     adapter.force_lower, adapter.force_upper)
    low = np.clip(adapter.gain*lower+offset, adapter.force_lower, adapter.force_upper)
    high = np.clip(adapter.gain*upper+offset, adapter.force_lower, adapter.force_upper)
    span_error = max(float(np.max(np.abs(center-low-old['negative']))),
                     float(np.max(np.abs(high-center-old['positive']))))
    if span_error > 1e-3:
        raise ValueError(f'Teacher native-effort spans do not match the robot: {span_error}')
    target = np.clip(center+old['action']*np.where(old['action'] >= 0.,
                       old['positive'], old['negative']), adapter.force_lower, adapter.force_upper)
    data = mujoco.MjData(scene.model)
    mujoco.mj_copyData(data, scene.model, scene.data)
    gravity = np.stack([_bias_at(scene, data, row) for row in state])
    velocity_bias = adapter.bias[:, 2]*velocity
    half_stiffness = .5*adapter.stiffness
    raw_equilibrium = q+(target-gravity-velocity_bias)/half_stiffness
    equilibrium = np.clip(raw_equilibrium, lower, upper)
    nominal = np.clip(state[:, 129:136], lower, upper)
    displacement = equilibrium-nominal
    span = np.where(displacement >= 0., upper-nominal, nominal-lower)
    labels = np.zeros((len(samples), 17))
    labels[:, 7:14] = np.clip(np.divide(displacement, span,
        out=np.zeros_like(span), where=span > 0.), -1., 1.)
    new_state = np.insert(state, 119, np.zeros((3, len(state))), axis=1)
    new_state[:, 68:75] = nominal
    eligible = np.ones(len(state), dtype=bool)
    if holding_progress_min is not None:
        if not np.isfinite(holding_progress_min) or not 0. <= holding_progress_min <= 1.:
            raise ValueError('Completed-closure progress must be in [0, 1]')
        completed = state[:, 102] >= holding_progress_min
        eligible = completed.copy()
    index = 0
    for episode in episodes:
        if holding_progress_min is not None:
            # The previous action must also use the completed closing reference.
            end = index+len(episode['samples'])
            eligible[index+1:end] &= completed[index:end-1]
        previous, old_previous = np.zeros(7), np.zeros(7)
        for sample in episode['samples']:
            if not np.allclose(np.asarray(sample['state'])[112:119], old_previous, atol=1e-6, rtol=0.):
                raise ValueError('Teacher previous-action sequence is not aligned')
            new_state[index, 112:119] = previous
            previous, old_previous = labels[index, 7:14], np.asarray(sample['action'])
            index += 1
    request = gravity+half_stiffness*(equilibrium-q)+velocity_bias
    controls = np.clip((np.clip(request, adapter.force_lower, adapter.force_upper)-offset)
                       /adapter.gain, lower, upper)
    reconstructed = np.clip(adapter.gain*controls+offset, adapter.force_lower, adapter.force_upper)
    clipped = np.abs(raw_equilibrium-equilibrium) > 1e-12
    holdout = np.array([(e['family'], int(e['seed'])) in hold for e, _ in samples])
    if not np.any(eligible & ~holdout) or not np.any(eligible & holdout):
        raise ValueError('Completed-closure filtering left no training or held-out samples')
    old_sensitivity = np.sqrt(.5*(old['negative']**2+old['positive']**2))
    new_sensitivity = half_stiffness*np.sqrt(.5*((upper-nominal)**2+(nominal-lower)**2))
    noise_ratio = np.median((old_sensitivity/new_sensitivity)[eligible & ~holdout], axis=0)
    report = dict(source_samples=len(samples), samples=int(eligible.sum()), scenes=len(episodes), families=families,
        excluded_transition_samples=int((~eligible).sum()), holding_progress_min=holding_progress_min,
        native_span_max_error_nm=span_error,
        equilibrium_clipped_joints=int(clipped.sum()),
        equilibrium_clipped_samples=int(clipped.any(1).sum()),
        bounded_torque_reconstruction_rmse_nm=float(np.mean((reconstructed-target)**2)**.5),
        bounded_torque_reconstruction_max_error_nm=float(np.max(np.abs(reconstructed-target))),
        mean_absolute_position_label=abs(labels[:, 7:14]).mean(0).tolist(),
        position_std_per_old_effort_std=noise_ratio.tolist(),
        noise_mapping='Training-only median ratio of RMS directional native-torque sensitivities at half stiffness',
        training_seeds=sorted({int(e['seed']) for e in episodes if (e['family'], int(e['seed'])) not in hold}),
        holdout_seeds=sorted({seed for _, seed in hold}),
        dynamics_families_verified=families)
    arrays = {key: np.asarray(value, dtype=np.float32) for key, value in dict(
        state=new_state, geometry=old['geometry'], labels=labels,
        target_torque=target, equilibrium=equilibrium, gravity=gravity,
        velocity_bias=velocity_bias, offset=offset, q=q,
        half_stiffness=half_stiffness, gain=adapter.gain, lower=lower, upper=upper,
        force_lower=adapter.force_lower, force_upper=adapter.force_upper).items()}
    arrays['holdout'] = holdout
    for key in ('state', 'geometry', 'labels', 'target_torque', 'equilibrium',
                'gravity', 'velocity_bias', 'offset', 'q', 'holdout'):
        arrays[key] = arrays[key][eligible]
    return arrays, report


def _equilibrium(prediction, nominal, arrays, *, bounded=True):
    action = prediction.clamp(-1., 1.) if bounded else prediction
    span = torch.where(action >= 0., arrays['upper']-nominal, nominal-arrays['lower'])
    return nominal+action*span


def fit(model, episodes, scene, *, epochs=512, patience=40, batch_size=256,
        lr=3e-4, seed=42, return_probe=False, holding_progress_min=None):
    """Warm up the single actor, then return all parameters to PPO learning.

    Loss is equivalent *unclipped* impedance-request error. Clipping this loss
    would hide errors when initial commands saturate the native force limits.
    Held-out executed torque error is reported separately from that fit loss.
    """
    if min(epochs, patience, batch_size) < 1 or lr <= 0.:
        raise ValueError('Warm-up budgets and learning rate must be positive')
    prepared, conversion = prepare_teacher(episodes, scene, holding_progress_min=holding_progress_min)
    arrays = {key: torch.as_tensor(value, device=model.device) for key, value in prepared.items()}
    policy = model.policy
    if policy.action_net.weight.shape[0] != 17:
        raise ValueError('Warm-up requires the single 17-action actor')
    if not torch.isfinite(policy.action_net.scale[7:14]).all() or torch.any(policy.action_net.scale[7:14] <= 0.):
        raise ValueError('Warm-up requires positive finite finger output scales')
    train = (~arrays['holdout']).nonzero().flatten()
    validation = arrays['holdout'].nonzero().flatten()
    observations = {key: arrays[key] for key in ('state', 'geometry')}
    if 'contact_patch' in policy.observation_space.spaces:
        observations['contact_patch'] = torch.zeros((len(train)+len(validation),
            *policy.observation_space['contact_patch'].shape), device=model.device)
    parameters = [*policy.mlp_extractor.policy_net.parameters(),
                  policy.action_net.weight, policy.action_net.bias]
    prior_training = policy.training
    try:
        policy.set_training_mode(False)
        for parameter in policy.parameters():
            parameter.requires_grad_(False)
        with torch.no_grad():
            features = torch.cat([policy.features_extractor(
                {key: value[start:start+batch_size] for key, value in observations.items()})
                for start in range(0, len(arrays['state']), batch_size)])
            # As in the original effort warm-up, start at the training-label mean.
            policy.action_net.weight.zero_()
            policy.action_net.bias.zero_()
            policy.action_net.bias[7:14] = arrays['labels'][train, 7:14].mean(0)/policy.action_net.scale[7:14]
        for parameter in parameters:
            parameter.requires_grad_(True)
        optimizer = torch.optim.Adam(parameters, lr=lr)
        rng = torch.Generator().manual_seed(seed)
        best, best_epoch, best_state, history = float('inf'), 0, None, []

        def predictions(indices):
            latent = policy.mlp_extractor.forward_actor(features[indices])
            return policy.action_net(latent)[:, 7:14]

        def errors(indices):
            equilibrium = _equilibrium(predictions(indices), arrays['state'][indices, 68:75], arrays, bounded=False)
            torque_error = arrays['half_stiffness']*(equilibrium-arrays['equilibrium'][indices])
            return torque_error.square().mean(1), equilibrium

        for epoch in range(1, epochs+1):
            order = train[torch.randperm(len(train), generator=rng).to(train.device)]
            for indices in order.split(batch_size):
                loss = errors(indices)[0].mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite continuous-impedance warm-up loss')
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, model.max_grad_norm)
                optimizer.step()
            with torch.no_grad():
                fit_error = float(torch.cat([errors(i)[0] for i in train.split(batch_size)]).mean())
                hold_error = float(torch.cat([errors(i)[0] for i in validation.split(batch_size)]).mean())
            history.append(dict(epoch=epoch, fit_request_mse_nm2=fit_error,
                                scene_holdout_request_mse_nm2=hold_error))
            if hold_error < best:
                best, best_epoch = hold_error, epoch
                best_state = (deepcopy(policy.mlp_extractor.policy_net.state_dict()),
                              deepcopy(policy.action_net.state_dict()))
            if epoch % 20 == 0:
                print(f'Impedance warm-up: epoch {epoch}, fit request RMSE {fit_error**.5:.4f} Nm, '
                      f'held-scene request RMSE {hold_error**.5:.4f} Nm', flush=True)
            if epoch-best_epoch >= patience:
                break
        policy.mlp_extractor.policy_net.load_state_dict(best_state[0])
        policy.action_net.load_state_dict(best_state[1])
        with torch.no_grad():
            bounded_errors = []
            for indices in validation.split(batch_size):
                equilibrium = _equilibrium(predictions(indices), arrays['state'][indices, 68:75], arrays)
                request = (arrays['gravity'][indices]+arrays['half_stiffness']
                    *(equilibrium-arrays['q'][indices])+arrays['velocity_bias'][indices])
                requested = request.clamp(arrays['force_lower'], arrays['force_upper'])
                control = ((requested-arrays['offset'][indices])/arrays['gain']).clamp(arrays['lower'], arrays['upper'])
                actual = (arrays['gain']*control+arrays['offset'][indices]).clamp(arrays['force_lower'], arrays['force_upper'])
                bounded_errors.append((actual-arrays['target_torque'][indices]).square().mean(1))
            bounded_rmse = float(torch.cat(bounded_errors).mean().sqrt())
            probe_indices = train[torch.linspace(0, len(train)-1, min(512, len(train)), device=train.device).long()]
            probe = {key: value[probe_indices].clone() for key, value in observations.items()}
            inactive = torch.cat((policy.action_net.weight[:7].flatten(), policy.action_net.weight[14:].flatten(),
                                  policy.action_net.bias[:7], policy.action_net.bias[14:]))
            if torch.any(inactive != 0):
                raise AssertionError('Warm-up changed arm or stiffness mean outputs')
        for parameter in parameters:
            policy.optimizer.state.pop(parameter, None)
        report = dict(conversion=conversion, best_epoch=best_epoch, epochs_run=len(history),
            scene_holdout_request_rmse_nm=best**.5,
            scene_holdout_bounded_torque_rmse_nm=bounded_rmse,
            samples=len(arrays['state']), training_samples=len(train), holdout_samples=len(validation),
            history=history, learning_rate=lr, stiffness_action=0.)
    finally:
        for parameter in policy.parameters():
            parameter.requires_grad_(True)
        policy.set_training_mode(prior_training)
    return (report, probe) if return_probe else report
