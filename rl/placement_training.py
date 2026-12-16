"""Initialize one state-only actor around the fitted grip reference."""
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch

from environment.config import ROOT
from .force_learning import calibrate_exploration, split_grip_episodes
from .ppo import LoggedPPO
from .seated_policy import SeatedFeedbackPolicy


def exploration_states(episodes, device):
    """Sample the grip teacher's training split evenly across each demonstration."""
    training, _ = split_grip_episodes(episodes)
    states = []
    for episode in training:
        samples = episode['samples']
        states.extend(s['state'] for s in samples[::max(1, len(samples) // 12)])
    return torch.as_tensor(np.stack(states), dtype=torch.float32, device=device)


def save_grip_reference(path, native, policy):
    """Save the frozen predictor and calibrated action scales, without PPO weights."""
    torch.save(dict(force_net=native.force_net.state_dict(),
                    weight=native.reference_weight, bias=native.reference_bias,
                    activation=policy['activation_fn'], log_std_init=policy['log_std_init'],
                    log_std=native.log_std[0].detach().clone()), path)


@torch.no_grad()
def load_grip_reference(path, native, policy):
    saved = torch.load(path, map_location=native.device, weights_only=True)
    if not isinstance(saved, dict) or 'force_net' not in saved:
        raise ValueError(f'Expected a trained grip/reference.pt at {path}')
    if saved['activation'] != policy['activation_fn']:
        raise ValueError('The grip reference requires the same policy activation function')
    native.force_net.load_state_dict(saved['force_net'])
    native.reference_weight.copy_(saved['weight'])
    native.reference_bias.copy_(saved['bias'])
    # Calibrated per action, with any change in configured exploration applied.
    delta = [policy['log_std_init'][key] - saved['log_std_init'][key] for key in ('arm', 'fingers')]
    native.log_std.copy_(saved['log_std'] + native.log_std.new_tensor(delta).repeat_interleave(7))
    native.reset_noise()


def initialize_placement_policy(make_env, grip_model, config, *, episodes=None):
    native = grip_model.policy
    with torch.no_grad():
        # Teacher observations have zero previous arm residuals. Remove their
        # untrained coefficients from the protected grip reference.
        native.force_net.base[0].weight[:, 105:112].zero_()
        native.store_grip_reference()
    env = VecNormalize(DummyVecEnv([lambda: Monitor(make_env())]), training=False,
                       norm_obs=False, norm_reward=False, norm_obs_keys=['state'],
                       gamma=config['ppo']['gamma'])
    try:
        model = LoggedPPO(SeatedFeedbackPolicy, env, **config['ppo'], seed=config['seed'],
                          device=config['device'], use_sde=True,
                          policy_kwargs={'native_kwargs': grip_model.policy_kwargs})
        model.policy.native.load_state_dict(native.state_dict())
        # The grip teacher supplies the starting noise scales for all 14 native actions.
        model.policy.reset_noise()
        reference = config['force_learning']['reference']
        if reference:
            load_grip_reference(ROOT / reference, model.policy.native, config['policy'])
        else:
            states = exploration_states(episodes, model.device)
            calibrate_exploration(model.policy.native, states, target_std=grip_model.force_initial_std)
        model.policy.reset_noise()
        return model, env
    except BaseException:
        env.close()
        raise
