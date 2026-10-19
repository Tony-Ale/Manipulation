"""Small, strict configuration contract for the residual-learning experiment."""

import math
from pathlib import PureWindowsPath

from environment.config import load_yaml, require_keys
from .reward import validate_reward_settings


def _number(value, name, minimum=None, maximum=None, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")


def validate_config(config):
    """Reject unused settings and invalid algorithm values, not impose robot limits."""
    require_keys(config, "experiment seed device episode total_timesteps progress_every_steps checkpoint_every_steps logging normalization ppo policy reward validation test")
    experiment = config["experiment"]
    require_keys(experiment, "name output_root run_id")
    for key in ("name", "run_id"):
        value = experiment[key]
        if key == "run_id" and value is None:
            continue
        # Names are directory components, not paths; reject invalid Windows names.
        if (not isinstance(value, str) or not value.strip() or value in {".", ".."}
                or value != value.strip() or value.endswith(".")
                or any(character in '<>:"/\\|?*' or ord(character) < 32 for character in value)
                or PureWindowsPath(value).is_reserved()):
            raise ValueError(f"experiment.{key} must be a valid single folder name")
    if not isinstance(experiment["output_root"], str) or not experiment["output_root"].strip():
        raise ValueError("experiment.output_root must be a nonempty path")
    _number(config["seed"], "seed", 0, 2**32 - 1, integer=True)
    episode = config["episode"]
    require_keys(episode, "episode_length time_step")
    _number(episode["episode_length"], "episode.episode_length", 1, integer=True)
    _number(episode["time_step"], "episode.time_step", 0)
    if episode["time_step"] == 0:
        raise ValueError("episode.time_step must be positive")
    _number(config["total_timesteps"], "total_timesteps", 1, integer=True)
    _number(config["progress_every_steps"], "progress_every_steps", 1, integer=True)
    _number(config["checkpoint_every_steps"], "checkpoint_every_steps", 1, integer=True)
    logging = config["logging"]
    require_keys(logging, "tensorboard every_rollouts")
    if type(logging["tensorboard"]) is not bool:
        raise ValueError("logging.tensorboard must be a boolean")
    _number(logging["every_rollouts"], "logging.every_rollouts", 1, integer=True)
    if not isinstance(config["device"], str) or not config["device"].strip():
        raise ValueError("device must be a nonempty string")
    normalization = config["normalization"]
    require_keys(normalization, "observations rewards clip_observations")
    if any(type(normalization[name]) is not bool for name in ("observations", "rewards")):
        raise ValueError("normalization switches must be booleans")
    _number(normalization["clip_observations"], "clip_observations", 1e-12)
    ppo = config["ppo"]
    require_keys(ppo, "learning_rate n_steps batch_size n_epochs gamma gae_lambda clip_range normalize_advantage ent_coef vf_coef max_grad_norm target_kl")
    for name in ("n_steps", "batch_size", "n_epochs"):
        _number(ppo[name], name, 1, integer=True)
    if ppo["n_steps"] % ppo["batch_size"]:
        raise ValueError("batch_size must divide the single-environment rollout n_steps")
    for name in ("gamma", "gae_lambda"):
        _number(ppo[name], name, 1e-12, 1)
    for name in ("learning_rate", "clip_range", "max_grad_norm"):
        _number(ppo[name], name, 1e-12)
    for name in ("ent_coef", "vf_coef"):
        _number(ppo[name], name, 0)
    if ppo["target_kl"] is not None:
        _number(ppo["target_kl"], "target_kl", 1e-12)
    if type(ppo["normalize_advantage"]) is not bool:
        raise ValueError("normalize_advantage must be a boolean")
    if ppo["normalize_advantage"] and min(ppo["batch_size"], ppo["n_steps"]) < 2:
        raise ValueError("Advantage normalization requires at least two samples")
    policy = config["policy"]
    require_keys(policy, "actor_layers critic_layers activation_fn log_std_init ortho_init")
    for name in ("actor_layers", "critic_layers"):
        if not isinstance(policy[name], list) or not policy[name]:
            raise ValueError(f"{name} must be a nonempty list")
        for width in policy[name]:
            _number(width, name, 1, integer=True)
    if policy["activation_fn"] not in {"tanh", "relu", "elu"} or type(policy["ortho_init"]) is not bool:
        raise ValueError("Expected activation_fn tanh/relu/elu and boolean ortho_init")
    _number(policy["log_std_init"], "log_std_init")
    validate_reward_settings(config["reward"])
    require_keys(config["validation"], "every_steps seed episodes")
    require_keys(config["test"], "policy output seed episodes")
    for name in ("policy", "output"):
        if not isinstance(config["test"][name], str) or not config["test"][name].strip():
            raise ValueError(f"test.{name} must be a nonempty path")
    _number(config["validation"]["every_steps"], "validation.every_steps", 1, integer=True)
    for section in ("validation", "test"):
        settings = config[section]
        _number(settings["seed"], f"{section}.seed", 0, 2**32 - 1, integer=True)
        _number(settings["episodes"], f"{section}.episodes", 1, integer=True)
    return config


def load_config(path="configs/rl.yaml"):
    """Read the single supported RL YAML schema."""
    return validate_config(load_yaml(path))
