"""Construct, explicitly train, and reload the residual PPO policy with SB3."""

import argparse
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import check_for_correct_spaces
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch

from environment.config import ROOT, load_yaml, write_json
from .callbacks import TrainingCallback, save_policy_bundle
from .config import load_config, validate_config
from .logging import configure_logger
from .ppo import LoggedPPO
from .splits import digest, input_hashes, prepare_validation_cases, source_hashes


ACTIVATIONS = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU, "elu": torch.nn.ELU}


def checkpoint_metadata(path):
    """Read shared run settings plus the checkpoint's small completion record."""
    path = Path(path)
    run = path.parent.parent if path.parent.name in {"checkpoints", "best"} else path
    config = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if path != run:
        manifest.update(json.loads((path / "manifest.json").read_text(encoding="utf-8")))
    return config, manifest


def build_agent(make_env, config):
    """Build separate actor/critic MLPs; initialize the deterministic residual to zero.

    Stochastic actions still explore according to the configured log standard
    deviation. Zero mean does not make that initial exploration collision-free.
    """
    validate_config(config)
    vector = DummyVecEnv([lambda: Monitor(make_env())])
    settings, policy = config["normalization"], config["policy"]
    env = VecNormalize(vector, norm_obs=settings["observations"], norm_reward=settings["rewards"],
                       clip_obs=settings["clip_observations"], gamma=config["ppo"]["gamma"])
    try:
        model = LoggedPPO("MlpPolicy", env, **config["ppo"], seed=config["seed"], device=config["device"],
                    policy_kwargs={"net_arch": {"pi": policy["actor_layers"], "vf": policy["critic_layers"]},
                                   "activation_fn": ACTIVATIONS[policy["activation_fn"]],
                                   "log_std_init": policy["log_std_init"],
                                   "ortho_init": policy["ortho_init"],
                                   "optimizer_class": torch.optim.Adam,
                                   # Empty kwargs retain Adam defaults; SB3 otherwise overrides eps.
                                   "optimizer_kwargs": {}})
        torch.nn.init.zeros_(model.policy.action_net.weight)
        torch.nn.init.zeros_(model.policy.action_net.bias)
    except Exception:
        env.close()
        raise
    return model, env


def load_agent(output, make_env, device="cpu"):
    """Load a policy with its training observation statistics, frozen for evaluation."""
    output = Path(output)
    vector = DummyVecEnv([lambda: Monitor(make_env())])
    try:
        env = VecNormalize.load(output / "normalization.pkl", vector)
        env.training = False
        env.norm_reward = False
        model = LoggedPPO.load(output / "policy.zip", env=env, device=device)
        # VecNormalize restores saved spaces; also check the actual target env.
        check_for_correct_spaces(vector, model.observation_space, model.action_space)
    except Exception:
        vector.close()
        raise
    return model, env


def training_provenance(environment, controller, config):
    """Hash the resolved settings, implementation, robot assets, and frozen demo inputs."""
    resolved = {"environment": environment, "controller": controller, "rl": config}
    return {
        "resolved_environment": environment, "resolved_controller": controller,
        "source_sha256": source_hashes(), "input_sha256": input_hashes(environment, controller),
        "config_sha256": digest(resolved),
        "packages": {name: version(name) for name in ("mujoco", "mink", "gymnasium", "stable-baselines3", "torch", "numpy")},
    }


def make_run_dir(experiment):
    """Use an explicit run ID or a UTC timestamp/name; never overwrite a run."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_id = experiment["run_id"] or f"{timestamp}_{experiment['name']}"
    output = ROOT / experiment["output_root"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    return output


def train(make_env, config, output=None, provenance=None, *, make_eval_env, evaluation_cases,
          config_paths=None):
    """Run training only when explicitly called; preserve settings and normalization.

    SB3 completes whole rollouts, so actual timesteps can exceed the requested
    budget by less than one rollout. Both counts are recorded, never conflated.
    """
    validate_config(config)
    if output is None:
        output = make_run_dir(config["experiment"])
    else:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
    provenance = {**(provenance or {}), "evaluation_case_sha256": digest(evaluation_cases)}
    manifest = {**provenance, "experiment_name": config["experiment"]["name"], "run_id": output.name,
                "status": "running", "requested_timesteps": config["total_timesteps"],
                "actual_timesteps": 0}
    write_json(output / "configuration.json", config)
    write_json(output / "manifest.json", manifest)
    model = env = logger = None
    try:
        # Copy the selected YAML files, including comments, before training starts.
        # Resolved runtime settings (e.g. headless mode) remain in the manifest.
        if config_paths:
            (output / "configs").mkdir()
            for name, path in config_paths.items():
                copyfile(ROOT / path, output / "configs" / f"{name}.yaml")
        model, env = build_agent(make_env, config)
        logger = configure_logger(output, config["logging"], config["experiment"]["name"])
        model.set_logger(logger)
        callback = TrainingCallback(make_eval_env, evaluation_cases, config, output)
        model.learn(total_timesteps=config["total_timesteps"], callback=callback,
                    log_interval=config["logging"]["every_rollouts"])
        # Final includes the last optimizer update; a periodic save at this step
        # may precede it, so keep distinct names inside the same checkpoint folder.
        final = output / "checkpoints" / f"final_step_{model.num_timesteps:09d}"
        save_policy_bundle(model, env, final, "final")
        manifest["final_checkpoint"] = final.relative_to(output).as_posix()
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["actual_timesteps"] = 0 if model is None else model.num_timesteps
        write_json(output / "manifest.json", manifest)
        try:
            if logger is not None:
                try:
                    # SB3 dumps before each optimizer update; retain the final
                    # update and any partial-interval metrics on interruption.
                    if logger.name_to_value:
                        logger.dump(manifest["actual_timesteps"])
                finally:
                    logger.close()
        finally:
            if env is not None:
                env.close()
    return output


def main():
    """Explicit CLI: train one policy using the seed and settings in YAML."""
    from .env import ResidualEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rl.yaml")
    parser.add_argument("--environment", default="configs/environment.yaml")
    parser.add_argument("--controller", default="configs/controller.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    environment, controller = load_yaml(args.environment), load_yaml(args.controller)
    environment["viewer"]["mode"] = "off"
    evaluation_cases = prepare_validation_cases(environment, config)
    output = train(lambda: ResidualEnv(environment, controller, config), config,
                   provenance=training_provenance(environment, controller, config),
                   make_eval_env=lambda case: ResidualEnv(environment, controller, config, case=case),
                   evaluation_cases=evaluation_cases,
                   config_paths={"environment": args.environment, "controller": args.controller,
                                 "rl": args.config})
    print(f"Training seed {config['seed']}: {output}", flush=True)


if __name__ == "__main__":
    main()
