"""Construct, explicitly train, and reload the residual PPO policy with SB3."""

import argparse
import json
import random
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from os.path import relpath
from pathlib import Path
from shutil import copyfile

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import check_for_correct_spaces, update_learning_rate
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch
import numpy as np

from controller.hand_calibration import HAND_CALIBRATION, load_hand_calibration
from environment.cases import prepare_sampling, validate_sampling_domain
from environment.config import ROOT, load_yaml, write_json
from .seated_env import SeatedFeedbackEnv
from .callbacks import TrainingCallback
from .checkpoint import policy_checkpoint
from .config import load_config, validate_config
from .logging import configure_logger
from .ppo import LoggedPPO
from .force_policy import ArmHandPolicy, action_scales, native_policy_kwargs
from .splits import digest, input_hashes, native_provenance, prepare_cases, source_hashes


PIPELINE = "numerical_grip"

# The configured log standard deviations shift these starting noise levels.
# Retain the original precision through the offset calculation, before casting to float32.
REFERENCE_LOG_STD = {"arm": -5.000000000005954, "fingers": -3.90138771133189}
INITIAL_LOG_STD = (
    # Shoulder pitch, roll, yaw, elbow, then wrist roll, pitch, yaw.
    -6.760731650013404, -6.761965897265234, -6.76088537515423, -6.762608689281843,
    -6.76168018374593, -6.763346851559802, -6.756437671743055,
    # Thumb 0–2, index 0–1, middle 0–1.
    -5.6622466056082565, -5.664466690601516, -5.663914085456402,
    -5.66351080444831, -5.663426590941613, -5.663695212212489, -5.6636240545097225,
)


def checkpoint_metadata(path):
    """Read shared run settings plus the checkpoint's small completion record."""
    path = Path(path)
    run = path.parent.parent if path.parent.name == "checkpoints" else path
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
    if path != run:
        manifest.update(json.loads((path / "manifest.json").read_text(encoding="utf-8")))
    if manifest.get("pipeline") != PIPELINE:
        raise ValueError(f"Unsupported checkpoint pipeline at {path}")
    return config, manifest


def build_grip_policy(make_env, config, *, calibration=None):
    """Create the native-action policy used for supervised grip warm-up."""
    validate_config(config)
    vector = DummyVecEnv([lambda: Monitor(make_env())])
    policy = config["policy"]
    env = VecNormalize(vector, training=False, norm_obs=False, norm_reward=False, norm_obs_keys=["state"],
                       gamma=config["ppo"]["gamma"])
    try:
        raw = vector.envs[0].unwrapped
        if calibration is None:
            calibration = load_hand_calibration(raw, HAND_CALIBRATION)
        kwargs = native_policy_kwargs(raw, policy, calibration)
        model = LoggedPPO(
            ArmHandPolicy, env, **config["ppo"], use_sde=True,
            seed=config["seed"], device=config["device"], policy_kwargs=kwargs)
        torch.nn.init.zeros_(model.policy.action_net.weight)
        torch.nn.init.zeros_(model.policy.action_net.bias)
        with torch.no_grad():
            offset = np.repeat([policy["log_std_init"][key] - REFERENCE_LOG_STD[key]
                                for key in ("arm", "fingers")], 7)
            columns = np.asarray(INITIAL_LOG_STD) + offset
            model.policy.log_std.copy_(torch.as_tensor(columns, device=model.device).expand_as(model.policy.log_std))
            model.force_initial_std = (np.asarray(kwargs['mean_scale']) * np.exp(offset)).tolist()
        model.policy.reset_noise()
    except Exception:
        env.close()
        raise
    return model, env


def load_agent(output, make_env, device="cpu", *, training_config=None):
    """Restore a policy for replay or build its next rollout with the current training settings."""
    output = Path(output)
    vector = DummyVecEnv([lambda: Monitor(make_env())])
    try:
        env = VecNormalize.load(output / "normalization.pkl", vector)
        if training_config is not None and env.norm_obs:
            raise ValueError('Cannot resume placement PPO with normalized observations')
        env.training = False
        env.norm_reward = False
        ppo = training_config['ppo'] if training_config is not None else {}
        model = LoggedPPO.load(output / "policy.zip", env=env, device=device, **ppo)
        if training_config is not None:
            native = model.policy_kwargs['native_kwargs']
            architecture = dict(actor_layers=native['net_arch']['pi'], critic_layers=native['net_arch']['vf'],
                                activation_fn=native['activation_fn'].__name__.lower())
            for name, saved in architecture.items():
                requested = training_config['policy'][name]
                if saved != requested:
                    raise ValueError(f'Cannot resume with policy.{name}={requested}; checkpoint uses {saved}')
            # SB3 restores both the constructor arguments and the saved action buffer.
            native["mean_scale"] = action_scales(training_config["policy"])
            scale = model.policy.native.action_net.scale
            scale.copy_(scale.new_tensor(native["mean_scale"]))
            # Loading Adam restores its old group LR after SB3 builds the new schedules and buffer.
            update_learning_rate(model.policy.optimizer, ppo['learning_rate'])
            env.gamma = ppo['gamma']
        if model.device.type == 'cpu':
            # Match training's single-observation CPU path in evaluation/viewers.
            torch.set_num_threads(1)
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
        "native_helper": native_provenance(),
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


def restore_training_state(path, env):
    """Restore streams, not an incomplete physical episode or discarded rollout."""
    saved = torch.load(Path(path)/'training_state.pt', map_location='cpu', weights_only=True)
    torch.set_rng_state(saved['torch'])
    if saved['cuda'] is not None:
        torch.cuda.set_rng_state_all(saved['cuda'])
    random.setstate(saved['python'])
    state = saved['numpy']
    np.random.set_state((state['name'], state['keys'].numpy(), state['position'],
                         state['has_gauss'], state['cached']))
    for wrapped, state in zip(env.venv.envs, saved['environments']):
        if state is not None:
            raw = wrapped.unwrapped
            raw.np_random.bit_generator.state = state['rng']
            if state['episodes'] is not None:
                raw._episode = state['episodes']
    # VecEnv's pending seed must not overwrite the restored private scene stream.
    env.venv._reset_seeds()


def train(make_env, config, output=None, provenance=None, *, evaluation_cases, make_grip_env, config_paths=None):
    """Run training only when explicitly called; preserve settings and normalization.

    SB3 completes whole rollouts, so actual timesteps can exceed the requested
    budget by less than one rollout. Both counts are recorded, never conflated.
    """
    config = validate_config(config)
    from .force_learning import collect_grip_data, fit_grip_reference
    from .placement_training import initialize_placement_policy, save_grip_reference

    # Validate before creating a run or collecting any training data.
    with make_grip_env() as raw:
        calibration = load_hand_calibration(raw, HAND_CALIBRATION)

    if output is None:
        output = make_run_dir(config["experiment"])
    else:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
    provenance = {**(provenance or {}), "evaluation_case_sha256": digest(evaluation_cases)}
    manifest = {**provenance, "pipeline": PIPELINE, "experiment_name": config["experiment"]["name"], "run_id": output.name,
                "status": "running", "requested_timesteps": config["total_timesteps"],
                "grasp_source": "analytical", "actual_timesteps": 0}
    write_json(output / "configuration.json", config)
    write_json(output / "manifest.json", manifest)
    print(f"Training | seed {config['seed']} | {output}", flush=True)
    model = env = logger = None
    try:
        # Copy the selected YAML files, including comments, before training starts.
        # Resolved runtime settings (e.g. headless mode) remain in the manifest.
        if config_paths:
            (output / "configs").mkdir()
            for name, path in config_paths.items():
                copyfile(ROOT / path, output / "configs" / f"{name}.yaml")
            copyfile(HAND_CALIBRATION, output / "configs" / HAND_CALIBRATION.name)
        if config['resume']:
            checkpoint = policy_checkpoint(ROOT / config['resume'])
            checkpoint_metadata(checkpoint)
            try:
                parent = Path(relpath(checkpoint, output)).as_posix()
            except ValueError:  # Separate Windows drives have no relative path.
                parent = str(checkpoint)
            manifest.update(resumed_from=config['resume'], parent_checkpoint=parent)
            write_json(output / 'manifest.json', manifest)
            model, env = load_agent(checkpoint, make_env, config['device'], training_config=config)
            restore_training_state(checkpoint, env)
            manifest['start_timesteps'] = model.num_timesteps
            write_json(output / "manifest.json", manifest)
        else:
            grip = output / 'grip'
            grip.mkdir()
            force = config['force_learning']
            episodes = None
            if not force['reference']:
                with make_env(learned_force=False) as baseline:
                    episodes = collect_grip_data(baseline)
                torch.save(episodes, grip / 'effort.pt')
            model, env = build_grip_policy(make_grip_env, config, calibration=calibration)
            if episodes is not None:
                model.learning_rate = force['learning_rate']
                report = fit_grip_reference(model, episodes, epochs=force['pretrain_epochs'], patience=force['patience'],
                                            batch_size=config['ppo']['batch_size'], seed=config['seed'])
                write_json(output / 'force_pretraining.json', report)
            env.close()
            env = None
            model, env = initialize_placement_policy(make_env, model, config, episodes=episodes)
            del episodes
            save_grip_reference(grip / 'reference.pt', model.policy.native, config['policy'])
            manifest['grip_reference_sha256'] = sha256((grip / 'reference.pt').read_bytes()).hexdigest()
            write_json(output / 'manifest.json', manifest)
            if force['reference']:
                print(f"Loaded frozen grip reference | {force['reference']}", flush=True)
        logger = configure_logger(output, config["logging"], config["experiment"]["name"])
        model.set_logger(logger)
        callback = TrainingCallback(make_env, evaluation_cases, config, output)
        remaining = config['total_timesteps'] - model.num_timesteps
        if remaining <= 0:
            raise ValueError('total_timesteps must exceed the resumed checkpoint step')
        model.after_update = callback.after_update
        model.learn(remaining, reset_num_timesteps=model.num_timesteps == 0, callback=callback,
                    log_interval=config['logging']['every_rollouts'])
        final = callback.save_checkpoint("final")
        if callback.last_eval_step != model.num_timesteps:
            callback.num_timesteps = model.num_timesteps
            callback._evaluate(checkpoint=final)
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
    from .placement_env import PlacementEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rl.yaml")
    parser.add_argument("--environment", default="configs/environment.yaml")
    parser.add_argument("--controller", default="configs/controller.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    if config['device'] == 'cpu':
        # One small actor/critic on one environment: avoid a large thread pool
        # for every single-observation forward pass (matches the verified runs).
        torch.set_num_threads(1)
    environment, controller = load_yaml(args.environment), load_yaml(args.controller)
    environment = prepare_sampling(environment)
    validate_sampling_domain(environment)
    environment["viewer"]["mode"] = "off"
    evaluation_cases = prepare_cases(environment, config["validation"])

    def environment_for_policy(case=None, *, learned_force=True):
        return SeatedFeedbackEnv(environment, controller, config, case=case, learned_force=learned_force)

    train(environment_for_policy, config,
          provenance=training_provenance(environment, controller, config),
          make_grip_env=lambda: PlacementEnv(environment, controller, config, learned_force=False),
          evaluation_cases=evaluation_cases,
          config_paths={"environment": args.environment, "controller": args.controller, "rl": args.config})


if __name__ == "__main__":
    main()
