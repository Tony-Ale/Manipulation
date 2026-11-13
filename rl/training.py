"""Construct, explicitly train, and reload the residual PPO policy with SB3."""

import argparse
import json
import random
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import check_for_correct_spaces
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch
import numpy as np
from environment.model import ARM_NAMES

from environment.cases import prepare_sampling, validate_sampling_domain
from environment.config import ROOT, load_yaml, write_json
from .callbacks import TrainingCallback, save_policy_bundle
from .config import load_config, validate_config
from .logging import configure_logger
from .ppo import LoggedPPO
from .features import GeometryFeatures
from .force_policy import ForcePolicy
from .grasp_learning import GraspLearner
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
    geometry = config["observations"]["object_geometry"]
    env = VecNormalize(vector, norm_obs=settings["observations"], norm_reward=settings["rewards"],
                       clip_obs=settings["clip_observations"], gamma=config["ppo"]["gamma"],
                       norm_obs_keys=["state"] if geometry else None)
    # With both transforms off this wrapper is an identity; skip unused running
    # return statistics too. Policy optimization is independent of this flag.
    env.training = settings["observations"] or settings["rewards"]
    feature_kwargs = ({"features_extractor_class": GeometryFeatures,
                       "features_extractor_kwargs": {"point_layers": policy["point_layers"]}}
                      if geometry else {})
    try:
        force_kwargs = {}
        learned_force = config['observations']['acquisition']
        if learned_force:
            if settings['observations'] or not geometry:
                raise ValueError('Learned-force control requires raw state and geometry observations')
            from controller.acquisition import servo_parameters
            from controller.demonstration.pipeline import prepare_demonstration
            from environment.cases import prepare_sampling, sample_case
            from environment.scene import Scene
            raw = vector.envs[0].unwrapped
            scene = Scene(raw.environment_config, sample_case(raw.environment_config, config['seed']))
            lower, upper, gain, _, _, _ = servo_parameters(scene)
            demo = prepare_demonstration(raw.controller_config)
            # State progress describes the completed tick; the nominal command is
            # already prepared one controller tick ahead.
            release_progress = (demo.events['release']['start_seconds']-demo.times[0]-raw.dt)/np.ptp(demo.times)
            calibration = json.loads((ROOT/'assets/models/learned_force_grasp/calibration.json').read_text())
            native = dict(lower=lower.tolist(), upper=upper.tolist(), gain=gain.tolist(),
                friction=scene.model.dof_frictionloss[scene.joint_v[7:]].tolist())
            if any(not np.allclose(native[k], calibration['native_fingers'][k], rtol=0., atol=1e-8) for k in native):
                raise ValueError('The learned-force action calibration must be recomputed for this hand')
            force_kwargs = {key: calibration[key] for key in
                ('mean_scale', 'variance_epsilon', 'force_noise_gain', 'force_mean_gain', 'release_gain')}
            force_kwargs.update(native_fingers=native, release_progress=float(release_progress),
                                separate_task_features=config.get('force_learning') is not None,
                                learn_acquisition=(config.get('force_learning') or {}).get('learn_acquisition', False))
        model = LoggedPPO(ForcePolicy if learned_force else "MultiInputPolicy" if geometry else "MlpPolicy", env,
                    **config["ppo"], use_sde=learned_force, sde_sample_freq=calibration['sde_sample_freq'] if learned_force else -1,
                    seed=config["seed"], device=config["device"],
                    policy_kwargs={"net_arch": {"pi": policy["actor_layers"], "vf": policy["critic_layers"]},
                                   **feature_kwargs,
                                   **force_kwargs,
                                   "activation_fn": ACTIVATIONS[policy["activation_fn"]],
                                   "log_std_init": policy["log_std_init"]["fingers"],
                                   "ortho_init": policy["ortho_init"],
                                   "optimizer_class": torch.optim.Adam,
                                   # Empty kwargs retain Adam defaults; SB3 otherwise overrides eps.
                                   "optimizer_kwargs": {}})
        torch.nn.init.zeros_(model.policy.action_net.weight)
        torch.nn.init.zeros_(model.policy.action_net.bias)
        with torch.no_grad():
            if learned_force:
                offset = np.r_[
                    np.full(7, policy['log_std_init']['arm']-calibration['reference_log_std']['arm']),
                    np.full(7, policy['log_std_init']['fingers']-calibration['reference_log_std']['fingers'])]
                columns = np.asarray(calibration['initial_log_std'])+offset
                model.policy.log_std.copy_(torch.as_tensor(columns, device=model.device).expand_as(model.policy.log_std))
                # Force pretraining recalibrates latent-dependent gSDE noise;
                # retain the user's exploration offset in physical action units.
                model.force_initial_std = (np.asarray(calibration['mean_scale'])*np.exp(offset)).tolist()
            else:
                model.policy.log_std[:len(ARM_NAMES)].fill_(policy["log_std_init"]["arm"])
        if learned_force:
            model.policy.reset_noise()  # Cached SDE samples must use the installed calibration.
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
        if model.device.type == 'cpu':
            # Match training's single-observation CPU path in evaluation/viewers.
            torch.set_num_threads(1)
        generator_path = output/'grasp_generator.pt'
        if isinstance(model.policy, ForcePolicy):
            saved = torch.load(generator_path, map_location='cpu', weights_only=True)
            from controller.grasp_network import Generator
            model.grasp_generator = Generator(saved['config']).eval()
            model.grasp_generator.load_state_dict(saved['state'])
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


def prepare_generator(learner, make_baseline_env, output, seed, *, collect_force=False):
    """Collect new successful episodes, then pretrain; persist each finished unit.

    A failed/interrupted physical episode is retried on resume. Completed episodes
    and completed supervised minibatches are never collected or optimized twice.
    """
    path = Path(output) / 'bootstrap' / 'grasp_generator.pt'
    settings = learner.config
    force_path = path.parent/'force_teacher.pt'
    force_episodes = (torch.load(force_path, weights_only=True)[:learner.baseline_attempts]
                      if collect_force and force_path.exists() else [])
    if learner.phase == 'collection':
        if make_baseline_env is None:
            raise ValueError('Baseline collection requires a fresh analytical environment')
        env = make_baseline_env()
        try:
            families = getattr(env, 'environment_config', {}).get('objects', {}).get('types', [])
            quotas = {family: settings['baseline_successes']//len(families) + (i < settings['baseline_successes']%len(families))
                      for i, family in enumerate(families)}
            learner.save(path)
            while learner.baseline_successes < settings['baseline_successes']:
                if learner.baseline_attempts >= settings['baseline_max_episodes']:
                    raise RuntimeError(f'Baseline collection reached its episode limit with '
                        f'{learner.baseline_successes}/{settings["baseline_successes"]} usable successes; '
                        f'resume data saved at {path}')
                # A private, index-addressed seed stream survives interruption and
                # never consumes the fresh PPO environment's scene stream.
                episode_seed = int(np.random.SeedSequence(
                    [seed, 0x46524345, learner.baseline_attempts]).generate_state(1)[0])
                if families:
                    from environment.cases import prepare_sampling, sample_case
                    counts = Counter(r['family'] for r in learner.records if r is not None)
                    domain = deepcopy(env.environment_config)
                    domain['objects']['types'] = [f for f in families if counts[f] < quotas[f]]
                    env.fixed_case = sample_case(domain, episode_seed)
                observation, _ = env.reset(seed=episode_seed)
                margin = settings.get('opening_clearance')
                label_scene = None
                opening_valid = True
                if margin is not None and env.plan_available:
                    from controller.grasp_posture import private_scene
                    from .grasp_learning import opening_pose_valid
                    grasp = env.controller.plan.grasp
                    opening_valid = opening_pose_valid(env.scene, grasp['pose'], grasp['opening'], margin)
                    if opening_valid:
                        label_scene = private_scene(env.scene, env.scene.data)
                if collect_force:
                    from .force_learning import teacher_episode
                    if opening_valid:
                        info, row = teacher_episode(env, observation)
                    else:
                        info = dict(success=False, case=env.case)
                        row = dict(success=False, samples=[], seed=env.case['seed'], family=env.case['object_type'])
                    if not row['success']:
                        row['samples'] = []  # Failed episodes cannot teach the supervised effort branch.
                    force_episodes.append(row)
                    temporary = force_path.with_suffix('.tmp')
                    torch.save(force_episodes, temporary)
                    temporary.replace(force_path)
                else:
                    done = not opening_valid
                    if done:
                        info = dict(success=False, case=env.case)
                    while not done:
                        _, _, terminated, truncated, info = env.step(np.zeros(14, dtype=np.float32))
                        done = terminated or truncated
                example = info.get('grasp_example')
                if example is not None and info.get('success', False) and label_scene is not None:
                    from .grasp_learning import opening_label_valid
                    if not opening_label_valid(label_scene, example[2], env.controller_config['ik'], margin):
                        example = None
                if info.get('success', False) and example is not None:
                    case = info.get('case')
                    record = None if case is None else dict(seed=case['seed'], family=case['object_type'], source='baseline')
                    learner.complete(example, True, record=record)
                    learner.baseline_successes += 1
                learner.baseline_attempts += 1
                learner.save(path)
                print(f'Grasp baseline collection: {learner.baseline_successes}/'
                      f'{settings["baseline_successes"]} usable successes, '
                      f'{learner.baseline_attempts} episodes', flush=True)
        finally:
            env.close()
        learner.phase = 'pretraining'
        learner.save(path)
    if learner.phase == 'pretraining':
        def progress():
            # Match the experiment's reporting cadence. Serializing the replay
            # and Adam state every epoch would add thousands of disk writes.
            if learner.pretrain_epochs % 100 == 0 or learner.pretrain_epochs == settings['pretrain_epochs']:
                learner.save(path)
                print(f'Grasp pretraining: epoch {learner.pretrain_epochs}/'
                      f'{settings["pretrain_epochs"]}', flush=True)
        if settings.get('early_stopping') is not None:
            learner.fit(checkpoint=lambda: learner.save(path))
        else:
            learner.update(settings['pretrain_epochs']-learner.pretrain_epochs, checkpoint=progress)
        learner.finish_pretraining()
        learner.phase = 'ready'
        learner.save(path)
    return path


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


def train(make_env, config, output=None, provenance=None, *, make_eval_env, evaluation_cases,
          config_paths=None, grasp_learner=None, make_baseline_env=None, make_teacher_env=None,
          make_collection_env=None):
    """Run training only when explicitly called; preserve settings and normalization.

    SB3 completes whole rollouts, so actual timesteps can exceed the requested
    budget by less than one rollout. Both counts are recorded, never conflated.
    """
    validate_config(config)
    if config['observations']['acquisition'] and grasp_learner is None:
        raise ValueError('Learned-force training requires the success-only grasp learner')
    force_settings = config.get('force_learning') if config['observations']['acquisition'] else None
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
            if config['observations']['acquisition']:
                copyfile(ROOT/'assets/models/learned_force_grasp/calibration.json',
                         output/'configs/force_calibration.json')
        resume = config['grasp_generator']['resume']
        resume_path = None if resume is None else ROOT / resume
        if grasp_learner is not None:
            if resume_path is not None:
                grasp_learner.load(resume_path/'grasp_generator.pt' if resume_path.is_dir() else resume_path)
            if grasp_learner.phase != 'ppo':
                prepare_generator(grasp_learner, make_collection_env, output, config['seed'],
                                  collect_force=force_settings is not None)
        if grasp_learner is not None and grasp_learner.phase == 'ppo':
            if resume_path is None or not resume_path.is_dir():
                raise ValueError('PPO resumption requires a complete paired checkpoint directory')
            completion = json.loads((resume_path/'manifest.json').read_text())
            if completion['status'] != 'complete':
                raise ValueError('Cannot resume an incomplete PPO checkpoint')
            model, env = load_agent(resume_path, make_env, config['device'])
            env.training = bool(env.norm_obs or env.norm_reward)
            env.norm_reward = config['normalization']['rewards']
            restore_training_state(resume_path, env)
        else:
            model, env = build_agent(make_env, config)
            force = force_settings
            if force is not None:
                from .force_learning import fit_force
                (output/'bootstrap').mkdir(exist_ok=True)
                data = output/'bootstrap/force_teacher.pt'
                if not data.exists() and resume_path is not None:
                    source = resume_path.parent/'force_teacher.pt'
                    if source.exists():
                        copyfile(source, data)
                if not data.exists():
                    raise ValueError('Fresh learned-force PPO needs fresh baseline effort data; use resume: null')
                grasp_learner.save(output/'bootstrap/grasp_generator.pt')
                requested_rate = model.learning_rate
                model.learning_rate = force.get('learning_rate', 3e-4)
                try:
                    episodes = [e for e in torch.load(data, weights_only=True) if e['success'] and e['samples']]
                    report = fit_force(model, episodes,
                        epochs=force['pretrain_epochs'], patience=force['patience'],
                        batch_size=config['ppo']['batch_size'], seed=config['seed'])
                finally:
                    model.learning_rate = requested_rate
                model.policy.set_learning_stage('force')
                write_json(output/'bootstrap/force_pretraining.json', report)
                model.force_training_steps = force['steps']
        if grasp_learner is not None:
            model.grasp_learner = grasp_learner
            model.grasp_generator = grasp_learner.network
            grasp_learner.phase = 'ppo'
            # The generator has its own paired checkpoint; SB3 must not embed
            # the Python learner/buffer in policy.zip as a second data archive.
        model.run_output = output
        logger = configure_logger(output, config["logging"], config["experiment"]["name"])
        model.set_logger(logger)
        callback = TrainingCallback(make_eval_env, evaluation_cases, config, output,
                                    make_baseline_env=make_baseline_env, make_teacher_env=make_teacher_env)
        remaining = config['total_timesteps'] - model.num_timesteps
        if remaining <= 0:
            raise ValueError('total_timesteps must exceed the resumed checkpoint step')
        model.learn(total_timesteps=remaining, callback=callback,
                    reset_num_timesteps=model.num_timesteps == 0,
                    log_interval=config["logging"]["every_rollouts"])
        if grasp_learner is not None:
            model.update_grasp_generator(final=True)
        # Final includes the last optimizer update; a periodic save at this step
        # may precede it, so keep distinct names inside the same checkpoint folder.
        final = output / "checkpoints" / f"final_step_{model.num_timesteps:09d}"
        save_policy_bundle(model, env, final, "final")
        if grasp_learner is not None and getattr(callback, 'last_eval_step', None) != config['total_timesteps']:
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
    from .env import ResidualEnv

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
    evaluation_cases = prepare_validation_cases(environment, config)
    learner = GraspLearner(config['grasp_generator'], config['seed'])
    source = config['grasp_generator'].get('source', 'analytical')
    fallback = source == 'neural_with_analytical_fallback'
    if fallback and not controller.get('planning_checks', True):
        raise ValueError('Analytical fallback requires planning_checks: true')
    output = train(lambda: ResidualEnv(environment, controller, config, collect_grasps=True,
                   grasp_network=None if source == 'analytical' else learner.network,
                   grasp_fallback=fallback), config,
                   provenance=training_provenance(environment, controller, config),
                   make_eval_env=lambda case: ResidualEnv(environment, controller, config, case=case,
                                                         grasp_network=learner.network),
                   make_collection_env=lambda: ResidualEnv(environment, {**controller, 'analytical_placement_search': True}, config,
                                                          collect_grasps=True, learned_force=False),
                   grasp_learner=learner,
                   evaluation_cases=evaluation_cases,
                   config_paths={"environment": args.environment, "controller": args.controller,
                                 "rl": args.config})
    print(f"Training seed {config['seed']}: {output}", flush=True)


if __name__ == "__main__":
    main()
