"""Step-based progress, validation and checkpoints, isolated from training state."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import random
import csv
from collections import Counter
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
import torch

from environment.config import write_json
from .evaluate import rollout, summarize
from .logging import record_evaluation
from .splits import digest
from .records import record_episode, record_summary


@contextmanager
def isolated_randomness():
    """Restore training's global RNG streams even if evaluation or saving fails.

    Scene generation has its own Generator. This additionally isolates incidental
    library draws; evaluation never resets or steps the training environment.
    """
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def observation_normalizer(normalized):
    """Snapshot SB3's selected Box/Dict transforms without a live environment.

    This matches VecNormalize.normalize_obs, but uses copied statistics for the
    entire validation sweep. Neither observation nor reward statistics update.
    """
    enabled, clip, epsilon = normalized.norm_obs, normalized.clip_obs, normalized.epsilon
    statistics = deepcopy(normalized.obs_rms) if enabled else None

    def normalize(observation):
        result = deepcopy(observation)
        if enabled:
            if isinstance(result, dict):
                for key, rms in statistics.items():
                    result[key] = np.clip((result[key] - rms.mean) / np.sqrt(rms.var + epsilon),
                                          -clip, clip).astype(np.float32)
            else:
                result = np.clip((result - statistics.mean) / np.sqrt(statistics.var + epsilon),
                                 -clip, clip).astype(np.float32)
        return result

    return normalize


def save_policy_bundle(model, normalizer, path, kind):
    """Save both optimizers/replay; resumption starts a new physical episode."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    manifest = {"kind": kind, "status": "saving",
                "actual_timesteps": int(model.num_timesteps), "optimizer_updates": int(model._n_updates)}
    write_json(path / "manifest.json", manifest)
    try:
        from .force_policy import ForcePolicy
        learner = getattr(model, 'grasp_learner', None)
        if isinstance(model.policy, ForcePolicy) and learner is None:
            raise ValueError('A learned-force training checkpoint requires its paired grasp learner')
        model.save(path / "policy")
        normalizer.save(path / "normalization.pkl")
        if learner is not None:
            learner.save(path / 'grasp_generator.pt')
            manifest['grasp_samples'] = learner.samples
            manifest['grasp_updates'] = learner.updates
        numpy_state = np.random.get_state()
        environments = []
        for wrapped in normalizer.venv.envs:
            raw = wrapped.unwrapped
            generator = getattr(raw, '_np_random', None)
            environments.append(None if generator is None else dict(
                rng=generator.bit_generator.state, episodes=getattr(raw, '_episode', None)))
        torch.save(dict(torch=torch.get_rng_state(), python=random.getstate(),
                        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
                        numpy=dict(name=numpy_state[0], keys=torch.from_numpy(numpy_state[1]),
                                   position=numpy_state[2], has_gauss=numpy_state[3], cached=numpy_state[4]),
                        environments=environments), path/'training_state.pt')
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(path / "manifest.json", manifest)
    return path


class TrainingCallback(BaseCallback):
    """Report progress, evaluate fixed scenes and save checkpoints at independent intervals.

    SB3's ordinary EvalCallback selects by reward. Here best means highest actual
    success rate, including planning failures, among periodic evaluations. Ties
    retain the earlier checkpoint; final held-out cases are never used here.
    """

    def __init__(self, make_eval_env, cases, config, output, *, make_baseline_env=None,
                 make_teacher_env=None):
        super().__init__()
        if len(cases) != config["validation"]["episodes"]:
            raise ValueError("Validation case count must match validation.episodes")
        self.make_eval_env = make_eval_env
        self.make_baseline_env = make_baseline_env
        self.make_teacher_env = make_teacher_env
        self.cases, self.config = deepcopy(cases), deepcopy(config)
        self.output = Path(output)
        self.case_hash = digest(self.cases)
        self.eval_interval = config["validation"]["every_steps"]
        self.checkpoint_interval = config["checkpoint_every_steps"]
        self.progress_interval = config["progress_every_steps"]
        self.baseline = None
        self.grasp_counts = Counter()
        self.best_success = -np.inf

    def _init_callback(self):
        """Freeze validation inputs before the first training transition."""
        self.output.mkdir(parents=True, exist_ok=True)
        self.next_eval = (self.model.num_timesteps // self.eval_interval + 1) * self.eval_interval
        self.next_checkpoint = (self.model.num_timesteps // self.checkpoint_interval + 1) * self.checkpoint_interval

    def _on_training_start(self):
        """Time the training loop; display its full-rollout target without changing the budget."""
        self.started_at = time.perf_counter()
        self.initial_steps = self.num_timesteps
        rollout_steps = self.model.n_steps * self.training_env.num_envs
        remaining = max(0, self.model._total_timesteps - self.initial_steps)
        self.target_steps = self.initial_steps + ((remaining + rollout_steps - 1) // rollout_steps) * rollout_steps
        self.next_progress = (self.num_timesteps // self.progress_interval + 1) * self.progress_interval
        self.episode_reward, self.episode_steps, self.episode_done = 0., 0, False
        self.episode_success_bonus, self.episode_shaping, self.episode_collision = 0., 0., 0.
        self.episode_secure_grasp, self.episode_contact_loss = 0., 0.
        self.episode_slip = 0.
        self.episode_tilt = 0.
        self.has_tilt = False
        self.last_episode = None
        if self.target_steps != self.model._total_timesteps:
            print(f"Training target: {self.target_steps} steps "
                  f"(requested {self.model._total_timesteps}; PPO completes whole rollouts).", flush=True)

    def _record_episode(self):
        """Track raw reward components; terminal totals survive until the next episode's first step."""
        if self.episode_done:
            self.episode_reward, self.episode_steps = 0., 0
            self.episode_success_bonus, self.episode_shaping, self.episode_collision = 0., 0., 0.
            self.episode_secure_grasp, self.episode_contact_loss = 0., 0.
            self.episode_slip = 0.
            self.episode_tilt = 0.
            self.has_tilt = False
        # VecNormalize preserves raw rewards even when reward normalization is enabled.
        # DummyVecEnv already reset a finished episode, so do not read its live counters.
        self.episode_reward += float(self.training_env.get_original_reward()[0])
        self.episode_steps += 1
        self.episode_done = bool(self.locals["dones"][0])
        info = self.locals.get("infos", [{}])[0]
        terms = info.get("reward_terms")
        # These means cover transitions/completed episodes since the last logger dump.
        # Success rate, not either component's magnitude, remains the selection metric.
        if terms is not None:
            self.episode_success_bonus += float(terms["success"])
            self.episode_shaping += float(terms["shaping"])
            self.episode_collision += float(terms.get("collision", 0.))
            self.episode_secure_grasp += float(terms.get('secure_grasp', 0.))
            self.episode_contact_loss += float(terms.get('contact_loss', 0.))
            self.episode_slip += float(terms.get('slip', 0.))
            if 'tilt' in terms:
                self.episode_tilt += float(terms['tilt'])
                self.has_tilt = True
                self.logger.record_mean('reward/tilt_cost_mean', float(terms['tilt']))
            self.logger.record_mean("reward/potential_mean", float(terms["potential"]))
            self.logger.record_mean("reward/collision_cost_mean", float(terms.get("collision", 0.)))
            self.logger.record_mean('reward/secure_grasp_mean', float(terms.get('secure_grasp', 0.)))
            self.logger.record_mean('reward/contact_loss_mean', float(terms.get('contact_loss', 0.)))
            self.logger.record_mean('reward/slip_cost_mean', float(terms.get('slip', 0.)))
            if self.episode_done:
                self.logger.record_mean("rollout/success_bonus_mean", self.episode_success_bonus)
                self.logger.record_mean("rollout/shaping_return_mean", self.episode_shaping)
                self.logger.record_mean("rollout/collision_return_mean", self.episode_collision)
                self.logger.record_mean('rollout/secure_grasp_return_mean', self.episode_secure_grasp)
                self.logger.record_mean('rollout/contact_loss_return_mean', self.episode_contact_loss)
                self.logger.record_mean('rollout/slip_return_mean', self.episode_slip)
                if self.has_tilt:
                    self.logger.record_mean('rollout/tilt_return_mean', self.episode_tilt)
                self.logger.record_mean("rollout/collision_seconds_mean", float(info.get("collision_seconds", 0.)))
        for name, score in info.get("stage_scores", {}).items():
            self.logger.record_mean(f"reward/{name}_score_mean", float(score))
        if self.episode_done:
            self.last_episode = {"reward": self.episode_reward, "steps": self.episode_steps,
                                 "success_bonus": self.episode_success_bonus,
                                 "shaping": self.episode_shaping, "collision": self.episode_collision,
                                 "secure_grasp": self.episode_secure_grasp, "contact_loss": self.episode_contact_loss,
                                 "slip": self.episode_slip}
            if self.has_tilt:
                self.last_episode['tilt'] = self.episode_tilt

    def _print_progress(self):
        """Log and print wall-clock throughput and ETA, including evaluation pauses."""
        elapsed = time.perf_counter() - self.started_at
        completed = self.num_timesteps - self.initial_steps
        rate = completed / elapsed if elapsed > 0 else 0.
        remaining = max(0, self.target_steps - self.num_timesteps)
        if remaining == 0:
            eta = "0.0 min"
        else:
            eta = f"{remaining / rate / 60:.1f} min" if rate > 0 else "unknown"
        if np.isfinite(rate):
            self.logger.record("time/steps_per_second", rate)
        if remaining == 0 or rate > 0:
            eta_seconds = remaining / rate if remaining else 0.
            if np.isfinite(eta_seconds):
                self.logger.record("time/eta_seconds", eta_seconds)
        stats = getattr(self.model, "optimization_stats", None)
        optimization = "PPO last update: N/A | KL early-stop rate: N/A | skipped optimizer steps: N/A"
        if stats is not None:
            optimization = (
                f"PPO last update: {stats['actual']}/{stats['planned']} optimizer steps | "
                f"KL early-stop rate: {stats['early_stop_percent']:.1f}% cumulative | "
                f"skipped optimizer steps: {stats['skipped_percent']:.1f}% cumulative")
        stage = getattr(self.model.policy, 'learning_stage', None)
        if stage is not None:
            optimization += f" | learning stage: {stage}"
        episode = "last episode: N/A"
        if self.last_episode is not None:
            last = self.last_episode
            episode = (f"last episode reward {last['reward']:.2f}, episode steps {last['steps']}, "
                       f"success bonus {last['success_bonus']:.2f}, shaping {last['shaping']:.2f}")
            if self.config["reward"]["collision_weight"]:
                episode += f", collision {last['collision']:.2f}"
            if self.config['reward']['secure_grasp_weight']:
                episode += f", secure grasp {last['secure_grasp']:.4f}"
            if self.config['reward']['contact_loss_weight']:
                episode += f", contact loss {last['contact_loss']:.4f}"
                episode += f", slip {last['slip']:.4f}"
            if 'tilt' in last:
                episode += f", tilt {last['tilt']:.4f}"
        print(f"Training progress: {self.num_timesteps}/{self.target_steps} steps, {episode}, "
              f"{rate:.2f} steps/s, ETA {eta}, "
              f"{optimization}" + self._grasp_progress(), flush=True)

    def _grasp_progress(self):
        counts = self.grasp_counts
        attempts = counts['all', 'neural'] + counts['all', 'fallback']
        learner = getattr(self.model, 'grasp_learner', None)
        if not counts['all', 'episodes'] or learner is None:
            return ''
        source = (f"grasp fallback {counts['all', 'fallback']}/{attempts}" if attempts else
                  f"analytical grasps {counts['all', 'analytical']}")
        return (f", {source}, "
                f"labels accepted {counts['all', 'label', 'accepted']}/{counts['all', 'episodes']}, "
                f"replay {len(learner.buffer)}, generator updates {learner.online_blocks}")

    def _on_training_end(self):
        """Report the final partial interval after PPO's last optimizer update."""
        self._print_progress()

    def _save_checkpoint(self, kind="periodic"):
        """Count training transitions, not validation steps or optimizer iterations."""
        path = self.output / "checkpoints" / f"step_{self.num_timesteps:09d}"
        # Saving precedes evaluation at coincident intervals: reuse that bundle.
        if kind == "best" and path.exists():
            return path
        with isolated_randomness():
            return save_policy_bundle(self.model, self.model.get_vec_normalize_env(), path,
                                      kind)

    def _evaluate(self, checkpoint=None):
        """Pause collection; evaluate a deterministic actor using frozen normalization."""
        with isolated_randomness():
            was_training = self.model.policy.training
            try:
                normalize = observation_normalizer(self.model.get_vec_normalize_env())

                def predict(observation):
                    return self.model.predict(normalize(observation), deterministic=True)[0]

                # Reference comparisons are explicit. Ordinary training scores
                # only its policy, without another analytical grasp search.
                if self.make_baseline_env is not None and self.baseline is None:
                    self.baseline = []
                rows = []
                directory = self.output / "evaluations"
                for index, case in enumerate(self.cases):
                    row = {"case": case, "policies": {}}
                    if self.baseline is not None:
                        if index == len(self.baseline):
                            self.baseline.append(rollout(self.make_baseline_env, case))
                        row['baseline'] = self.baseline[index]
                    row['policies']['current'] = rollout(self.make_eval_env, case, predict)
                    if self.make_teacher_env is not None:
                        row['policies']['analytical_teacher'] = rollout(self.make_teacher_env, case, predict)
                    rows.append(row)
                    record_episode(directory, self.num_timesteps, row)
                result = {"training_steps": self.num_timesteps, "case_sha256": self.case_hash,
                          **summarize(rows), "cases": rows}
                record_summary(directory, self.num_timesteps, result)
                score = result["policies"]["current"]["success_rate"]
                current = result["policies"]["current"]
                metrics = {
                    "eval/success_rate": score,
                    "eval/planning_failures": current["planning_failures"],
                }
                message = (f"Evaluation at {self.num_timesteps} steps: "
                           f"PPO success {current['successes']}/{current['count']} ({score:.1%})")
                if 'baseline' in result:
                    baseline = result['baseline']
                    metrics.update({'eval/baseline_success_rate': baseline['success_rate'],
                                    'eval/paired_improvement': current['paired_improvement']})
                    message += (f", baseline success {baseline['successes']}/{baseline['count']} "
                                f"({baseline['success_rate']:.1%})")
                record_evaluation(self.logger, metrics, self.num_timesteps)
                print(message, flush=True)
                if self.make_teacher_env is not None:
                    teacher = result['policies']['analytical_teacher']
                    self.logger.record('eval/analytical_teacher_success_rate', teacher['success_rate'])
                    print(f"Same PPO with analytical grasps: {teacher['successes']}/{teacher['count']} "
                          f"({teacher['success_rate']:.1%})", flush=True)
                if score > self.best_success:
                    path = Path(checkpoint) if checkpoint is not None else self._save_checkpoint("best")
                    write_json(self.output / "best.json", {"path": path.relative_to(self.output).as_posix(),
                               "training_steps": self.num_timesteps, "success_rate": score})
                    self.best_success = score
                self.last_eval_step = self.num_timesteps
                return result
            finally:
                # predict() switches policy to evaluation mode; restore the caller's mode.
                self.model.policy.set_training_mode(was_training)

    def _record_grasp(self, info):
        """One compact row per episode; no physics queries or replay."""
        source = info.get('grasp_source')
        if source is None:
            return
        family = info['case']['object_type']
        acquired, success = bool(info.get('acquired')), bool(info.get('success'))
        label = info.get('grasp_label', 'not_collected')
        counts = self.grasp_counts
        for scope in ('all', family):
            counts[scope, 'episodes'] += 1
            counts[scope, source] += 1
            counts[scope, source, 'plan'] += bool(info['plan_available'])
            counts[scope, source, 'acquired'] += acquired
            counts[scope, source, 'success'] += success
            rank = info.get('neural_proposal_rank')
            counts[scope, 'alternate_neural_plans'] += bool(source == 'neural' and rank is not None and rank > 1)
            if counts[scope, 'neural', 'plan']:
                self.logger.record(f'grasp/{scope}/alternate_neural_plan_rate',
                    counts[scope, 'alternate_neural_plans']/counts[scope, 'neural', 'plan'])
            counts[scope, 'label', label] += 1
            attempts = counts[scope, 'neural'] + counts[scope, 'fallback']
            if attempts:
                self.logger.record(f'grasp/{scope}/fallback_rate', counts[scope, 'fallback']/attempts)
                self.logger.record(f'grasp/{scope}/neural_plan_acceptance_rate',
                                   counts[scope, 'neural', 'plan']/attempts)
            for kind in ('neural', 'fallback', 'analytical'):
                total = counts[scope, kind]
                if total:
                    self.logger.record(f'grasp/{scope}/{kind}_episodes', total)
                    for outcome in ('plan', 'acquired', 'success'):
                        self.logger.record(f'grasp/{scope}/{kind}_{outcome}_rate', counts[scope, kind, outcome]/total)
            self.logger.record(f'grasp/{scope}/labels_{label}', counts[scope, 'label', label])
        row = dict(step=self.num_timesteps, seed=info['case']['seed'], object_type=family,
                   source=source, plan_available=info['plan_available'], acquired=acquired,
                   success=success, label=label, fallback_reason=info.get('grasp_fallback_reason', ''))
        path = self.output/'grasp_episodes.csv'
        header = not path.exists()
        with path.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if header:
                writer.writeheader()
            writer.writerow(row)

    def _on_step(self):
        """At coincident intervals, save first, evaluate second, then report progress."""
        learner = getattr(self.model, 'grasp_learner', None)
        if learner is not None:
            for done, info in zip(self.locals['dones'], self.locals['infos']):
                if done:
                    self._record_grasp(info)
                    case = info.get('case')
                    record = None if case is None else dict(seed=case['seed'], family=case['object_type'], source='ppo')
                    learner.episode_completed(info.pop('grasp_example', None), info.get('success', False), record=record)
        self._record_episode()
        if self.num_timesteps >= self.next_checkpoint:
            self._save_checkpoint()
            self.next_checkpoint = (self.num_timesteps // self.checkpoint_interval + 1) * self.checkpoint_interval
        if self.num_timesteps >= self.next_eval and (
                learner is None or self.next_eval < self.model._total_timesteps
                or learner.config.get('refresh_step') is not None):
            self._evaluate()
            self.next_eval = (self.num_timesteps // self.eval_interval + 1) * self.eval_interval
        # Print after evaluation/saving so their time is included. The final line
        # belongs to on_training_end, after the last optimizer update has finished.
        if self.num_timesteps >= self.next_progress and self.num_timesteps < self.target_steps:
            self._print_progress()
            self.next_progress = (self.num_timesteps // self.progress_interval + 1) * self.progress_interval
        return True
