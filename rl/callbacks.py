"""Step-based progress, validation and checkpoints, isolated from training state."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import random
from collections import Counter, deque
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
import torch

from environment.config import write_json
from .evaluate import format_eval_result, rollout, summarize
from .logging import record_evaluation
from .splits import digest
from .records import append_rows, record_episode, record_summary


REWARD_COMPONENTS = ("success", "shaping", "collision", "secure_grasp", "contact_loss", "slip",
                     "dense_progress", "execution_failure")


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


def save_policy_bundle(model, normalizer, path, kind):
    """Save policy, optimizer, normalization and random streams for the next rollout."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    manifest = {"kind": kind, "status": "saving", "actual_timesteps": int(model.num_timesteps),
                "ppo_epochs": int(model._n_updates), "ppo_optimizer_steps": model.optimizer_steps}
    write_json(path / "manifest.json", manifest)
    try:
        model.save(path / "policy")
        normalizer.save(path / "normalization.pkl")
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

    def __init__(self, make_eval_env, cases, config, output):
        super().__init__()
        if not cases:
            raise ValueError("Validation needs at least one scene")
        if len(cases) != config["validation"]["episodes"]:
            raise ValueError("Validation case count must match validation.episodes")
        self.make_eval_env = make_eval_env
        self.cases = deepcopy(cases)
        self.output = Path(output)
        self.case_hash = digest(self.cases)
        self.eval_interval = config["validation"]["every_steps"]
        self.checkpoint_interval = config["checkpoint_every_steps"]
        self.progress_interval = config["progress_every_steps"]
        self.last_eval_step = None
        self.last_checkpoint = None
        self.grasp_counts = Counter()
        self.recent_successes = deque(maxlen=100)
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
        self.episode_reward, self.episode_done = 0., False
        self.episode_terms = dict.fromkeys(REWARD_COMPONENTS, 0.)
        if self.target_steps != self.model._total_timesteps:
            print(f"PPO target {self.target_steps:,} steps "
                  f"({self.model._total_timesteps:,} requested, rounded to a rollout).", flush=True)

    def _record_episode(self):
        """Track raw reward components; terminal totals survive until the next episode's first step."""
        if self.episode_done:
            self.episode_reward = 0.
            self.episode_terms = dict.fromkeys(REWARD_COMPONENTS, 0.)
        # VecNormalize preserves raw rewards even when reward normalization is enabled.
        # DummyVecEnv already reset a finished episode, so do not read its live counters.
        self.episode_reward += float(self.training_env.get_original_reward()[0])
        self.episode_done = bool(self.locals["dones"][0])
        info = self.locals.get("infos", [{}])[0]
        terms = info.get("reward_terms")
        # These means cover transitions/completed episodes since the last logger dump.
        # Success rate, not either component's magnitude, remains the selection metric.
        if terms is not None:
            for name in REWARD_COMPONENTS:
                self.episode_terms[name] += float(terms.get(name, 0.))
            self.logger.record_mean("reward/potential_mean", float(terms["potential"]))
            self.logger.record_mean("reward/collision_cost_mean", float(terms.get("collision", 0.)))
            self.logger.record_mean('reward/secure_grasp_mean', float(terms.get('secure_grasp', 0.)))
            self.logger.record_mean('reward/contact_loss_mean', float(terms.get('contact_loss', 0.)))
            self.logger.record_mean('reward/slip_cost_mean', float(terms.get('slip', 0.)))
            self.logger.record_mean('reward/dense_progress_mean', float(terms.get('dense_progress', 0.)))
            self.logger.record_mean('reward/execution_failure_mean', float(terms.get('execution_failure', 0.)))
            if self.episode_done:
                for name, total in self.episode_terms.items():
                    metric = "success_bonus" if name == "success" else f"{name}_return"
                    self.logger.record_mean(f"rollout/{metric}_mean", total)
                self.logger.record_mean("rollout/collision_seconds_mean", float(info.get("collision_seconds", 0.)))
        for name, score in info.get("stage_scores", {}).items():
            self.logger.record_mean(f"reward/{name}_score_mean", float(score))
        if self.episode_done:
            self.logger.record_mean("rollout/raw_return_mean", self.episode_reward)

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
        count = len(self.recent_successes)
        success = f"{sum(self.recent_successes)}/{count} recent successes" if count else "no completed episodes"
        kl = self.logger.name_to_value.get("train/approx_kl")
        kl_text = f" | KL {kl:.4g}" if kl is not None else ""
        print(f"PPO {self.num_timesteps:,}/{self.target_steps:,} | {success}{kl_text} | "
              f"{rate:.1f} steps/s | ETA {eta}", flush=True)

    def _on_training_end(self):
        """Report the final partial interval after PPO's last optimizer update."""
        self._print_progress()

    def save_checkpoint(self, kind):
        """Reuse the completed milestone bundle when it is also the final update."""
        step = self.model.num_timesteps
        if self.last_checkpoint is not None and self.last_checkpoint[0] == step:
            return self.last_checkpoint[1]
        prefix = "final_step" if kind == "final" else "step"
        path = self.output / "checkpoints" / f"{prefix}_{step:09d}"
        with isolated_randomness():
            save_policy_bundle(self.model, self.model.get_vec_normalize_env(), path, kind)
        self.last_checkpoint = step, path
        print(f"Saved checkpoint {path.name}", flush=True)
        return path

    def _evaluate(self, checkpoint):
        """Pause collection; evaluate a deterministic actor using frozen normalization."""
        with isolated_randomness():
            was_training = self.model.policy.training
            try:
                def predict(observation):
                    return self.model.predict(observation, deterministic=True)[0]

                rows = []
                directory = self.output / "evaluations"
                for case in self.cases:
                    row = {"case": case, "policies": {"current": rollout(self.make_eval_env, case, predict)}}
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
                record_evaluation(self.logger, metrics, self.num_timesteps)
                print(f"Validation at {self.num_timesteps:,} | {format_eval_result(result, 'current')}", flush=True)
                if score > self.best_success:
                    path = Path(checkpoint)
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
        counts = self.grasp_counts
        for scope in ('all', family):
            counts[scope, 'episodes'] += 1
            for name, value in (('plan', info['plan_available']), ('acquired', acquired), ('success', success)):
                counts[scope, name] += bool(value)
                self.logger.record(f'grasp/{scope}/{source}_{name}_rate', counts[scope, name]/counts[scope, 'episodes'])
            self.logger.record(f'grasp/{scope}/{source}_episodes', counts[scope, 'episodes'])
        row = dict(step=self.num_timesteps, seed=info['case']['seed'], object_type=family,
                   source=source, plan_available=info['plan_available'], acquired=acquired,
                   success=success)
        append_rows(self.output/'grasp_episodes.csv', [row])

    def after_update(self):
        """Save/evaluate completed PPO updates at the first rollout past each milestone."""
        step = self.model.num_timesteps
        if step >= self.next_checkpoint or step >= self.next_eval:
            checkpoint = self.save_checkpoint('post_update')
            self.next_checkpoint = (step // self.checkpoint_interval + 1) * self.checkpoint_interval
            if step >= self.next_eval:
                self._evaluate(checkpoint=checkpoint)
                self.next_eval = (step // self.eval_interval + 1) * self.eval_interval

    def _on_step(self):
        """Record physical outcomes during collection; milestones follow the PPO update."""
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                self.recent_successes.append(bool(info['success']))
                self._record_grasp(info)
        self._record_episode()
        if self.num_timesteps >= self.next_progress and self.num_timesteps < self.target_steps:
            self._print_progress()
            self.next_progress = (self.num_timesteps // self.progress_interval + 1) * self.progress_interval
        return True
