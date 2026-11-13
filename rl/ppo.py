"""Lightweight optimization accounting around SB3's unchanged PPO update."""

from math import ceil

from stable_baselines3 import PPO


class LoggedPPO(PPO):
    """Count executed Adam steps without extra inference, gradients, or rollouts."""

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), 'grasp_learner', 'grasp_generator', 'run_output']

    def learn(self, *args, **kwargs):
        """Cumulative metrics describe this learn call, including after loading."""
        self.optimization_stats = None
        return super().learn(*args, **kwargs)

    def train(self):
        """Observe optimizer calls; SB3's only normal early exit is its KL check.

        The KL check precedes optimizer.step(), so the rejected minibatch counts
        as skipped even when it is the last minibatch of the last epoch.
        Exceptions propagate without publishing a completed-update record.
        """
        force_steps = getattr(self, 'force_training_steps', None)
        if force_steps is not None:
            stage = 'force' if self.num_timesteps <= force_steps else 'task'
            if self.policy.learning_stage != stage:
                self.policy.set_learning_stage(stage)
                self.policy_kwargs['learning_stage'] = stage
            self.logger.record('train/force_stage', int(stage == 'force'))
            self.logger.record('train/force_features_trainable', int(any(
                p.requires_grad for p in self.policy.force_net.parameters())))
        planned = self.n_epochs * ceil(
            self.rollout_buffer.buffer_size * self.rollout_buffer.n_envs / self.batch_size)
        actual = 0

        def count_step(optimizer, args, kwargs):
            nonlocal actual
            actual += 1

        hook = self.policy.optimizer.register_step_post_hook(count_step)
        try:
            super().train()
        finally:
            hook.remove()

        early_stopped = self.target_kl is not None and actual < planned
        previous = getattr(self, "optimization_stats", None) or {}
        updates = previous.get("updates", 0) + 1
        stops = previous.get("early_stops", 0) + int(early_stopped)
        total_actual = previous.get("total_actual", 0) + actual
        total_planned = previous.get("total_planned", 0) + planned
        self.optimization_stats = {
            "actual": actual, "planned": planned, "early_stopped": early_stopped,
            "updates": updates, "early_stops": stops,
            "total_actual": total_actual, "total_planned": total_planned,
            "early_stop_percent": 100. * stops / updates,
            "skipped_percent": 100. * (total_planned - total_actual) / total_planned,
        }
        for name, value in {
            "optimizer_steps": actual, "planned_optimizer_steps": planned,
            "kl_early_stopped": int(early_stopped),
            "kl_early_stop_percent": self.optimization_stats["early_stop_percent"],
            "skipped_optimizer_steps_percent": self.optimization_stats["skipped_percent"],
        }.items():
            self.logger.record(f"train/{name}", value)
        # SB3 calls rollout-end callbacks before train(). Supervised updates must
        # follow this optimizer block so each rollout uses one generator version.
        self.update_grasp_generator()

    def update_grasp_generator(self, *, final=False):
        learner = getattr(self, 'grasp_learner', None)
        if learner is not None:
            from .callbacks import isolated_randomness, save_policy_bundle
            learner.training_step = self.num_timesteps
            refresh = not final and learner.refresh_due(self.num_timesteps)
            # The generator refresh must not perturb policy/scene random streams.
            with isolated_randomness():
                output = getattr(self, 'run_output', None)
                if refresh and output is not None:
                    save_policy_bundle(self, self.get_env(), output/'checkpoints/before_generator_refresh',
                                       'before_generator_refresh')
                loss = learner.online_update(final=final)
                if refresh and output is not None:
                    save_policy_bundle(self, self.get_env(), output/'checkpoints/after_generator_refresh',
                                       'after_generator_refresh')
            if loss is not None:
                self.logger.record('grasp_generator/loss', loss)
            self.logger.record('grasp_generator/successful_examples', learner.samples)
            self.logger.record('grasp_generator/replay_examples', len(learner.buffer))
            self.logger.record('grasp_generator/epochs', learner.epochs)
            self.logger.record('grasp_generator/online_updates', learner.online_blocks)
            self.logger.record('grasp_generator/pending_episodes', learner.pending_episodes)
            if learner.fit_state is not None and learner.fit_state['finished']:
                self.logger.record('grasp_generator/holdout_loss', learner.fit_state['best_loss'])
                self.logger.record('grasp_generator/best_epoch', learner.fit_state['best_epoch'])
                self.logger.record('grasp_generator/stopped_epoch', learner.fit_state['stopped_epoch'])
