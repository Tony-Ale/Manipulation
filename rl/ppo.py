"""Lightweight optimization accounting around SB3's unchanged PPO update."""

from math import ceil

from stable_baselines3 import PPO


class LoggedPPO(PPO):
    """Count executed Adam steps without extra inference, gradients, or rollouts."""

    @property
    def optimizer_steps(self):
        """Lifetime Adam steps, including the restored checkpoint and partial PPO epochs.

        The critic receives a gradient on every optimized minibatch. Other parameters
        may have fewer steps if a branch was inactive.
        """
        return max((int(state['step']) for state in self.policy.optimizer.state.values()), default=0)

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), 'after_update']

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
        # SB3's rollout-end event precedes optimization. Save/evaluate only after the update.
        if getattr(self, 'after_update', None) is not None:
            self.after_update()
