"""Tiny CPU-only PPO updates: accounting must not change optimization."""

import csv

import gymnasium as gym
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from rl.logging import configure_logger
from rl.ppo import LoggedPPO


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def agent(kind=LoggedPPO, target_kl=None):
    return kind("MlpPolicy", gym.make("CartPole-v1"), seed=7, device="cpu",
                n_steps=16, batch_size=8, n_epochs=2, target_kl=target_kl,
                policy_kwargs={"net_arch": [8]})


@pytest.mark.parametrize("stop_at", [None, 1, 3, 4])
def test_exact_counts_and_unchanged_parameters(stop_at, tmp_path):
    states = []
    for kind in (PPO, LoggedPPO):
        model = agent(kind, target_kl=.02)
        original = model.policy.evaluate_actions
        calls = 0

        def evaluate(*args, **kwargs):
            nonlocal calls
            calls += 1
            values, log_prob, entropy = original(*args, **kwargs)
            # Force a deterministic KL stop without changing PPO's control flow.
            return values, log_prob + (10. if calls == stop_at else 0.), entropy

        model.policy.evaluate_actions = evaluate
        logger = configure_logger(tmp_path / kind.__name__, {"tensorboard": True}, "test")
        model.set_logger(logger)
        try:
            model.learn(16)
            states.append({k: v.clone() for k, v in model.policy.state_dict().items()})
            if kind is LoggedPPO:
                actual = 4 if stop_at is None else stop_at - 1
                stats = model.optimization_stats
                assert stats["actual"] == actual
                assert stats["planned"] == 4
                assert stats["early_stopped"] == (stop_at is not None)
                assert stats["skipped_percent"] == 100 * (4 - actual) / 4
                assert not model.policy.optimizer._optimizer_step_post_hooks
                logger.dump(16)
        finally:
            logger.close()
            model.get_env().close()
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])
    with (tmp_path / "LoggedPPO" / "progress.csv").open() as stream:
        row = list(csv.DictReader(stream))[-1]
    assert float(row["train/optimizer_steps"]) == actual
    events = EventAccumulator(str(tmp_path / "LoggedPPO/tensorboard/test_1")).Reload()
    assert events.Scalars("train/optimizer_steps")[-1].value == actual


def test_cumulative_counts_and_new_session_reset():
    model = agent(target_kl=.02)

    class StopSecondRollout(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            if self.num_timesteps == 32:
                self.model.rollout_buffer.log_probs += 10.

    try:
        model.learn(32, callback=StopSecondRollout())
        stats = model.optimization_stats
        assert (stats["updates"], stats["early_stops"]) == (2, 1)
        assert (stats["total_actual"], stats["total_planned"]) == (4, 8)
        assert stats["early_stop_percent"] == stats["skipped_percent"] == 50.
        model.learn(16)
        assert model.optimization_stats["updates"] == 1
    finally:
        model.get_env().close()


def test_exception_removes_hook_without_publishing_update(monkeypatch):
    model = agent()

    def fail(self):
        raise RuntimeError("interrupted update")

    monkeypatch.setattr(PPO, "train", fail)
    try:
        with pytest.raises(RuntimeError, match="interrupted update"):
            model.learn(16)
        assert model.optimization_stats is None
        assert not model.policy.optimizer._optimizer_step_post_hooks
    finally:
        model.get_env().close()
