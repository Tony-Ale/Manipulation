"""TensorBoard event checks using scalar records and stub training, never learning."""

import csv

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from rl.config import load_config
from rl.logging import configure_logger, record_evaluation
from rl.training import train


def _events(directory, name="test_run"):
    """Read the actual event files rather than mocking TensorBoard's writer."""
    return EventAccumulator(str(directory / f"{name}_1")).Reload()


def test_tensorboard_shares_averaged_metrics_with_csv_and_terminal(tmp_path, capsys):
    logger = configure_logger(tmp_path, {"tensorboard": True, "every_rollouts": 1}, "test_run")
    try:
        logger.record_mean("rollout/success_bonus_mean", 0.)
        logger.record_mean("rollout/success_bonus_mean", 1.)
        logger.record("train/value_loss", 2.5)
        logger.dump(16)
    finally:
        logger.close()

    events = _events(tmp_path / "tensorboard")
    success, = events.Scalars("rollout/success_bonus_mean")
    loss, = events.Scalars("train/value_loss")
    assert (success.step, success.value) == (16, .5)
    assert (loss.step, loss.value) == (16, 2.5)
    with (tmp_path / "progress.csv").open(newline="") as stream:
        row, = csv.DictReader(stream)
    assert float(row["rollout/success_bonus_mean"]) == .5
    assert float(row["train/value_loss"]) == 2.5
    assert "success_bonus_mean" in capsys.readouterr().out


def test_tensorboard_names_sessions_without_merging_event_directories(tmp_path):
    settings = {"tensorboard": True, "every_rollouts": 1}
    for value in (1., 2.):
        logger = configure_logger(tmp_path, settings, "carton_study")
        try:
            logger.record("train/value_loss", value)
            logger.dump(8)
        finally:
            logger.close()
    for index in (1, 2):
        events = EventAccumulator(str(tmp_path / "tensorboard" / f"carton_study_{index}")).Reload()
        scalar, = events.Scalars("train/value_loss")
        assert scalar.value == index


def test_disabled_tensorboard_keeps_csv_and_terminal_logging(tmp_path, capsys):
    logger = configure_logger(tmp_path, {"tensorboard": False, "every_rollouts": 1}, "test_run")
    try:
        logger.record("train/value_loss", 2.5)
        record_evaluation(logger, {"eval/success_rate": .75}, step=7)
        logger.dump(8)
    finally:
        logger.close()

    assert not (tmp_path / "tensorboard").exists()
    assert not list(tmp_path.rglob("events.out.tfevents.*"))
    with (tmp_path / "progress.csv").open(newline="") as stream:
        row, = csv.DictReader(stream)
    assert float(row["eval/success_rate"]) == .75
    assert float(row["train/value_loss"]) == 2.5
    assert "success_rate" in capsys.readouterr().out


def test_evaluations_keep_exact_steps_without_clearing_rollout_averages(tmp_path):
    logger = configure_logger(tmp_path, {"tensorboard": True, "every_rollouts": 1}, "test_run")
    try:
        logger.record_mean("reward/potential_mean", .2)
        logger.record_mean("reward/potential_mean", .4)
        record_evaluation(logger, {"eval/success_rate": .5}, step=7)
        record_evaluation(logger, {"eval/success_rate": .75}, step=9)

        # Evaluation is visible immediately, but does not flush pending rollout data.
        events = _events(tmp_path / "tensorboard")
        assert [(event.step, event.value) for event in events.Scalars("eval/success_rate")] == [
            (7, .5), (9, .75)]
        assert "reward/potential_mean" not in events.Tags()["scalars"]
        assert logger.name_to_value["reward/potential_mean"] == pytest.approx(.3)
        assert logger.name_to_count["reward/potential_mean"] == 2

        logger.record_mean("reward/potential_mean", .9)
        logger.dump(10)
    finally:
        logger.close()

    events = _events(tmp_path / "tensorboard")
    # The regular dump must not duplicate an evaluation at the rollout's step.
    assert [(event.step, event.value) for event in events.Scalars("eval/success_rate")] == [
        (7, .5), (9, .75)]
    potential, = events.Scalars("reward/potential_mean")
    assert (potential.step, potential.value) == (10, .5)
    with (tmp_path / "progress.csv").open(newline="") as stream:
        row, = csv.DictReader(stream)
    assert float(row["eval/success_rate"]) == .75
    assert float(row["reward/potential_mean"]) == pytest.approx(.5)


@pytest.mark.parametrize("fails", [False, True])
def test_training_flushes_final_pending_metrics_and_closes_logger(monkeypatch, tmp_path, fails):
    """Exercise train() cleanup and rollout cadence without a simulator or optimizer."""
    import rl.training as training

    closed = []

    def make_logger(output, settings, name):
        logger = configure_logger(output, settings, name)
        close = logger.close

        def close_and_record():
            close()
            closed.append(True)

        monkeypatch.setattr(logger, "close", close_and_record)
        return logger

    class Agent:
        num_timesteps = 0
        _n_updates = 0

        def set_logger(self, logger):
            self.logger = logger

        def learn(self, *, total_timesteps, callback, log_interval):
            assert total_timesteps == 8
            assert log_interval == 2
            self.num_timesteps = 8
            self.logger.record("train/value_loss", 1.25)
            self.logger.record_mean("reward/potential_mean", .25)
            self.logger.record_mean("reward/potential_mean", .75)
            if fails:
                raise RuntimeError("stub failure after final metrics")

        def save(self, path):
            pass

    class Normalization:
        closed = False

        def save(self, path):
            pass

        def close(self):
            self.closed = True

    env = Normalization()
    monkeypatch.setattr(training, "build_agent", lambda make_env, config: (Agent(), env))
    monkeypatch.setattr(training, "configure_logger", make_logger)
    config = load_config()
    config["total_timesteps"] = 8
    config["logging"] = {"tensorboard": True, "every_rollouts": 2}
    config["validation"]["episodes"] = 1
    options = {"make_eval_env": None, "evaluation_cases": [{"seed": 1}]}
    output = tmp_path / "run"
    if fails:
        with pytest.raises(RuntimeError, match="stub failure"):
            train(None, config, output, **options)
    else:
        train(None, config, output, **options)

    assert env.closed
    assert closed == [True]
    events = _events(output / "tensorboard", config["experiment"]["name"])
    loss, = events.Scalars("train/value_loss")
    potential, = events.Scalars("reward/potential_mean")
    assert (loss.step, loss.value) == (8, 1.25)
    assert (potential.step, potential.value) == (8, .5)
