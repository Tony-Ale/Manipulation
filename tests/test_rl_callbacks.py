"""Training-time evaluation/checkpoint checks; no policy optimization is performed."""

from copy import deepcopy
import csv
import json
import pickle
import random

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.logger import TensorBoardOutputFormat, configure
from stable_baselines3.common.callbacks import CallbackList
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

from rl.callbacks import TrainingCallback, isolated_randomness
from rl.config import load_config
from rl.training import build_agent, load_agent


def test_grasp_monitor_separates_source_family_and_label_rejection(setup_callback):
    callback, model, _, _, _, _, _ = setup_callback
    info = dict(case=dict(seed=7, object_type='mug'), grasp_source='fallback',
                grasp_fallback_reason='approach_or_placement: unreachable',
                plan_available=True, acquired=True, success=True,
                grasp_label='accepted')
    rng = torch.get_rng_state().clone()
    callback._record_grasp(info)
    callback._record_grasp({**info, 'grasp_source':'neural', 'acquired':False,
                            'grasp_label':'not_acquired'})
    callback._record_grasp({**info, 'grasp_source':'neural', 'acquired':True,
                            'success':False, 'grasp_label':'task_failed'})
    assert torch.equal(rng, torch.get_rng_state())
    values = model.logger.name_to_value
    assert values['grasp/all/fallback_rate'] == pytest.approx(1/3)
    assert values['grasp/mug/neural_acquired_rate'] == .5
    assert values['grasp/all/labels_accepted'] == 1
    rows = list(csv.DictReader((callback.output/'grasp_episodes.csv').open()))
    assert len(rows) == 3
    assert rows[0]['fallback_reason'] == info['grasp_fallback_reason']
    assert rows[1]['label'] == 'not_acquired'


def test_alternate_neural_rate_is_distinct_from_analytical_fallback(setup_callback):
    callback, model, _, _, _, _, _ = setup_callback
    info = dict(case=dict(seed=7,object_type='mug'),grasp_source='neural',
                plan_available=True,acquired=True,success=False,neural_proposal_rank=2)
    callback._record_grasp(info)
    callback._record_grasp({**info,'neural_proposal_rank':1,'success':True})
    callback._record_grasp({**info,'plan_available':False,'neural_proposal_rank':None})
    values = model.logger.name_to_value
    assert values['grasp/all/alternate_neural_plan_rate'] == .5
    assert values['grasp/mug/alternate_neural_plan_rate'] == .5
    assert values['grasp/all/fallback_rate'] == 0.


class TinyTask(gym.Env):
    """Two-step task that deliberately consumes local and global randomness."""

    def __init__(self, case=None, *, noisy=False, outcome=None, fail=False):
        self.action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32)
        self.case = case
        self.noisy, self.outcome, self.fail = noisy, outcome, fail
        self.steps, self.value, self.closed = 0, 0., False
        self._noise()

    def _noise(self):
        if self.noisy:
            random.random()
            np.random.random()
            torch.rand(1)

    def _observation(self):
        return np.array([self.value, self.steps, 1.], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._noise()
        self.steps, self.value = 0, float(self.np_random.normal())
        return self._observation(), {"plan_available": True}

    def step(self, action):
        self._noise()
        if self.fail:
            raise TypeError("intentional evaluation error")
        self.steps += 1
        self.value += float(self.np_random.normal()) + float(np.sum(action))
        terminal = self.steps == 2
        outcome = self.outcome or {"success": False, "reward": 0.}
        return self._observation(), outcome["reward"], terminal, False, {
            "plan_available": True, "completed": terminal,
            "success": bool(terminal and outcome["success"]), "status": "complete" if terminal else "running"}

    def close(self):
        self.closed = True


@pytest.fixture
def setup_callback(tmp_path):
    config = load_config()
    config["observations"]["acquisition"] = False
    config["normalization"]["observations"] = True
    config["observations"]["object_geometry"] = False  # TinyTask supplies a flat observation.
    config["reward"]["collision_weight"] = 0.  # These fixtures test the non-collision progress format.
    config['reward'].update(secure_grasp_weight=0., contact_loss_weight=0.)
    config["policy"]["actor_layers"] = config["policy"]["critic_layers"] = [8]
    config["ppo"]["n_steps"], config["ppo"]["batch_size"] = 4, 2
    config["validation"].update(every_steps=3, episodes=2)
    config["checkpoint_every_steps"] = 4
    model, normalized = build_agent(TinyTask, config)
    logger = configure(str(tmp_path / "logger"), [])
    model.set_logger(logger)
    normalized.reset()
    normalized.step(np.zeros((1, 2)))
    cases = [{"seed": 101}, {"seed": 102}]
    created = []
    outcome = {"success": False, "reward": 1000.}

    def factory(case):
        env = TinyTask(case, noisy=True, outcome=outcome)
        created.append(env)
        return env

    callback = TrainingCallback(factory, cases, config, tmp_path, make_baseline_env=factory)
    model._total_timesteps = config["total_timesteps"]
    callback.init_callback(model)
    callback.on_training_start({"rewards": np.zeros(1), "dones": np.array([False])}, {})
    try:
        yield callback, model, normalized, config, cases, created, outcome
    finally:
        normalized.close()
        logger.close()


def _random_state():
    """Capture CPU and already-available CUDA RNGs without drawing any samples."""
    return (pickle.dumps(random.getstate()), pickle.dumps(np.random.get_state()),
            torch.get_rng_state().clone(),
            [state.clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [])


def _assert_random_state(expected):
    actual = _random_state()
    assert actual[:2] == expected[:2]
    assert torch.equal(actual[2], expected[2])
    assert len(actual[3]) == len(expected[3])
    assert all(torch.equal(a, b) for a, b in zip(actual[3], expected[3]))


def _training_state(model, normalized):
    raw = normalized.venv.envs[0].unwrapped
    return pickle.dumps({
        "raw": (raw.steps, raw.value, raw.closed, raw.np_random.bit_generator.state),
        "normalization": (normalized.obs_rms, normalized.ret_rms, normalized.returns,
                          normalized.old_obs, normalized.old_reward, normalized.training,
                          normalized.norm_reward),
        "timesteps": model.num_timesteps, "last_obs": model._last_obs,
    })


@pytest.mark.parametrize("fail", [False, True])
def test_randomness_context_restores_every_generator_on_success_and_exception(fail):
    before = _random_state()

    def consume_randomness():
        with isolated_randomness():
            random.seed(777)
            np.random.seed(777)
            torch.manual_seed(777)
            random.random()
            np.random.random()
            torch.rand(5)
            if torch.cuda.is_available():
                torch.rand(5, device="cuda")
            if fail:
                raise RuntimeError("expected")

    if fail:
        with pytest.raises(RuntimeError, match="expected"):
            consume_randomness()
    else:
        consume_randomness()
    _assert_random_state(before)


def test_evaluation_reuses_cases_without_mutating_training(setup_callback):
    callback, model, normalized, _, cases, created, _ = setup_callback
    model.policy.set_training_mode(True)
    before_rng = _random_state()
    before_training = _training_state(model, normalized)
    before_weights = deepcopy(model.policy.state_dict())
    callback.num_timesteps = 3
    first = callback._evaluate()
    callback.num_timesteps = 6
    second = callback._evaluate()

    _assert_random_state(before_rng)
    assert _training_state(model, normalized) == before_training
    assert model.policy.training
    assert all(torch.equal(before_weights[key], value) for key, value in model.policy.state_dict().items())
    assert [env.case for env in created] == [case for case in cases for _ in range(2)] + cases
    assert all(env.closed for env in created)
    assert first["case_sha256"] == second["case_sha256"]
    assert first["policies"]["current"]["count"] == len(cases)
    assert first["policies"] == second["policies"]
    assert model.num_timesteps == 0


def test_model_only_validation_does_not_run_or_invent_a_baseline(setup_callback, tmp_path):
    original, model, _, config, cases, created, _ = setup_callback
    callback = TrainingCallback(original.make_eval_env, cases, config, tmp_path/'model_only')
    callback.init_callback(model)
    callback.on_training_start({'rewards':np.zeros(1),'dones':np.array([False])},{})
    before = _random_state()
    result = callback._evaluate()
    _assert_random_state(before)
    assert [env.case for env in created] == cases
    assert callback.baseline is None and 'baseline' not in result
    assert 'paired_improvement' not in result['policies']['current']
    assert result['policies']['current']['count'] == len(cases)
    assert 'eval/baseline_success_rate' not in model.logger.name_to_value
    rows = list(csv.DictReader((callback.output/'evaluations/episodes.csv').open()))
    assert all(row['baseline_success']=='' for row in rows)


def test_evaluation_exception_restores_policy_mode_rng_and_training(setup_callback):
    callback, model, normalized, _, _, created, _ = setup_callback
    model.policy.set_training_mode(True)
    original_factory = callback.make_eval_env

    def failing_factory(case):
        env = original_factory(case)
        env.fail = True
        return env

    callback.make_eval_env = failing_factory
    before_rng, before_training = _random_state(), _training_state(model, normalized)
    callback.num_timesteps = 3
    with pytest.raises(TypeError, match="intentional evaluation error"):
        callback._evaluate()
    _assert_random_state(before_rng)
    assert _training_state(model, normalized) == before_training
    assert model.policy.training
    assert created and all(env.closed for env in created)


def test_evaluation_and_checkpoints_use_independent_environment_step_intervals(setup_callback, monkeypatch):
    callback, model, _, _, _, _, _ = setup_callback
    evaluations, checkpoints = [], []
    monkeypatch.setattr(callback, "_evaluate", lambda: evaluations.append(callback.num_timesteps))
    monkeypatch.setattr(callback, "_save_checkpoint", lambda kind="periodic": checkpoints.append(callback.num_timesteps))
    for step in range(9):
        model.num_timesteps = step
        assert callback.on_step()
    assert evaluations == [3, 6]
    assert checkpoints == [4, 8]
    # Cross thresholds without landing exactly on a multiple (e.g. vectorized stepping).
    model.num_timesteps = 13
    assert callback.on_step()
    assert evaluations == [3, 6, 13]
    assert checkpoints == [4, 8, 13]


def test_scheduling_starts_after_existing_training_steps(setup_callback, monkeypatch):
    callback, model, _, _, _, _, _ = setup_callback
    model.num_timesteps = 8
    callback.init_callback(model)
    callback.on_training_start({"rewards": np.zeros(1), "dones": np.array([False])}, {})
    evaluations, checkpoints = [], []
    monkeypatch.setattr(callback, "_evaluate", lambda: evaluations.append(callback.num_timesteps))
    monkeypatch.setattr(callback, "_save_checkpoint", lambda kind="periodic": checkpoints.append(callback.num_timesteps))
    for step in (8, 9, 10, 11, 12):
        model.num_timesteps = step
        callback.on_step()
    assert evaluations == [9, 12]
    assert checkpoints == [12]


def test_collection_is_identical_with_and_without_periodic_evaluation(tmp_path):
    """Collect synthetic experience twice; never call learn(), train(), or an optimizer."""
    config = load_config()
    config["observations"]["acquisition"] = False
    config["normalization"]["observations"] = True
    config["observations"]["object_geometry"] = False
    config["policy"]["actor_layers"] = config["policy"]["critic_layers"] = [8]
    config["ppo"].update(n_steps=8, batch_size=4)
    config["validation"].update(every_steps=2, episodes=2)
    config["checkpoint_every_steps"] = 3
    config["progress_every_steps"] = 2
    cases = [{"seed": 101}, {"seed": 102}]

    def collect(use_evaluation):
        directory = tmp_path / ("with_evaluation" if use_evaluation else "without_evaluation")
        model, normalized = build_agent(TinyTask, config)
        logger = configure(str(directory / "logger"), [])
        model.set_logger(logger)
        before_weights = deepcopy(model.policy.state_dict())
        callback = (TrainingCallback(lambda case: TinyTask(case, noisy=True), cases,
                                     config, directory)
                    if use_evaluation else CallbackList([]))
        try:
            # SB3's collection setup initializes observations/buffers, not learning.
            _, callback = model._setup_learn(8, callback=callback)
            callback.on_training_start({}, {})
            assert model.collect_rollouts(normalized, callback, model.rollout_buffer, 8)
            assert model._n_updates == 0 and not model.policy.optimizer.state
            assert all(torch.equal(before_weights[key], value)
                       for key, value in model.policy.state_dict().items())
            experience = {name: getattr(model.rollout_buffer, name).copy() for name in (
                "observations", "actions", "rewards", "values", "log_probs", "advantages", "returns")}
            return experience, _training_state(model, normalized), _random_state()
        finally:
            normalized.close()
            logger.close()

    plain, plain_state, plain_random = collect(False)
    evaluated, evaluated_state, _ = collect(True)
    for name in plain:
        np.testing.assert_array_equal(evaluated[name], plain[name], err_msg=name)
    assert evaluated_state == plain_state
    _assert_random_state(plain_random)


def test_checkpoints_load_with_matching_normalization_and_select_best_by_success(setup_callback, tmp_path):
    callback, model, normalized, config, _, _, outcome = setup_callback
    expected_mean = normalized.obs_rms.mean.copy()
    for step in range(1, 10):
        if step == 6:
            outcome.update(success=True, reward=-1000.)
        elif step == 9:
            outcome["reward"] = 1000000.  # More reward must not replace a success-rate tie.
        model.num_timesteps = step
        assert callback.on_step()

    best = json.loads((tmp_path / "best.json").read_text())
    assert best["training_steps"] == 6
    assert best["success_rate"] == 1.
    assert not (tmp_path / "best").exists()
    assert best["path"] == "checkpoints/step_000000006"
    assert sorted(path.name for path in (tmp_path / "checkpoints").iterdir()) == [
        f"step_{step:09d}" for step in (3, 4, 6, 8)]
    for step in (4, 8):
        path = tmp_path / "checkpoints" / f"step_{step:09d}"
        assert {entry.name for entry in path.iterdir()} == {
            "policy.zip", "normalization.pkl", "manifest.json", "training_state.pt"}
        assert "evidence" not in json.loads((path / "manifest.json").read_text())
        loaded, frozen = load_agent(path, TinyTask)
        try:
            assert loaded.num_timesteps == step
            assert not frozen.training and not frozen.norm_reward
            np.testing.assert_array_equal(frozen.obs_rms.mean, expected_mean)
            np.testing.assert_array_equal(loaded.predict(frozen.reset(), deterministic=True)[0], 0)
        finally:
            frozen.close()
    with (tmp_path / "evaluations" / "episodes.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 6
    with (tmp_path / "evaluations" / "summary.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 6
    assert not (tmp_path / "evaluation_cases.json").exists()


def _progress_callback(setup_callback, tmp_path, monkeypatch, *, interval, budget,
                       evaluation_interval=1000, checkpoint_interval=1000):
    """Use a deterministic clock and synthetic transitions, never policy learning."""
    original, model, normalized, config, cases, _, _ = setup_callback
    settings = deepcopy(config)
    settings.update(progress_every_steps=interval, total_timesteps=budget,
                    checkpoint_every_steps=checkpoint_interval)
    settings["validation"]["every_steps"] = evaluation_interval
    clock = {"now": 100.}
    monkeypatch.setattr("rl.callbacks.time.perf_counter", lambda: clock["now"])
    callback = TrainingCallback(original.make_eval_env, cases, settings,
                                tmp_path / "progress")
    model.num_timesteps = 0
    model._total_timesteps = budget
    callback.init_callback(model)
    callback.on_training_start({"rewards": np.zeros(1), "dones": np.array([False])}, {})
    return callback, model, normalized, clock


def _progress_step(callback, model, normalized, step, reward=0., *, done=False,
                   success_bonus=0., potential=0., stage_scores=None, secure_grasp=0., contact_loss=0., slip=0., tilt=None):
    """Distinguish original task reward from the reward passed to PPO by VecNormalize."""
    normalized.old_reward = np.array([reward], dtype=np.float32)
    info = {"reward_terms": {"success": success_bonus, "shaping": reward - success_bonus - secure_grasp - contact_loss - slip,
                              "secure_grasp": secure_grasp, "contact_loss": contact_loss, "slip": slip,
                              "potential": potential}, "stage_scores": stage_scores or {}}
    if tilt is not None:
        info['reward_terms']['tilt'] = tilt
        info['reward_terms']['shaping'] -= tilt
    callback.update_locals({"rewards": np.array([999.]), "dones": np.array([done]), "infos": [info]})
    model.num_timesteps = step
    assert callback.on_step()


def test_progress_keeps_last_completed_episode_after_counters_reset(
        setup_callback, tmp_path, monkeypatch, capsys):
    callback, model, normalized, clock = _progress_callback(
        setup_callback, tmp_path, monkeypatch, interval=2, budget=12)
    capsys.readouterr()
    clock["now"] += 1
    _progress_step(callback, model, normalized, 1, 1.25)
    assert capsys.readouterr().out == ""
    clock["now"] += 1
    _progress_step(callback, model, normalized, 2, -.5, done=True, success_bonus=1.)
    assert capsys.readouterr().out.strip() == (
        "Training progress: 2/12 steps, last episode reward 0.75, episode steps 2, "
        "success bonus 1.00, shaping -0.25, 1.00 steps/s, ETA 0.2 min, "
        "PPO last update: N/A | KL early-stop rate: N/A | skipped optimizer steps: N/A")
    assert model.logger.name_to_value["time/steps_per_second"] == 1.
    assert model.logger.name_to_value["time/eta_seconds"] == 10.
    clock["now"] += 1
    _progress_step(callback, model, normalized, 3, 2.)
    assert capsys.readouterr().out == ""
    clock["now"] += 1
    _progress_step(callback, model, normalized, 4, 3.)
    assert capsys.readouterr().out.strip() == (
        "Training progress: 4/12 steps, last episode reward 0.75, episode steps 2, "
        "success bonus 1.00, shaping -0.25, 1.00 steps/s, ETA 0.1 min, "
        "PPO last update: N/A | KL early-stop rate: N/A | skipped optimizer steps: N/A")
    assert model.logger.name_to_value["time/eta_seconds"] == 8.


def test_reward_component_logging_averages_completed_episodes_and_stage_scores(
        setup_callback, tmp_path, monkeypatch):
    callback, model, normalized, _ = _progress_callback(
        setup_callback, tmp_path, monkeypatch, interval=100, budget=12)
    _progress_step(callback, model, normalized, 1, .1, potential=.2,
                   stage_scores={"reach": .25, "grasp": 0.})
    assert "rollout/shaping_return_mean" not in model.logger.name_to_value
    _progress_step(callback, model, normalized, 2, 1.2, done=True, success_bonus=1., potential=.6,
                   stage_scores={"reach": .75, "grasp": 1.})
    assert model.logger.name_to_value["rollout/success_bonus_mean"] == 1.
    assert model.logger.name_to_value["rollout/shaping_return_mean"] == pytest.approx(.3)
    assert model.logger.name_to_value["reward/potential_mean"] == pytest.approx(.4)
    assert model.logger.name_to_value["reward/reach_score_mean"] == .5
    assert model.logger.name_to_value["reward/grasp_score_mean"] == .5
    # A failed second episode contributes zero success reward, not the previous success.
    _progress_step(callback, model, normalized, 3, -.1, done=True)
    assert model.logger.name_to_value["rollout/success_bonus_mean"] == .5
    assert model.logger.name_to_value["rollout/shaping_return_mean"] == pytest.approx(.1)
    assert callback.episode_success_bonus == 0.
    assert callback.episode_shaping == -.1


def test_direct_grasp_components_are_logged_printed_and_reset(setup_callback, tmp_path, monkeypatch, capsys):
    callback, model, normalized, clock = _progress_callback(
        setup_callback, tmp_path, monkeypatch, interval=2, budget=12)
    callback.config['reward'].update(secure_grasp_weight=.05, contact_loss_weight=.1)
    capsys.readouterr()
    clock['now'] += 1.
    _progress_step(callback, model, normalized, 1, .03, secure_grasp=.04, contact_loss=-.01, slip=-.002)
    clock['now'] += 1.
    _progress_step(callback, model, normalized, 2, .02, done=True, secure_grasp=.03, contact_loss=-.01, slip=-.003)
    assert model.logger.name_to_value['rollout/secure_grasp_return_mean'] == pytest.approx(.07)
    assert model.logger.name_to_value['rollout/contact_loss_return_mean'] == pytest.approx(-.02)
    assert model.logger.name_to_value['rollout/slip_return_mean'] == pytest.approx(-.005)
    printed = capsys.readouterr().out
    assert 'secure grasp 0.0700, contact loss -0.0200, slip -0.0050' in printed
    _progress_step(callback, model, normalized, 3, 0., done=True)
    assert callback.episode_secure_grasp == callback.episode_contact_loss == callback.episode_slip == 0.


def test_optional_tilt_is_logged_printed_and_reset(setup_callback, tmp_path, monkeypatch, capsys):
    callback, model, normalized, clock = _progress_callback(
        setup_callback, tmp_path, monkeypatch, interval=2, budget=12)
    capsys.readouterr()
    clock['now'] += 1.
    _progress_step(callback, model, normalized, 1, -.1, tilt=-.02)
    clock['now'] += 1.
    _progress_step(callback, model, normalized, 2, -.1, done=True, tilt=-.03)
    assert model.logger.name_to_value['rollout/tilt_return_mean'] == pytest.approx(-.05)
    assert model.logger.name_to_value['reward/tilt_cost_mean'] == pytest.approx(-.025)
    assert 'tilt -0.0500' in capsys.readouterr().out
    _progress_step(callback, model, normalized, 3, 0., done=True)
    assert callback.episode_tilt == 0. and not callback.has_tilt
    assert 'tilt' not in callback.last_episode


def test_progress_speed_and_eta_include_evaluation_and_checkpoint_time(
        setup_callback, tmp_path, monkeypatch, capsys):
    callback, model, normalized, clock = _progress_callback(
        setup_callback, tmp_path, monkeypatch, interval=2, budget=8,
        evaluation_interval=2, checkpoint_interval=2)
    pauses = []

    def evaluate():
        pauses.append("evaluation")
        clock["now"] += 120

    def checkpoint(kind="periodic"):
        pauses.append("checkpoint")
        clock["now"] += 60

    print_progress = callback._print_progress

    def progress():
        pauses.append("progress")
        print_progress()

    monkeypatch.setattr(callback, "_evaluate", evaluate)
    monkeypatch.setattr(callback, "_save_checkpoint", checkpoint)
    monkeypatch.setattr(callback, "_print_progress", progress)
    capsys.readouterr()
    for step in (1, 2):
        clock["now"] += 1
        _progress_step(callback, model, normalized, step)
    assert pauses == ["checkpoint", "evaluation", "progress"]
    assert capsys.readouterr().out.strip() == (
        "Training progress: 2/8 steps, last episode: N/A, 0.01 steps/s, ETA 9.1 min, "
        "PPO last update: N/A | KL early-stop rate: N/A | skipped optimizer steps: N/A")
    assert model.logger.name_to_value["time/steps_per_second"] == pytest.approx(2 / 182)
    assert model.logger.name_to_value["time/eta_seconds"] == pytest.approx(546.)
    assert model.num_timesteps == 2  # Evaluation time never counts as training transitions.


def test_periodic_checkpoint_survives_evaluation_failure(setup_callback, tmp_path, monkeypatch):
    callback, model, normalized, _ = _progress_callback(
        setup_callback, tmp_path, monkeypatch, interval=2, budget=8,
        evaluation_interval=2, checkpoint_interval=2)
    bundle = callback.output / "checkpoints" / "step_000000002"

    def fail_evaluation():
        # The real policy/statistics bundle must already be complete, not just scheduled.
        assert (bundle / "policy.zip").is_file()
        assert (bundle / "normalization.pkl").is_file()
        manifest = json.loads((bundle / "manifest.json").read_text())
        assert manifest["status"] == "complete"
        assert manifest["actual_timesteps"] == 2
        raise RuntimeError("evaluation failed after checkpoint")

    monkeypatch.setattr(callback, "_evaluate", fail_evaluation)
    with pytest.raises(RuntimeError, match="evaluation failed after checkpoint"):
        _progress_step(callback, model, normalized, 2)
    assert (bundle / "policy.zip").is_file()
    assert callback.next_checkpoint == 4


def test_coincident_best_reuses_periodic_bundle(setup_callback, monkeypatch):
    callback, model, _, _, _, _, outcome = setup_callback
    callback.next_checkpoint = callback.next_eval = 3
    outcome.update(success=True)
    calls = []
    save = model.save

    def counted_save(*args, **kwargs):
        calls.append(args[0])
        return save(*args, **kwargs)

    monkeypatch.setattr(model, "save", counted_save)
    model.num_timesteps = 3
    callback.on_step()
    assert len(calls) == 1
    assert not (callback.output / "best").exists()
    assert json.loads((callback.output / "best.json").read_text())["path"] == "checkpoints/step_000000003"


def test_progress_uses_rollout_rounded_budget_and_reports_completion_after_final_update(
        setup_callback, tmp_path, monkeypatch, capsys):
    callback, model, normalized, clock = _progress_callback(
        setup_callback, tmp_path, monkeypatch, interval=3, budget=5)
    capsys.readouterr()  # The startup message explains why five requested steps become eight.
    for step in range(1, 9):
        clock["now"] += 1
        _progress_step(callback, model, normalized, step, 1., done=step == 8)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("Training progress: 3/8 steps,")
    assert lines[1].startswith("Training progress: 6/8 steps,")
    clock["now"] += 2  # Simulate the last optimizer update without running one.
    callback.on_training_end()
    assert capsys.readouterr().out.strip() == (
        "Training progress: 8/8 steps, last episode reward 8.00, episode steps 8, "
        "success bonus 0.00, shaping 8.00, 0.80 steps/s, ETA 0.0 min, "
        "PPO last update: N/A | KL early-stop rate: N/A | skipped optimizer steps: N/A")
    assert model.logger.name_to_value["time/steps_per_second"] == .8
    assert model.logger.name_to_value["time/eta_seconds"] == 0.


def test_progress_reports_last_completed_update_and_cumulative_percentages(setup_callback, capsys):
    callback, model, *_ = setup_callback
    callback._print_progress()
    assert "PPO last update: N/A" in capsys.readouterr().out
    model.optimization_stats = {
        "actual": 48, "planned": 64, "early_stop_percent": 30., "skipped_percent": 12.,
    }
    for _ in range(2):  # Collection progress does not invent a new optimization result.
        callback._print_progress()
        assert ("PPO last update: 48/64 optimizer steps | KL early-stop rate: 30.0% cumulative | "
                "skipped optimizer steps: 12.0% cumulative") in capsys.readouterr().out


def test_progress_final_line_is_not_duplicated_at_an_interval_boundary(
        setup_callback, tmp_path, monkeypatch, capsys):
    callback, model, normalized, clock = _progress_callback(
        setup_callback, tmp_path, monkeypatch, interval=4, budget=4)
    capsys.readouterr()
    for step in range(1, 5):
        clock["now"] += 1
        _progress_step(callback, model, normalized, step)
    assert capsys.readouterr().out == ""
    callback.on_training_end()
    assert capsys.readouterr().out.count("Training progress: 4/4 steps") == 1


def test_progress_handles_no_elapsed_time_without_infinite_eta(
        setup_callback, tmp_path, monkeypatch, capsys):
    callback, model, normalized, _ = _progress_callback(
        setup_callback, tmp_path, monkeypatch, interval=1, budget=4)
    capsys.readouterr()
    _progress_step(callback, model, normalized, 1)
    assert "0.00 steps/s, ETA unknown," in capsys.readouterr().out
    assert model.logger.name_to_value["time/steps_per_second"] == 0.
    assert "time/eta_seconds" not in model.logger.name_to_value


def test_progress_throughput_counts_only_steps_since_this_training_start(
        setup_callback, tmp_path, monkeypatch, capsys):
    callback, model, normalized, clock = _progress_callback(
        setup_callback, tmp_path, monkeypatch, interval=2, budget=12)
    model.num_timesteps = 8
    callback.init_callback(model)
    callback.on_training_start({"rewards": np.zeros(1), "dones": np.array([False])}, {})
    capsys.readouterr()
    for step in (9, 10):
        clock["now"] += 1
        _progress_step(callback, model, normalized, step)
    assert capsys.readouterr().out.strip() == (
        "Training progress: 10/12 steps, last episode: N/A, 1.00 steps/s, ETA 0.0 min, "
        "PPO last update: N/A | KL early-stop rate: N/A | skipped optimizer steps: N/A")


def test_evaluation_prints_actual_success_counts_immediately_without_logger_dump(
        setup_callback, monkeypatch, capsys):
    callback, model, _, _, _, _, outcome = setup_callback
    tensorboard = callback.output / "tensorboard"
    model.logger.output_formats.append(TensorBoardOutputFormat(str(tensorboard)))
    model.logger.record_mean("reward/potential_mean", .2)
    model.logger.record_mean("reward/potential_mean", .4)
    callback.num_timesteps = 3
    first = callback._evaluate()
    assert first["policies"]["current"]["successes"] == 0
    capsys.readouterr()
    outcome.update(success=True, reward=-1000.)
    callback.num_timesteps = 6

    def check_output_before_checkpoint(kind="periodic"):
        assert kind == "best"
        assert capsys.readouterr().out.strip() == (
            "Evaluation at 6 steps: PPO success 2/2 (100.0%), baseline success 0/2 (0.0%)")
        return callback.output / "best" / "test_checkpoint"

    monkeypatch.setattr(callback, "_save_checkpoint", check_output_before_checkpoint)
    result = callback._evaluate()
    assert result["policies"]["current"]["successes"] == 2
    assert result["baseline"]["successes"] == 0
    assert model.logger.name_to_value["eval/success_rate"] == 1.
    assert model.logger.name_to_value["eval/baseline_success_rate"] == 0.
    # Evaluation writes its own scalars without flushing unfinished training means.
    assert model.logger.name_to_value["reward/potential_mean"] == pytest.approx(.3)
    assert model.logger.name_to_count["reward/potential_mean"] == 2
    events = EventAccumulator(str(tensorboard)).Reload()
    for tag, values in {
        "eval/success_rate": [0., 1.],
        "eval/baseline_success_rate": [0., 0.],
        "eval/paired_improvement": [0., 1.],
        "eval/planning_failures": [0., 0.],
    }.items():
        scalars = events.Scalars(tag)
        assert [event.step for event in scalars] == [3, 6]
        assert [event.value for event in scalars] == values
    assert "reward/potential_mean" not in events.Tags()["scalars"]
