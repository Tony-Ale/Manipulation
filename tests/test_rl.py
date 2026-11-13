"""PPO configuration and serialization checks; these tests perform no policy updates."""

from copy import deepcopy
import json

import gymnasium as gym
import numpy as np
import pytest
import torch

from environment.config import load_yaml
from rl.config import load_config, validate_config
from rl.training import build_agent, load_agent, make_run_dir, train, training_provenance


def test_ppo_is_constructed_from_config_without_training():
    config = load_config()
    config["observations"]["acquisition"] = False
    config["observations"]["object_geometry"] = False  # Pendulum supplies a flat observation.
    model, env = build_agent(lambda: gym.make("Pendulum-v1"), config)
    try:
        assert model.num_timesteps == 0
        assert model.n_steps == config["ppo"]["n_steps"]
        assert model.gamma == config["ppo"]["gamma"]
        assert model.policy.net_arch["pi"] == config["policy"]["actor_layers"]
        assert model.policy.net_arch["vf"] == config["policy"]["critic_layers"]
        assert model.policy.activation_fn is torch.nn.Tanh
        np.testing.assert_allclose(model.policy.log_std.detach().cpu(), config["policy"]["log_std_init"]["arm"])
        default_adam = torch.optim.Adam(
            [torch.nn.Parameter(torch.zeros(1))], lr=config["ppo"]["learning_rate"]
        )
        assert model.policy.optimizer_class is torch.optim.Adam
        assert model.policy.optimizer_kwargs == {}
        assert model.policy.optimizer.defaults == default_adam.defaults
        for group in model.policy.optimizer.param_groups:
            assert {key: group[key] for key in default_adam.defaults} == default_adam.defaults
        assert model.policy.mlp_extractor.policy_net is not model.policy.mlp_extractor.value_net
        observation = env.reset()
        deterministic, _ = model.predict(observation, deterministic=True)
        stochastic, _ = model.predict(observation, deterministic=False)
        np.testing.assert_array_equal(deterministic, 0)
        assert np.any(stochastic != 0)
        assert not env.norm_reward
    finally:
        env.close()


def test_policy_and_frozen_normalization_round_trip(tmp_path):
    config = load_config()
    config["observations"]["acquisition"] = False
    config["normalization"]["observations"] = True
    config["observations"]["object_geometry"] = False
    model, env = build_agent(lambda: gym.make("Pendulum-v1"), config)
    try:
        env.reset()
        for _ in range(3):
            env.step(np.zeros((1, 1)))
        expected_mean = env.obs_rms.mean.copy()
        expected_optimizer_defaults = model.policy.optimizer.defaults.copy()
        model.save(tmp_path / "policy")
        env.save(tmp_path / "normalization.pkl")
    finally:
        env.close()
    loaded, frozen = load_agent(tmp_path, lambda: gym.make("Pendulum-v1"))
    try:
        assert loaded.num_timesteps == 0
        assert loaded.policy.optimizer_class is torch.optim.Adam
        assert loaded.policy.optimizer_kwargs == {}
        assert loaded.policy.optimizer.defaults == expected_optimizer_defaults
        for group in loaded.policy.optimizer.param_groups:
            assert {key: group[key] for key in expected_optimizer_defaults} == expected_optimizer_defaults
        assert not frozen.training and not frozen.norm_reward
        observation = frozen.reset()
        frozen.step(np.zeros((1, 1)))
        np.testing.assert_array_equal(frozen.obs_rms.mean, expected_mean)
        np.testing.assert_array_equal(loaded.predict(observation, deterministic=True)[0], 0)
    finally:
        frozen.close()

    # Loading still rejects incompatible spaces without inspecting source hashes.
    with pytest.raises((AssertionError, ValueError)):
        load_agent(tmp_path, lambda: gym.make("CartPole-v1"))

    def wrong_actions():
        candidate = gym.make("Pendulum-v1")
        candidate.action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        return candidate

    with pytest.raises(ValueError, match="Action spaces"):
        load_agent(tmp_path, wrong_actions)


@pytest.mark.parametrize("section,key,value", [
    (None, "typo", 1), (None, "total_timesteps", 0),
    ("experiment", "name", ""), ("experiment", "name", "../escape"),
    ("experiment", "name", "CON"), ("experiment", "name", None),
    ("experiment", "run_id", ".."), ("experiment", "run_id", "folder\\child"),
    ("experiment", "run_id", "C:escape"), ("experiment", "run_id", "bad."),
    ("experiment", "run_id", ""), ("experiment", "output_root", ""),
    (None, "output", "runs/rl"),
    (None, "progress_every_steps", 0), (None, "progress_every_steps", -1),
    (None, "progress_every_steps", 1.5), (None, "progress_every_steps", True),
    (None, "policy_hz", 20),
    ("episode", "episode_length", 0), ("episode", "episode_length", 1.5),
    ("episode", "episode_length", True), ("episode", "episode_length", None),
    ("episode", "time_step", 0), ("episode", "time_step", -1),
    ("episode", "time_step", float("inf")), ("episode", "time_step", True),
    ("logging", "tensorboard", 1), ("logging", "tensorboard", "true"),
    ("logging", "every_rollouts", 0), ("logging", "every_rollouts", -1),
    ("logging", "every_rollouts", 1.5), ("logging", "every_rollouts", True),
    ("logging", "unknown", 1),
    ("policy", "actor_layers", [0]), ("policy", "activation_fn", "unknown"),
    ("policy", "log_std_init", float("nan")), ("policy", "ortho_init", 1),
    ("policy", "adam_epsilon", 1e-5),
    ("ppo", "gamma", 1.1), ("ppo", "batch_size", 7), ("ppo", "n_steps", True),
    ("reward", "shaping_scale", -1), ("reward", "success", 0),
    ("test", "seed", -1), ("test", "seed", 1.5),
    ("test", "episodes", 0), ("test", "episodes", True),
    ("test", "confidence_level", .95),  # Removed settings are rejected, even with valid former values.
    ("test", "policy", ""), ("test", "output", None),
    (None, "evaluation", {}),
    ("validation", "confidence_level", .95),
])
def test_invalid_settings_are_rejected(section, key, value):
    config = load_config()
    config["observations"]["acquisition"] = False
    (config if section is None else config[section])[key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_progress_interval_defaults_to_one_thousand_and_is_independent_of_rollouts():
    config = load_config()
    config["observations"]["acquisition"] = False
    assert config["progress_every_steps"] == 1000
    config["progress_every_steps"] = 7
    assert config["ppo"]["n_steps"] % config["progress_every_steps"] != 0
    assert validate_config(config) is config


def test_seed_choices_are_not_subject_to_experiment_split_rules():
    config = load_config()
    config["observations"]["acquisition"] = False
    config["seed"] = 7
    config["validation"]["seed"] = 7
    config["test"]["seed"] = 7
    assert validate_config(config) is config


@pytest.mark.parametrize("key,value", [
    ("training_seeds", [42, 43]), ("training_case_seed_start", 1_000_000),
])
def test_removed_seed_management_settings_are_not_supported(key, value):
    config = load_config()
    config["observations"]["acquisition"] = False
    config[key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_training_cli_launches_one_configured_run_without_test_files(monkeypatch, tmp_path):
    """Exercise CLI wiring with a stub; no simulator step or policy update is run."""
    import rl.training as training

    config = load_config()
    config["observations"]["acquisition"] = False
    config["seed"] = 7
    config["validation"]["episodes"] = 2
    calls = []

    def record_run(make_env, settings, *, provenance, make_eval_env, evaluation_cases, config_paths, **integration):
        assert config_paths == {"environment": "configs/environment.yaml",
                                "controller": "configs/controller.yaml", "rl": "configs/rl.yaml"}
        calls.append(settings["seed"])
        assert settings == config
        assert len(evaluation_cases) == 2
        assert "resolved_rl" not in provenance  # RL settings are saved in configuration.json.
        environment = make_env()
        evaluation = make_eval_env(evaluation_cases[0])
        try:
            assert environment is not evaluation
            assert environment.rl_config["seed"] == 7
            assert environment.fixed_case is None
            assert evaluation.fixed_case == evaluation_cases[0]
        finally:
            environment.close()
            evaluation.close()
        return tmp_path / "not_a_training_run"

    monkeypatch.setattr("sys.argv", ["rl.training"])
    monkeypatch.setattr(training, "load_config", lambda path: deepcopy(config))
    monkeypatch.setattr(training, "train", record_run)
    training.main()
    assert calls == [7]


def test_training_bookkeeping_without_learning(monkeypatch, tmp_path):
    """A stub exercises launch bookkeeping without calling SB3.learn or updating weights."""
    class Agent:
        policy = None  # Bookkeeping stub, not a learned-force policy.
        num_timesteps = 0
        _n_updates = 0

        def learn(self, total_timesteps, callback, log_interval, reset_num_timesteps=True):
            assert total_timesteps == 40000
            assert log_interval == 1
            assert callback.config["validation"]["episodes"] == 1
            self.num_timesteps = 40960

        def save(self, path):
            assert path.name == "policy"

        def set_logger(self, logger):
            pass

    class Normalization:
        closed = False
        venv = type('Vector', (), {'envs': []})()

        def save(self, path):
            assert path.name == "normalization.pkl"

        def close(self):
            self.closed = True

    env = Normalization()
    monkeypatch.setattr("rl.training.build_agent", lambda make_env, config: (Agent(), env))
    config = load_config()
    config["observations"]["acquisition"] = False
    config["total_timesteps"] = 40000  # Test bookkeeping independently of the user's run budget.
    config["validation"]["episodes"] = 1
    sources = {}
    for name in ("environment", "controller", "rl"):
        source = tmp_path / f"custom_{name}.yaml"
        source.write_text(f"# {name} settings\nvalue: 1\n", encoding="utf-8")
        sources[name] = source
    options = {"make_eval_env": None, "evaluation_cases": [{"seed": 1}], "config_paths": sources}
    output = train(None, config, tmp_path / "experiment", {"evidence": "test stub only"}, **options)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["requested_timesteps"] == 40000
    assert manifest["actual_timesteps"] == 40960
    assert manifest["experiment_name"] == config["experiment"]["name"]
    assert manifest["run_id"] == "experiment"
    assert manifest["final_checkpoint"] == "checkpoints/final_step_000040960"
    assert not (output / "policy.zip").exists()
    assert env.closed
    for name, source in sources.items():
        snapshot = output / "configs" / f"{name}.yaml"
        assert snapshot.read_bytes() == source.read_bytes()
        source.write_text("value: 2\n", encoding="utf-8")
        assert snapshot.read_text(encoding="utf-8") == f"# {name} settings\nvalue: 1\n"
    with pytest.raises(FileExistsError):
        train(None, config, output, **options)


def test_run_directory_uses_explicit_name_without_overwriting(tmp_path):
    config = load_config()
    config["observations"]["acquisition"] = False
    config["experiment"].update(output_root=str(tmp_path), run_id="grasp_experiment_1")
    validate_config(config)
    output = make_run_dir(config["experiment"])
    assert output == tmp_path / "grasp_experiment_1"
    marker = output / "keep.txt"
    marker.write_text("existing experiment", encoding="utf-8")
    with pytest.raises(FileExistsError):
        make_run_dir(config["experiment"])
    assert marker.read_text(encoding="utf-8") == "existing experiment"


def test_automatic_run_directory_includes_timestamp_and_name(tmp_path):
    import re

    config = load_config()
    config["observations"]["acquisition"] = False
    config["experiment"].update(output_root=str(tmp_path), name="carton_size_study", run_id=None)
    validate_config(config)
    output = make_run_dir(config["experiment"])
    assert output.parent == tmp_path
    assert re.fullmatch(r"\d{8}_\d{6}_\d{6}_carton_size_study", output.name)
    assert output.is_dir()


def test_training_failure_is_recorded(monkeypatch, tmp_path):
    def fail(*args):
        raise RuntimeError("construction failed")

    monkeypatch.setattr("rl.training.build_agent", fail)
    output = tmp_path / "failure"
    config = load_config()
    config["observations"]["acquisition"] = False
    with pytest.raises(RuntimeError, match="construction failed"):
        train(None, config, output, make_eval_env=None, evaluation_cases=[])
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["actual_timesteps"] == 0


def test_training_provenance_includes_frozen_inputs_and_resolved_settings():
    environment, controller = load_yaml("configs/environment.yaml"), load_yaml("configs/controller.yaml")
    config = load_config()
    config["observations"]["acquisition"] = False
    evidence = training_provenance(environment, controller, config)
    assert "resolved_rl" not in evidence
    assert evidence["resolved_environment"] == environment
    assert evidence["resolved_controller"] == controller
    assert evidence["input_sha256"][controller["demonstration"]] == "f38f102a273e5aee07988d14c6beaa57f34b05590dd84fc002a1b8fbb6ad9d2e"
    assert environment["robot"] in evidence["input_sha256"]
    assert not any(name.endswith("_input.json") for name in evidence["input_sha256"])
    assert "rl\\training.py" in evidence["source_sha256"] or "rl/training.py" in evidence["source_sha256"]
    changed = deepcopy(config)
    changed["reward"]["shaping_scale"] *= 2
    assert training_provenance(environment, controller, changed)["config_sha256"] != evidence["config_sha256"]
