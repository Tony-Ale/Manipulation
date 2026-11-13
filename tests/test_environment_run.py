"""Environment runner shares evaluation rollouts and viewer configuration."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium.spaces import Box

from environment.config import load_yaml
from environment.visualization.session import ViewerClosed
from rl.config import load_config
import environment.run as runner
from rl.splits import task_configuration


@pytest.fixture
def setup(monkeypatch, tmp_path):
    environment = load_yaml("configs/environment.yaml")
    environment["output"] = str(tmp_path)
    environment["run"].update(controller="baseline_ppo", compare=True, checkpoint="chosen_checkpoint")
    controller = load_yaml("configs/controller.yaml")
    config = load_config()
    config["test"]["policy"] = "must_not_be_used"
    created, loaded = [], []
    normalizer = SimpleNamespace(training=False, norm_reward=False, closed=False)
    normalizer.normalize_obs = lambda observation: observation + 1
    normalizer.close = lambda: setattr(normalizer, "closed", True)

    class Env:
        def __init__(self, env, ctl, cfg, case=None, output=None, **control_options):
            self.case, self.output = deepcopy(case), output
            self.viewer_mode = env["viewer"]["mode"]
            self.closed = False
            self.action_space = Box(-1., 1., (14,), dtype=np.float32)
            created.append(self)

        def reset(self, seed):
            assert seed == self.case["seed"]
            return np.zeros(1), {"plan_available": True}

        def step(self, action):
            self.action = action
            return np.zeros(1), 0., True, False, {
                "success": bool(np.any(action)), "completed": True,
                "final_graph_match": True, "stable_seconds": 1., "metrics": {"inside": True}}

        def close(self):
            self.closed = True

    def load_agent(path, make_env, device):
        loaded.append(path)

        def predict(observation, deterministic):
            assert deterministic
            np.testing.assert_array_equal(observation, np.ones(1))
            return np.ones(14), None

        return SimpleNamespace(predict=predict), normalizer

    monkeypatch.setattr(runner, "ResidualEnv", Env)
    monkeypatch.setattr(runner, "load_agent", load_agent)
    metadata = {"status": "complete", "resolved_environment": deepcopy(environment),
                "resolved_controller": deepcopy(controller)}
    monkeypatch.setattr(runner, "checkpoint_metadata", lambda path: (deepcopy(config), metadata))
    return SimpleNamespace(environment=environment, controller=controller, config=config,
                           created=created, loaded=loaded, normalized=normalizer, metadata=metadata)


def test_both_replays_share_case_use_independent_checkpoint_and_close(setup, tmp_path, capsys):
    s = setup
    before = deepcopy(s.environment)
    result = runner.run(s.environment, s.controller, s.config)
    assert list(result) == ["baseline", "baseline_ppo"]
    assert not result["baseline"]["success"] and result["baseline_ppo"]["success"]
    assert s.created[0].case == s.created[1].case
    assert all(env.closed and env.output is None for env in s.created)
    assert all(env.viewer_mode == before["viewer"]["mode"] for env in s.created)
    assert s.loaded[0].name == "chosen_checkpoint"
    assert s.normalized.closed and not s.normalized.training and not s.normalized.norm_reward
    assert s.environment == before and not list(tmp_path.iterdir())
    assert "BASELINE: FAIL" in capsys.readouterr().out


def test_baseline_does_not_load_checkpoint(setup):
    s = setup
    s.environment["run"].update(controller="baseline", compare=False, checkpoint=None)
    runner.run(s.environment, s.controller, s.config)
    assert not s.loaded and len(s.created) == 1


def test_recording_uses_existing_output_root_and_separate_destinations(setup):
    s = setup
    s.environment["viewer"]["mode"] = "record"
    runner.run(s.environment, s.controller, s.config)
    assert [env.output.name for env in s.created] == ["baseline", "baseline_ppo"]
    assert s.created[0].output.parent == s.created[1].output.parent


def test_interruption_closes_environment_and_normalizer(setup, monkeypatch):
    s = setup
    def interrupt(*args):
        raise ViewerClosed()
    monkeypatch.setattr(runner.ResidualEnv, "step", interrupt)
    with pytest.raises(ViewerClosed):
        runner.run(s.environment, s.controller, s.config)
    assert s.normalized.closed and all(env.closed for env in s.created)
    assert len(s.created) == 1  # Closing baseline stops the sequence.


@pytest.mark.parametrize("key,value", [("seed", True), ("seed", -1), ("controller", "unknown"),
                                       ("checkpoint", "")])
def test_invalid_replay_settings(setup, key, value):
    s = setup
    s.environment["run"][key] = value
    with pytest.raises(ValueError):
        runner.run(s.environment, s.controller, s.config)
    assert not s.created


def test_replay_settings_do_not_change_task_identity(setup):
    s = setup
    original = task_configuration(s.environment, s.controller)
    s.environment["run"].update(seed=42, controller="baseline", compare=False, checkpoint="another")
    assert task_configuration(s.environment, s.controller) == original


def test_researcher_can_replay_revised_controller_without_rewriting_checkpoint(setup):
    s = setup
    saved = deepcopy(s.metadata)
    s.environment["scene"]["carton_mass"] *= 2
    s.controller["release"]["opening_resolution_rad"] /= 2
    runner.run(s.environment, s.controller, s.config)
    assert s.loaded and s.metadata == saved
