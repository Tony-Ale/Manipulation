"""Evaluation preserves paired cases, failed plans, and reproducible scene sampling."""

from copy import deepcopy
import json
import csv
from pathlib import Path

from gymnasium.spaces import Box
import numpy as np
import pytest

from environment.cases import sample_case
from environment.config import load_yaml
from environment.visualization.session import ViewerClosed
from rl.evaluate import evaluate_cases, rollout, summarize
from rl.splits import prepare_test_cases, prepare_validation_cases


def outcome(success, planned=True):
    return {"success": success, "completed": planned, "plan_available": planned}


def test_summary_uses_paired_outcomes_and_keeps_planning_failures():
    rows = [
        {"baseline": outcome(False), "policies": {"42": outcome(True), "43": outcome(False)}},
        {"baseline": outcome(True), "policies": {"42": outcome(False), "43": outcome(True)}},
        {"baseline": outcome(False, False), "policies": {"42": outcome(False, False), "43": outcome(False, False)}},
    ]
    result = summarize(rows)
    assert result["baseline"]["count"] == 3
    assert result["baseline"]["success_rate"] == pytest.approx(1 / 3)
    assert result["baseline"]["conditional_on_plan"]["success_rate"] == .5
    assert result["policies"]["42"]["improved_cases"] == 1
    assert result["policies"]["42"]["worsened_cases"] == 1
    assert result["policies"]["42"]["paired_improvement"] == 0
    assert result["policies"]["43"]["paired_improvement"] == 0
    assert "confidence_level" not in result
    assert "success_interval" not in result["baseline"]
    assert "paired_improvement_interval" not in result["policies"]["43"]
    assert set(result["policies"]) == {"42", "43"}
    assert "training_seed_variation" not in result


class Episode:
    """One-step stand-in: scene identity and policy invocation are observable."""

    def __init__(self, case, planned=True, fail=False):
        self.case, self.planned, self.fail = case, planned, fail
        self.action_space = Box(-1., 1., (14,), dtype=np.float32)
        self.closed, self.action = False, None

    def reset(self, seed):
        assert seed == self.case["seed"]
        return np.array([seed], dtype=np.float32), {"plan_available": self.planned}

    def step(self, action):
        self.action = action
        if self.fail:
            raise FloatingPointError("physics became nonfinite")
        info = outcome(bool(self.planned and np.any(action)), self.planned)
        return np.array([0.]), 0., True, False, info

    def close(self):
        self.closed = True


def test_planning_failure_never_calls_policy_and_closes_environment():
    episode = Episode({"seed": 42}, planned=False)

    def forbidden(_):
        raise AssertionError("Policy must not run without a plan")

    result = rollout(lambda case: episode, episode.case, forbidden)
    assert not result["success"] and not result["plan_available"]
    assert episode.closed
    np.testing.assert_array_equal(episode.action, np.zeros(14))


def test_execution_error_is_recorded_not_resampled():
    episode = Episode({"seed": 42}, fail=True)
    result = rollout(lambda case: episode, episode.case)
    assert result["error_phase"] == "execution"
    assert result["plan_available"] and not result["success"]
    assert result["status"] == "invalid_numerics"
    assert episode.closed


def test_user_interruption_is_not_scored_as_a_task_failure():
    episode = Episode({"seed": 42})

    def interrupt(_):
        raise ViewerClosed("User closed viewer")

    with pytest.raises(ViewerClosed):
        rollout(lambda case: episode, episode.case, interrupt)
    assert episode.closed


def test_reset_error_after_planning_keeps_plan_available():
    episode = Episode({"seed": 42})
    episode.plan_available = True

    def reset(seed):
        raise RuntimeError("Initial command solver failed after planning")

    episode.reset = reset
    result = rollout(lambda case: episode, episode.case)
    assert result["plan_available"] and not result["completed"]
    assert result["error_phase"] == "reset"


def test_paired_evaluation_receives_identical_recorded_cases(tmp_path):
    cases, seen = [{"seed": 11}, {"seed": 12}], []

    def make_env(case):
        seen.append(deepcopy(case))
        return Episode(case)

    result = evaluate_cases(make_env, cases, {"42": lambda obs: np.ones(14)},
                            tmp_path / "result", {"split": "development"})
    assert seen == [cases[0], cases[0], cases[1], cases[1]]
    assert result["baseline"]["success_rate"] == 0
    assert result["policies"]["42"]["success_rate"] == 1
    assert result["policies"]["42"]["paired_improvement"] == 1
    with (tmp_path / "result" / "summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    assert [float(row["success_rate"]) for row in summary] == [0., 1.]
    assert not (tmp_path / "result" / "results.json").exists()
    with pytest.raises(FileExistsError):
        evaluate_cases(make_env, cases, {"42": lambda obs: np.ones(14)},
                       tmp_path / "result", {})


@pytest.mark.parametrize("policy_count", [1, 2])
def test_evaluation_prints_short_labels_and_progress(tmp_path, capsys, policy_count):
    names = [f"runs/example/checkpoints/step_{index:09d}" for index in range(policy_count)]
    policies = {name: (lambda obs: np.ones(14)) for name in names}
    result = evaluate_cases(Episode, [{"seed": 11}, {"seed": 12}], policies,
                            tmp_path / "results", {})
    lines = capsys.readouterr().out.splitlines()
    labels = ["PPO"] if policy_count == 1 else ["PPO 1", "PPO 2"]
    assert lines[:policy_count] == [f"{label} checkpoint: {name}"
                                    for label, name in zip(labels, names)]
    for index, seed in enumerate((11, 12), start=1):
        assert lines[policy_count + index - 1] == (
            f"Evaluation {index}/2 | seed {seed} | Baseline: FAIL | "
            + " | ".join(f"{label}: SUCCESS" for label in labels))
    assert list(result["policies"]) == names


def split_config():
    return {"validation": {"seed": 97001, "episodes": 40},
            "test": {"seed": 96001, "episodes": 3}}


@pytest.mark.parametrize("split,prepare", [
    ("test", prepare_test_cases),
])
def test_manual_cases_use_consecutive_shared_sampler_seeds(split, prepare):
    environment = load_yaml("configs/environment.yaml")
    config = split_config()
    first = config[split]["seed"]
    seeds = list(range(first, first + 3))
    cases = prepare(environment, config)
    assert [case["seed"] for case in cases] == seeds
    assert cases == [sample_case(environment, seed) for seed in seeds]
    assert all(case["sampling"]["attempts"] >= 1 for case in cases)
    config[split]["seed"] += 1
    config[split]["episodes"] = 2
    assert prepare(environment, config) == cases[1:]


@pytest.mark.parametrize("prepare", [prepare_test_cases])
def test_manual_cases_are_reproducible_and_leave_global_rng_unchanged(prepare):
    environment = load_yaml("configs/environment.yaml")
    config = split_config()
    random_before = np.random.get_state()
    cases = prepare(environment, config)
    random_after = np.random.get_state()
    assert random_before[0] == random_after[0]
    np.testing.assert_array_equal(random_before[1], random_after[1])
    assert random_before[2:] == random_after[2:]
    assert prepare(environment, config) == cases


@pytest.mark.parametrize("split,prepare", [
    ("test", prepare_test_cases),
])
def test_manual_cases_need_no_files_or_reserved_seed_domains(tmp_path, monkeypatch, split, prepare):
    import rl.splits as splits

    def forbidden_io(*args, **kwargs):
        raise AssertionError("Seeded evaluation must not read or write case files")

    environment = load_yaml("configs/environment.yaml")
    monkeypatch.setattr(splits, "ROOT", tmp_path)
    monkeypatch.setattr(Path, "read_text", forbidden_io)
    monkeypatch.setattr(Path, "write_text", forbidden_io)
    config = split_config()
    config[split]["seed"] = 2**32 - 3
    cases = prepare(environment, config)
    assert [case["seed"] for case in cases] == list(range(2**32 - 3, 2**32))
    assert prepare(environment, config) == cases
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("split,prepare", [
    ("test", prepare_test_cases),
])
def test_manual_sampling_errors_are_not_replaced_with_another_seed(monkeypatch, split, prepare):
    import rl.splits as splits

    seen = []

    def sample(environment, seed):
        seen.append(seed)
        if seed == 2:
            raise ValueError("Invalid scene configuration")
        return {"seed": seed}

    monkeypatch.setattr(splits, "sample_case", sample)
    config = {split: {"seed": 1, "episodes": 3}}
    with pytest.raises(ValueError, match="Invalid scene configuration"):
        prepare({}, config)
    assert seen == [1, 2]


def test_periodic_cases_are_fixed_and_leave_global_rng_unchanged(tmp_path):
    environment = load_yaml("configs/environment.yaml")
    config = split_config()
    random_before = np.random.get_state()
    cases = prepare_validation_cases(environment, config)
    random_after = np.random.get_state()
    assert random_before[0] == random_after[0]
    np.testing.assert_array_equal(random_before[1], random_after[1])
    assert random_before[2:] == random_after[2:]
    assert cases == prepare_validation_cases(environment, config)
    assert len(cases) == config["validation"]["episodes"]
    # Training draws one scene seed per reset; the same chosen master seed must
    # identify the same sequence, whether drawn one at a time or for evaluation.
    training_rng = np.random.default_rng(config["validation"]["seed"])
    expected = [int(training_rng.integers(0, 2**32)) for _ in cases]
    assert [case["seed"] for case in cases] == expected
    assert any(case["seed"] >= 1_000_000 for case in cases)
    assert not (tmp_path / "held_out.json").exists()
    assert not (tmp_path / "development.json").exists()
    config["validation"]["seed"] += 1
    assert cases != prepare_validation_cases(environment, config)


def test_periodic_cases_allow_full_uint32_range_and_do_not_filter_seed_reuse(monkeypatch):
    import rl.splits as splits

    class Generator:
        def integers(self, low, high, *, size):
            assert (low, high, size) == (0, 2**32, 3)
            return np.array([0, 2**32 - 1, 0], dtype=np.int64)

    def make_rng(seed):
        assert seed == 2
        return Generator()

    def forbidden_read(*args, **kwargs):
        raise AssertionError("Periodic evaluation must not inspect other experiment splits")

    monkeypatch.setattr(splits.np.random, "default_rng", make_rng)
    monkeypatch.setattr(Path, "read_text", forbidden_read)
    monkeypatch.setattr(splits, "sample_case", lambda environment, seed: {"seed": seed})
    config = {"validation": {"seed": 2, "episodes": 3}}
    assert prepare_validation_cases({}, config) == [{"seed": 0}, {"seed": 2**32 - 1}, {"seed": 0}]


@pytest.mark.parametrize("section,key,value", [
    (None, "checkpoint_every_steps", 0), (None, "checkpoint_every_steps", 1.5),
    ("validation", "every_steps", 0), ("validation", "every_steps", True),
    ("validation", "episodes", -1), ("validation", "episodes", 1.5),
    ("validation", "seed", -1), ("validation", "seed", 2**32),
])
def test_periodic_configuration_rejects_invalid_settings(section, key, value):
    from rl.config import load_config, validate_config

    config = load_config()
    target = config if section is None else config[section]
    target[key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_periodic_settings_and_final_test_count_are_explicit():
    from rl.config import load_config

    config = load_config()
    raw = load_yaml("configs/rl.yaml")
    assert config["checkpoint_every_steps"] == raw["checkpoint_every_steps"]
    for section in ("validation", "test"):
        assert config[section] == raw[section]
    assert config["test"]["episodes"] == 500
    assert "evaluation" not in config
    assert "held_out_cases" not in config["validation"]
    assert "development_cases" not in config["validation"]


@pytest.mark.parametrize("key,value", [
    ("held_out_cases", "data/evaluation/held_out_500.json"),
    ("development_cases", ["data/evaluation/valid_geometry.json"]),
])
def test_removed_case_file_settings_are_not_supported(key, value):
    from rl.config import load_config, validate_config

    config = load_config()
    config["validation"][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_baseline_only_summary_and_episode_records(tmp_path):
    result = evaluate_cases(Episode, [{"seed": 11}], {}, tmp_path / "baseline", {})
    assert result["policies"] == {}
    assert result["baseline"]["count"] == 1
    with (tmp_path / "baseline" / "episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["policy"] == "baseline"
