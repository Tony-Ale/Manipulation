"""Evaluation selects one controller and counts every scene, including planning failures."""

import csv
from collections import Counter

import pytest

from environment.cases import sample_case
from environment.config import load_yaml
from rl.config import load_config, validate_config
from rl.evaluate import evaluate_cases, rollout
from rl.splits import case_seeds, prepare_cases


def test_evaluation_uses_consecutive_replayable_seeds():
    config = load_config()
    config["test"].update(seed=2**32 - 2, episodes=2, balance_objects=False)
    assert list(case_seeds({}, validate_config(config)["test"])) == [2**32 - 2, 2**32 - 1]
    config["test"]["episodes"] = 3
    with pytest.raises(ValueError, match="maximum episode seed"):
        validate_config(config)


def test_balancing_uses_the_first_eligible_seeds_and_only_builds_kept_scenes(monkeypatch):
    domain = load_yaml("configs/environment.yaml")
    domain["objects"]["types"] = ["cup", "bottle", "mug"]
    built = []

    def build(domain, seed):
        built.append(seed)
        return sample_case(domain, seed)

    monkeypatch.setattr("rl.splits.sample_case", build)
    settings = {"seed": 96001, "episodes": 7, "balance_objects": True}
    balanced = prepare_cases(domain, settings)
    quotas = {"cup": 3, "bottle": 2, "mug": 2}
    assert Counter(c["object_type"] for c in balanced) == quotas
    assert built == [c["seed"] for c in balanced]

    # Independent reference: fully sample the same seeds, then take each type's first scenes.
    natural = [sample_case(domain, s) for s in range(settings["seed"], built[-1] + 1)]
    expected = []
    for kind, quota in quotas.items():
        matches = [case for case in natural if case["object_type"] == kind]
        expected.extend(matches[:quota])
    assert balanced == sorted(expected, key=lambda c: c["seed"])
    assert len(natural) > len(balanced)


def test_balance_switches_are_independent_and_respect_the_last_seed():
    config = load_config()
    del config["validation"]["balance_objects"]
    config["test"]["balance_objects"] = True
    resolved = validate_config(config)
    assert resolved["validation"]["balance_objects"] is False
    assert resolved["test"]["balance_objects"] is True
    domain = load_yaml("configs/environment.yaml")
    # The last four seeds only cover two of the four types.
    with pytest.raises(ValueError, match="Cannot balance"):
        prepare_cases(domain, {"seed": 2**32 - 4, "episodes": 4, "balance_objects": True})
    config["test"]["balance_objects"] = "false"
    with pytest.raises(ValueError, match="test.balance_objects"):
        validate_config(config)


def test_test_policy_defaults_to_baseline_and_rejects_null():
    config = load_config()
    del config["test"]["policy"]
    assert validate_config(config)["test"]["policy"] == "baseline"
    config["test"]["policy"] = None
    with pytest.raises(ValueError, match=r"test\.policy"):
        validate_config(config)


@pytest.mark.parametrize("policy", ["baseline", "runs/example"])
def test_evaluation_runs_one_controller_per_scene(tmp_path, monkeypatch, policy):
    cases = [{"seed": 11, "object_type": "cup"}, {"seed": 12, "object_type": "l_block"}]
    is_baseline = policy == "baseline"
    predictor = None if is_baseline else object()
    seen = []

    def rollout(make_env, case, predict=None, *, policy_outputs=True):
        seen.append((case["seed"], predict, policy_outputs))
        planned = case["seed"] == 11
        return {"success": planned, "completed": planned, "plan_available": planned,
                **({} if planned else {"error_phase": "planning", "error": "all modes exhausted"})}

    monkeypatch.setattr("rl.evaluate.rollout", rollout)
    output = tmp_path / "evaluation"
    evaluate_cases(None, cases, output, {}, policy=policy, predict=predictor)
    assert seen == [(11, predictor, not is_baseline), (12, predictor, not is_baseline)]
    with (output / "summary.csv").open(newline="") as stream:
        summary = list(csv.DictReader(stream))
    assert {row["policy"] for row in summary} == {policy}
    overall, = (row for row in summary if row["object_type"] == "all")
    assert (overall["count"], overall["successes"], overall["planning_failures"]) == ("2", "1", "1")
    with (output / "episodes.csv").open(newline="") as stream:
        episodes = list(csv.DictReader(stream))
    assert [(row["seed"], row["policy"]) for row in episodes] == [("11", policy), ("12", policy)]
    selected, absent = ("baseline", "policy") if is_baseline else ("policy", "baseline")
    assert all(row[f"{absent}_success"] == "" for row in episodes)
    assert episodes[1][f"{selected}_error"] == "all modes exhausted"


def test_prediction_exception_stops_evaluation_and_closes_environment():
    class AcceptedPlan:
        closed = False

        def reset(self, **kwargs):
            return {}, {"plan_available": True}

        def close(self):
            self.closed = True

    env = AcceptedPlan()

    def broken_policy(observation):
        raise ValueError("invalid model input")

    with pytest.raises(RuntimeError, match="PPO prediction failed for seed 27: invalid model input") as caught:
        rollout(lambda case: env, {"seed": 27}, broken_policy)
    assert isinstance(caught.value.__cause__, ValueError)
    assert env.closed
