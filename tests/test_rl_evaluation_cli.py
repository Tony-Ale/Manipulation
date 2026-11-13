"""CLI comparisons identify saved bundles, not an enforced training-seed schedule."""

import json
import csv
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from environment.cases import sample_case
from environment.config import load_yaml, write_json
import rl.evaluate as evaluation
from rl.evaluate import evaluate_cases


@pytest.fixture
def evaluation_cli(tmp_path, monkeypatch):
    """Use inert artifact files and stub inference; never construct or train a policy."""
    import rl.config
    import rl.env
    import rl.training

    environment = load_yaml("configs/environment.yaml")
    controller = {"demonstration": "test"}
    config = {"device": "cpu",
              "validation": {"seed": 11, "episodes": 2},
              "test": {"seed": 101, "episodes": 3}}
    monkeypatch.setattr(evaluation, "load_yaml", lambda path: (
        environment if path == "configs/environment.yaml" else controller))
    monkeypatch.setattr(rl.config, "load_config", lambda path: config)
    monkeypatch.setattr(evaluation, "source_hashes", lambda: {})

    def forbidden_environment(*args, **kwargs):
        raise AssertionError("CLI bookkeeping must not construct an environment in this test")

    monkeypatch.setattr(rl.env, "ResidualEnv", forbidden_environment)
    bundles, normalizers, captured = [], [], {}
    for name in ("best", "final"):
        path = tmp_path / name
        path.mkdir()
        write_json(path / "configuration.json", {"seed": 42})
        write_json(path / "manifest.json", {
            "status": "complete", "resolved_environment": environment,
            "resolved_controller": controller})
        (path / "policy.zip").write_bytes(b"inert test artifact")
        (path / "normalization.pkl").write_bytes(b"inert test artifact")
        bundles.append(path)

    def load_agent(path, make_env, device):
        value = bundles.index(path) + 1
        normalizer = SimpleNamespace(training=True, norm_reward=True, closed=False,
                                     normalize_obs=lambda observation: observation)
        normalizer.close = lambda: setattr(normalizer, "closed", True)
        normalizers.append(normalizer)
        model = SimpleNamespace(num_timesteps=value * 10,
                                predict=lambda observation, deterministic: (
                                    np.full(14, value), None))
        return model, normalizer

    def evaluate_cases(make_env, cases, policies, output, manifest, **options):
        captured.update(manifest=manifest, cases=cases, output=output,
                        actions={key: predict(np.zeros(1)) for key, predict in policies.items()})

    monkeypatch.setattr(rl.training, "load_agent", load_agent)
    monkeypatch.setattr(evaluation, "evaluate_cases", evaluate_cases)

    def invoke(*paths, split="test"):
        arguments = ["rl.evaluate", "--split", split, "--output", str(tmp_path / "results")]
        for path in paths:
            arguments.extend(("--policy", str(path)))
        monkeypatch.setattr(sys, "argv", arguments)
        evaluation.main()

    config["test"].update(policy=str(bundles[0]), output=str(tmp_path / "configured_results"))
    return SimpleNamespace(invoke=invoke, bundles=bundles, normalizers=normalizers, config=config,
                           captured=captured, environment=environment)


def test_cli_compares_same_seed_checkpoints_by_bundle_directory(evaluation_cli):
    run = evaluation_cli
    run.invoke(*run.bundles)
    keys = [str(path.resolve()) for path in run.bundles]
    assert list(run.captured["actions"]) == keys
    for index, key in enumerate(keys, start=1):
        np.testing.assert_array_equal(run.captured["actions"][key], np.full(14, index))
        assert run.captured["manifest"]["policies"][key]["seed"] == 42
    assert all(item.closed and not item.training and not item.norm_reward for item in run.normalizers)


def test_cli_rejects_duplicate_resolved_bundle(evaluation_cli):
    run = evaluation_cli
    path = run.bundles[0]
    with pytest.raises(ValueError, match="supplied more than once"):
        run.invoke(path, path / ".." / path.name)
    assert len(run.normalizers) == 1
    assert run.normalizers[0].closed
    assert not run.captured


@pytest.mark.parametrize("split,first,count", [("validation", 11, 2), ("test", 101, 3)])
def test_cli_generates_and_records_identical_cases_without_input_json(
        evaluation_cli, monkeypatch, tmp_path, split, first, count):
    """Exercise generation and paired output with stub rollouts, not robot evaluation."""
    run = evaluation_cli
    seen = []

    def record_rollout(make_env, case, predict=None):
        seen.append(case.copy())
        return {"success": predict is not None, "completed": True, "plan_available": True}

    # Restore the real paired writer, while keeping inference and simulation inert.
    monkeypatch.setattr(evaluation, "evaluate_cases", evaluate_cases)
    # This root has policy bundles but no development/held-out input files.
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(evaluation, "rollout", record_rollout)
    run.invoke(*run.bundles, split=split)
    seeds = (list(range(first, first + count)) if split == "test" else
             [int(seed) for seed in np.random.default_rng(first).integers(0, 2**32, size=count)])
    expected = [sample_case(run.environment, seed) for seed in seeds]
    assert seen == [case for case in expected for _ in range(3)]
    assert not (tmp_path / "data").exists()
    manifest = json.loads((tmp_path / "results" / "manifest.json").read_text())
    assert manifest["split"] == split
    assert manifest["case_source"] == {
        "method": "sequential_seeds" if split == "test" else "private_rng", "seed": first, "count": count}
    assert "cases" not in manifest
    assert manifest["case_sha256"] == evaluation.digest(expected)
    assert "case_file_sha256" not in manifest
    with (tmp_path / "results" / "summary.csv").open() as stream:
        for row in csv.DictReader(stream):
            expected_count = (count if row["object_type"] == "all" else
                              sum(case["object_type"] == row["object_type"] for case in expected))
            assert int(row["count"]) == expected_count
    with (tmp_path / "results" / "episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == count * 2
    assert {int(row["seed"]) for row in rows} == set(seeds)


def test_cli_uses_configured_paths(evaluation_cli, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["rl.evaluate"])
    evaluation.main()
    assert evaluation_cli.captured["output"].name == "configured_results"
    assert len(evaluation_cli.captured["actions"]) == 1
    assert evaluation_cli.captured["manifest"]["split"] == "test"
    assert [case["seed"] for case in evaluation_cli.captured["cases"]] == [101, 102, 103]


def test_validation_override_uses_validation_settings(evaluation_cli):
    evaluation_cli.invoke(*evaluation_cli.bundles, split="validation")
    assert len(evaluation_cli.captured["cases"]) == 2


def test_cli_records_revised_settings_without_rewriting_checkpoint(evaluation_cli):
    run = evaluation_cli
    snapshots = [(path / "manifest.json").read_bytes() for path in run.bundles]
    run.environment["scene"]["carton_mass"] *= 2
    run.invoke(*run.bundles)
    assert run.captured["manifest"]["environment"]["scene"]["carton_mass"] == run.environment["scene"]["carton_mass"]
    assert [(path / "manifest.json").read_bytes() for path in run.bundles] == snapshots


def test_baseline_only_does_not_load_a_policy(evaluation_cli, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["rl.evaluate", "--baseline-only", "--split", "validation"])
    evaluation.main()
    assert not evaluation_cli.normalizers
    assert evaluation_cli.captured["actions"] == {}
    assert len(evaluation_cli.captured["cases"]) == 2
