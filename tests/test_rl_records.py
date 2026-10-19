"""Compact records retain outcomes and statistics without nested diagnostics."""

import csv

from environment.config import write_json
from rl.evaluate import summarize
from rl.records import record_episode, record_summary
from rl.training import checkpoint_metadata


def test_compact_results_preserve_paired_statistics(tmp_path):
    def outcome(success, planned=True):
        return {"success": success, "plan_available": planned, "completed": planned,
                "status": "complete" if planned else "planning_failed",
                "metrics": {"unused_detail": list(range(100))}}

    rows = [
        {"case": {"seed": 1, "unused_scene": [1, 2, 3]}, "baseline": outcome(False),
         "policies": {"current": outcome(True)}},
        {"case": {"seed": 2}, "baseline": outcome(True),
         "policies": {"current": outcome(False, False)}},
    ]
    for row in rows:
        record_episode(tmp_path, 50, row)
    summary = summarize(rows)
    record_summary(tmp_path, 50, summary)
    with (tmp_path / "episodes.csv").open() as stream:
        episodes = list(csv.DictReader(stream))
    assert len(episodes) == 2
    assert episodes[1]["policy_failure"] == "planning_failed"
    assert episodes[0]["policy_failure"] == ""
    assert "unused" not in (tmp_path / "episodes.csv").read_text()
    with (tmp_path / "summary.csv").open() as stream:
        records = list(csv.DictReader(stream))
    policy = records[1]
    assert int(policy["gained"]) == int(policy["lost"]) == 1
    assert int(policy["count"]) == 2  # Failed planning stays in the denominator.
    assert int(policy["planning_failures"]) == 1
    assert float(policy["success_rate"]) == summary["policies"]["current"]["success_rate"]
    assert float(policy["paired_improvement"]) == 0
    assert not {"confidence_level", "success_lower", "success_upper",
                "paired_lower", "paired_upper"}.intersection(policy)


def test_checkpoint_reads_shared_run_metadata(tmp_path):
    write_json(tmp_path / "configuration.json", {"seed": 42})
    write_json(tmp_path / "manifest.json", {"status": "running", "source_sha256": {"test": "hash"}})
    path = tmp_path / "checkpoints" / "step_000000050"
    path.mkdir(parents=True)
    write_json(path / "manifest.json", {"status": "complete", "actual_timesteps": 50})
    config, manifest = checkpoint_metadata(path)
    assert config == {"seed": 42}
    assert manifest == {"status": "complete", "actual_timesteps": 50, "source_sha256": {"test": "hash"}}
    assert not (path / "configuration.json").exists()
