"""An early rejection must never be presented as a full-bank score."""
import json
from types import SimpleNamespace

import pytest

from outputs.mug_clean_fresh_20261103 import snapshot_eval as experiment


@pytest.mark.parametrize('failures,expected_count,status,maximum', [
    (6, 9, 'stopped_unable_to_reach_target', 44),
    (5, 50, 'complete', 45),
])
def test_target_rejection_preserves_denominator(tmp_path, monkeypatch, failures, expected_count, status, maximum):
    run = tmp_path / 'run'; run.mkdir()
    (run / 'manifest.json').write_text(json.dumps(dict(resolved_environment={}, resolved_controller={})))
    (run / 'configuration.json').write_text('{}')
    checkpoint = run / 'checkpoints/step_000025000'
    closed = []

    def load(path, factory):
        assert path == checkpoint
        return SimpleNamespace(num_timesteps=25000), SimpleNamespace(close=lambda: closed.append(True))

    monkeypatch.setattr(experiment, 'load_agent', load)
    monkeypatch.setattr(experiment, 'rollout', lambda factory, case, predict: dict(
        success=not 3 <= case['seed'] < 3+failures, plan_available=True, completed=True, collision_seconds=0.))
    monkeypatch.setattr(experiment, 'record_episode', lambda *args: None)
    monkeypatch.setattr(experiment, 'record_summary', lambda *args: None)
    output = tmp_path / 'evaluation'
    cases = [dict(seed=i, object_type='test') for i in range(50)]
    experiment.evaluate(run, cases, output, 'candidate', None,
        checkpoint=checkpoint, target_successes=45)
    result = json.loads((output / 'summary.json').read_text())
    assert result['status'] == status
    assert result['observed_scenes'] == result['policies']['candidate']['count'] == expected_count
    assert result['expected_scenes'] == 50
    assert result['maximum_possible_successes'] == maximum
    assert closed == [True]
