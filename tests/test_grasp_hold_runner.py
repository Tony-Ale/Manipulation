"""Runner wiring checks; shared training and physical evaluation are mocked."""
import json
from pathlib import Path
import pytest
from outputs.protected_force_20261109 import acquisition_credit12k as runner
from outputs.protected_force_20261109 import grasp_hold12k as hold_runner
from outputs.protected_force_20261109.acquisition_credit import AcquisitionEnv, AcquisitionPolicy, AcquisitionPPO
from outputs.protected_force_20261109.grasp_hold_credit import GraspHoldEnv


@pytest.fixture
def mocked_run(tmp_path, monkeypatch):
    setup = tmp_path/'settings.json'
    setup.write_text(json.dumps({'config': {'ppo': {'n_steps': 1024}}}))
    monkeypatch.setattr(runner, 'SETUP', setup)
    monkeypatch.setattr(runner, 'historical_screen', lambda:{'reused_reference': True})
    seen = {}

    def verify(*args, output, **kwargs):
        seen['verified_output'] = Path(output)

    def shared_main(**kwargs):
        seen.update(kwargs)
        shared = runner.shared
        assert shared.MergedPPO is AcquisitionPPO
        assert kwargs['policy_class'] is AcquisitionPolicy
        assert kwargs['native92'] is True
        assert shared.GENERATOR == setup.parent/'bootstrap/grasp_generator.pt'
        assert shared.TEACHER == setup.parent/'combined_force_teacher.pt'
        shared.OUT.mkdir()
        shared.write_json(shared.OUT/'manifest.json', {'status': 'force_warmup'})
        shared.verify_execution(None, None, None)
        # This is the point immediately before the actual runner calls learn.
        seen['before_learning'] = json.loads((shared.OUT/'experiment.json').read_text())
        runner.snapshot_eval.evaluate(None)
        seen['deferred'] = json.loads((shared.OUT/'evaluation_status.json').read_text())
        shared.write_json(shared.OUT/'manifest.json', {'status': 'complete', 'actual_timesteps': shared.STEPS})

    monkeypatch.setattr(runner, 'verify', verify)
    monkeypatch.setattr(runner.shared, 'main', shared_main)
    return seen


def test_original_runner_keeps_legacy_objective_and_defers_evaluation(tmp_path, mocked_run):
    output = tmp_path/'legacy'
    default_output = runner.OUT
    original_evaluate = runner.snapshot_eval.evaluate
    runner.main(output=output)
    assert mocked_run['env_class'] is AcquisitionEnv
    assert mocked_run['verified_output'] == output
    metadata = mocked_run['before_learning']
    assert metadata['name'] == 'acquisition'
    assert 'worst observed airborne' in metadata['acquisition_reward']
    assert 'lift_off end' in metadata['boundary']
    assert 'grasp_hold_reward' not in metadata
    assert mocked_run['deferred']['status'] == 'pending_training_screen'
    assert runner.OUT == default_output
    assert runner.snapshot_eval.evaluate is original_evaluate
    manifest = json.loads((output/'manifest.json').read_text())
    assert manifest['status'] == 'training_complete_screen_pending'
    assert manifest['local_objective'] == 'acquisition'


def test_hold_runner_has_accurate_metadata_before_learning_and_afterwards(tmp_path, mocked_run):
    output = tmp_path/'hold'
    hold_runner.main(steps=2048, output=output)
    assert mocked_run['env_class'] is GraspHoldEnv
    metadata = mocked_run['before_learning']
    assert metadata['name'] == 'grasp_and_hold'
    assert 'acquisition_reward' not in metadata
    assert 'grasp_hold_return' in metadata['episode_metric']
    assert 'release_started' in metadata['boundary']
    assert metadata['task_reward_unchanged'] and metadata['action_mapping_unchanged']
    assert not metadata['production_changed']
    assert mocked_run['deferred']['status'] == 'pending_training_screen'
    manifest = json.loads((output/'manifest.json').read_text())
    assert manifest['actual_timesteps'] == 2048
    assert manifest['status'] == 'training_complete_screen_pending'
    assert manifest['local_objective'] == 'grasp_and_hold'
    assert manifest['environment_class'].endswith('.GraspHoldEnv')
    assert 'separate grasp_and_hold advantage' in manifest['ppo_algorithm']


@pytest.mark.parametrize('steps', [0, 1025])
def test_invalid_budget_never_enters_training(tmp_path, mocked_run, steps):
    output = tmp_path/'invalid'
    with pytest.raises(ValueError, match='whole-rollout'):
        hold_runner.main(steps=steps, output=output)
    assert mocked_run == {}
    assert not output.exists()
