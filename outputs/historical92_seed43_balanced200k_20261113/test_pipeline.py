"""Experimental integration checks: no training and no episode simulation."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest

from controller.acquisition import GraspAcquisition
from outputs.historical92_seed43_balanced200k_20261113 import evaluate, run, runtime
from outputs.historical92_seed43_balanced200k_20261113.unloaded_effort import control
from outputs.merged_best_100k_corrections import fingers


def test_import_does_not_install_the_correction():
    original = GraspAcquisition.pressure_command
    importlib.reload(runtime)
    importlib.reload(run)
    assert GraspAcquisition.pressure_command is original


@pytest.mark.parametrize('raise_inside', [False, True])
def test_control_scope_installs_exact_tested_method_and_restores_previous(monkeypatch, raise_inside):
    def previous(*args, **kwargs):
        raise AssertionError('This check must not execute physics')

    monkeypatch.setattr(GraspAcquisition, 'pressure_command', previous)
    try:
        with runtime.control_scope():
            assert GraspAcquisition.pressure_command is fingers.pressure_command
            if raise_inside:
                raise RuntimeError('scope cleanup check')
    except RuntimeError as error:
        assert str(error) == 'scope cleanup check'
    assert GraspAcquisition.pressure_command is previous


def test_disabled_scope_keeps_original_behavior():
    original = GraspAcquisition.pressure_command
    with runtime.control_scope(enabled=False):
        assert GraspAcquisition.pressure_command is original
    assert GraspAcquisition.pressure_command is original


@pytest.mark.parametrize('enabled', [False, True])
def test_provenance_identifies_actual_correction_source(enabled):
    provenance = runtime.control_provenance(enabled=enabled)
    assert provenance['unloaded_effort_correction'] is enabled
    source = control.__file__ if enabled else 'controller/acquisition.py'
    assert provenance['unloaded_effort_source_sha256'] == hashlib.sha256(
        Path(source).read_bytes()).hexdigest()


@pytest.mark.parametrize('enabled, explicit_name', [(True, None), (False, None), (True, 'fresh_correction_test')])
def test_main_selects_isolated_output_and_scopes_correction(monkeypatch, enabled, explicit_name):
    original = GraspAcquisition.pressure_command
    shared_root, shared_run = run.shared.ROOT, run.shared.RUN
    shared_cases = run.shared.prepare_test_cases
    calls = []

    def fake_main(*, seed, experiment_provenance):
        calls.append((seed, experiment_provenance))
        expected_name = explicit_name or run.ROOT.name + ('_unloaded_effort' if enabled else '')
        assert run.shared.RUN == Path('runs') / expected_name
        assert run.shared.prepare_test_cases is run.balanced_cases
        expected = control.pressure_command if enabled else original
        assert GraspAcquisition.pressure_command is expected

    monkeypatch.setattr(run.shared, 'main', fake_main)
    run.main(run_id=explicit_name, unloaded_effort=enabled)
    assert calls == [(43, runtime.control_provenance(enabled=enabled))]
    assert GraspAcquisition.pressure_command is original
    assert run.shared.ROOT == shared_root and run.shared.RUN == shared_run
    assert run.shared.prepare_test_cases is shared_cases


def test_main_restores_all_overrides_if_runner_fails(monkeypatch):
    original = GraspAcquisition.pressure_command
    shared_root, shared_run = run.shared.ROOT, run.shared.RUN
    shared_cases = run.shared.prepare_test_cases

    def fail(**kwargs):
        assert GraspAcquisition.pressure_command is fingers.pressure_command
        raise RuntimeError('runner failure')

    monkeypatch.setattr(run.shared, 'main', fail)
    with pytest.raises(RuntimeError, match='runner failure'):
        run.main()
    assert GraspAcquisition.pressure_command is original
    assert run.shared.ROOT == shared_root and run.shared.RUN == shared_run
    assert run.shared.prepare_test_cases is shared_cases


CHECKPOINT = Path('runs') / run.ROOT.name / 'checkpoints/postupdate_000100352'


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('raise_inside', [False, True])
def test_evaluation_installs_matching_controller_reward_approach_and_modes(
        monkeypatch, tmp_path, enabled, raise_inside):
    original = GraspAcquisition.pressure_command
    original_reward = evaluate.adapter.grasp_objective
    original_env = evaluate.snapshot_eval.ResidualEnv
    requested_modes = []

    def generate(self, points, context, count):
        requested_modes.append(count)
        return count

    monkeypatch.setattr(evaluate.Generator, 'generate', generate)
    monkeypatch.setattr(evaluate, 'source_hashes', lambda: {'production': 'unchanged'})

    def inspect_factory(run_path, cases, output, name, network, *, checkpoint):
        assert checkpoint == CHECKPOINT.resolve()
        assert run_path == CHECKPOINT.resolve().parent.parent
        expected = control.pressure_command if enabled else control.ORIGINAL_PRESSURE_COMMAND
        assert GraspAcquisition.pressure_command is expected
        assert evaluate.adapter.grasp_objective is evaluate.grasp_objective
        assert evaluate.snapshot_eval.ResidualEnv is evaluate.SafeApproachEnv
        assert not network.training and not any(p.requires_grad for p in network.parameters())
        assert network.generate(None, None, 1) == network.proposals
        assert requested_modes == [network.proposals]
        if raise_inside:
            raise RuntimeError('evaluation failure')

    monkeypatch.setattr(evaluate.snapshot_eval, 'evaluate', inspect_factory)
    if raise_inside:
        with pytest.raises(RuntimeError, match='evaluation failure'):
            evaluate.evaluate(CHECKPOINT, tmp_path, cases=[{'seed': 96074}], unloaded_effort=enabled)
    else:
        evaluate.evaluate(CHECKPOINT, tmp_path, cases=[{'seed': 96074}], unloaded_effort=enabled)
    identity = json.loads((tmp_path / 'identity.json').read_text())
    assert identity['unloaded_effort_correction'] is enabled
    for name in ('manifest.json', 'configuration.json'):
        assert identity['settings_sha256'][name] == hashlib.sha256(
            (CHECKPOINT.parent.parent / name).read_bytes()).hexdigest()
    assert GraspAcquisition.pressure_command is original
    assert evaluate.adapter.grasp_objective is original_reward
    assert evaluate.snapshot_eval.ResidualEnv is original_env
    assert evaluate.Generator.generate is generate


def test_evaluation_refuses_to_reuse_results_from_another_variant(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(evaluate, 'source_hashes', lambda: {'production': 'unchanged'})
    monkeypatch.setattr(evaluate.snapshot_eval, 'evaluate', lambda *a, **k: calls.append(True))
    cases = [{'seed': 96074}]
    evaluate.evaluate(CHECKPOINT, tmp_path, cases=cases)
    evaluate.evaluate(CHECKPOINT, tmp_path, cases=cases)  # Matching resumable evaluation is allowed.
    with pytest.raises(ValueError, match='new output directory'):
        evaluate.evaluate(CHECKPOINT, tmp_path, cases=cases, unloaded_effort=False)
    with pytest.raises(ValueError, match='new output directory'):
        evaluate.evaluate(CHECKPOINT, tmp_path, cases=[{'seed': 96045}])
    assert calls == [True, True]


def test_evaluation_does_not_reuse_unversioned_historical_results(monkeypatch, tmp_path):
    record = tmp_path / '96074.json'
    record.write_text('{"success": false}')
    monkeypatch.setattr(evaluate, 'source_hashes', lambda: {'production': 'unchanged'})
    monkeypatch.setattr(evaluate.snapshot_eval, 'evaluate', lambda *a, **k: pytest.fail('Evaluation ran'))
    with pytest.raises(ValueError, match='existing results'):
        evaluate.evaluate(CHECKPOINT, tmp_path, cases=[{'seed': 96074}])
    assert record.read_text() == '{"success": false}'
    assert not (tmp_path / 'identity.json').exists()

