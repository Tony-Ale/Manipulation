"""Controller variant contracts through experimental entry points."""
import hashlib
import json
from inspect import getfile

import numpy as np
import pytest
import torch

from controller.acquisition import GraspAcquisition
from outputs.historical92_corrected_fresh500k_20261114 import run as longer
from outputs.historical92_seed43_balanced200k_20261113 import evaluate, run, runtime
from outputs.historical92_seed43_balanced200k_20261113.unloaded_effort import control
from outputs.merged_best_100k_corrections import fingers
from outputs.merged_best_100k_corrections.test_fingers import contacts, hold


COMMANDS = {'merged': fingers.pressure_command, 'reference': control.pressure_command,
            'off': control.ORIGINAL_PRESSURE_COMMAND}


def test_checked_in_default_is_merged():
    assert runtime.resolve_variant() == 'merged'


@pytest.mark.parametrize('variant', COMMANDS)
def test_configuration_selects_variant(tmp_path, variant):
    path = tmp_path / 'controller.yaml'
    path.write_text(f'unloaded_finger_correction: {json.dumps(variant)}\n')
    assert runtime.resolve_variant(config_path=path) == variant
    assert runtime.resolve_variant('merged', config_path=path) == 'merged'


@pytest.mark.parametrize('value', ['typo', '', True, False, None, 1, []])
def test_invalid_configuration_is_rejected(tmp_path, value):
    path = tmp_path / 'controller.yaml'
    path.write_text('unloaded_finger_correction: ' + json.dumps(value))
    with pytest.raises(ValueError):
        runtime.resolve_variant(config_path=path)


@pytest.mark.parametrize('variant', COMMANDS)
@pytest.mark.parametrize('loads', [[], [1., 2., 3.], [0., 2., 3.]])
def test_scope_executes_exact_selected_native_command(hold, variant, loads):
    original = GraspAcquisition.pressure_command
    rows = contacts(loads) if loads else []
    expected = COMMANDS[variant](hold, .6, contacts=rows)
    with runtime.control_scope(variant):
        assert GraspAcquisition.pressure_command is COMMANDS[variant]
        actual = hold.pressure_command(.6, contacts=rows)
    np.testing.assert_array_equal(actual, expected)
    assert GraspAcquisition.pressure_command is original


def test_nested_scopes_restore_the_previous_variant_after_exception():
    original = GraspAcquisition.pressure_command
    with runtime.control_scope('reference'):
        with pytest.raises(RuntimeError):
            with runtime.control_scope('merged'):
                assert GraspAcquisition.pressure_command is fingers.pressure_command
                raise RuntimeError('test cleanup')
        assert GraspAcquisition.pressure_command is control.pressure_command
        with runtime.control_scope('off'):
            assert GraspAcquisition.pressure_command is original
    assert GraspAcquisition.pressure_command is original


@pytest.mark.parametrize('variant', COMMANDS)
def test_provenance_hashes_selected_implementation(variant):
    result = runtime.control_provenance(variant)
    assert result['unloaded_finger_correction'] == variant
    assert result['unloaded_effort_correction'] is (variant != 'off')
    source = getfile(COMMANDS[variant])
    with open(source, 'rb') as handle:
        assert result['unloaded_effort_source_sha256'] == hashlib.sha256(handle.read()).hexdigest()


@pytest.mark.parametrize('variant', COMMANDS)
def test_main_entrypoints_install_the_selected_variant(monkeypatch, tmp_path, variant):
    path = tmp_path / 'controller.yaml'
    path.write_text(f'unloaded_finger_correction: {json.dumps(variant)}\n')
    calls = []

    def inspect_main(**kwargs):
        assert GraspAcquisition.pressure_command is COMMANDS[variant]
        assert kwargs['experiment_provenance']['unloaded_finger_correction'] == variant
        calls.append(kwargs)

    original = GraspAcquisition.pressure_command
    monkeypatch.setattr(run.shared, 'main', inspect_main)
    run.main(controller_config=path)
    longer.main(controller_config=path)
    assert len(calls) == 2
    assert GraspAcquisition.pressure_command is original


@pytest.fixture(scope='module')
def generator_state():
    return torch.load('runs/historical92_seed43_balanced200k_20261113/'
                      'checkpoints/postupdate_000100352/grasp_generator.pt',
                      weights_only=True, map_location='cpu')


@pytest.mark.parametrize('saved, override, expected', [
    ({'unloaded_finger_correction': 'merged'}, None, 'merged'),
    ({'unloaded_finger_correction': 'reference'}, None, 'reference'),
    ({'unloaded_finger_correction': 'off'}, None, 'off'),
    ({'unloaded_effort_correction': True}, None, 'reference'),
    ({'unloaded_effort_correction': False}, None, 'off'),
    ({}, None, 'merged'),
    ({'unloaded_finger_correction': 'reference'}, 'merged', 'merged'),
])
def test_evaluation_uses_saved_variant_or_explicit_override(
        monkeypatch, tmp_path, generator_state, saved, override, expected):
    directory = tmp_path / 'run'
    checkpoint = directory / 'checkpoints' / 'step_100'
    checkpoint.mkdir(parents=True)
    (directory / 'manifest.json').write_text(json.dumps(saved))
    (directory / 'configuration.json').write_text('{}')
    for name in ('policy.zip', 'normalization.pkl', 'grasp_generator.pt'):
        (checkpoint / name).write_bytes(b'identity fixture')
    monkeypatch.setattr(evaluate.torch, 'load', lambda *args, **kwargs: generator_state)
    monkeypatch.setattr(evaluate, 'source_hashes', lambda: {})
    calls = []

    def inspect_evaluation(run_path, cases, output, name, network, *, checkpoint):
        assert GraspAcquisition.pressure_command is COMMANDS[expected]
        assert output == directory / f'evaluations_fingers_{expected}' / checkpoint.name
        identity = json.loads((output / 'identity.json').read_text())
        assert identity['unloaded_finger_correction'] == expected
        calls.append(True)

    original = GraspAcquisition.pressure_command
    monkeypatch.setattr(evaluate.snapshot_eval, 'evaluate', inspect_evaluation)
    evaluate.evaluate(checkpoint, cases=[{'seed': 1}], finger_correction=override)
    assert calls == [True]
    assert GraspAcquisition.pressure_command is original
