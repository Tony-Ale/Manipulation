"""Launch compatibility checks with saved settings and callback rows only."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch

from outputs.contact_million_20261113 import run as longer
from outputs.protected_force_20261109 import merged_native92
from outputs.protected_force_20261109.contact_ablation import run


@pytest.mark.parametrize('setting', (None, True, False))
def test_controller_comparison_allows_only_the_added_switch(setting):
    reference = {'ik': {'iterations': 100}, 'grasp': {'refinement_level': 1}}
    actual = deepcopy(reference)
    if setting is not None:
        actual['unloaded_finger_correction'] = setting
    before = deepcopy((actual, reference))
    merged_native92.assert_controller_compatible(actual, reference)
    assert (actual, reference) == before
    actual['ik']['iterations'] = 101
    with pytest.raises(AssertionError):
        merged_native92.assert_controller_compatible(actual, reference)


@pytest.mark.parametrize('setting', ('false', 0, 1, None))
def test_controller_comparison_rejects_invalid_switch(setting):
    with pytest.raises(ValueError):
        merged_native92.assert_controller_compatible({'unloaded_finger_correction': setting}, {})


@pytest.fixture
def callback(monkeypatch, tmp_path):
    current, reference = tmp_path / 'current', tmp_path / 'reference'
    current.mkdir()
    reference.mkdir()
    monkeypatch.setattr(run.shared, 'OUT', current)
    monkeypatch.setitem(run.RUNS, 'reference', reference)
    monkeypatch.setattr(run.PriorityEpisodes, '__init__', lambda self: setattr(self, 'rows', []))
    reference_row = {'step': 440, 'case': {'seed': 4}, 'success': True, 'reward_terms': {}}
    monkeypatch.setattr(run, 'records', lambda path: [deepcopy(reference_row)])

    def make(actual_switch, reference_switch):
        actual_controller = {} if actual_switch is None else {'unloaded_finger_correction': actual_switch}
        reference_controller = {} if reference_switch is None else {'unloaded_finger_correction': reference_switch}
        for directory, controller in ((current, actual_controller), (reference, reference_controller)):
            (directory / 'manifest.json').write_text(json.dumps({'resolved_controller': controller}))
        result = run.AblationEpisodes()
        result.model = SimpleNamespace(n_steps=1024)
        result.locals = {'dones': [], 'infos': []}
        result.num_timesteps = 440
        # Files are unnecessary once the reference regime is cached.
        (current / 'manifest.json').unlink()
        (reference / 'manifest.json').unlink()
        return result, deepcopy(reference_row)
    return make


@pytest.mark.parametrize('current, reference, same', [
    (True, None, False), (None, None, False), (False, None, True),
    (True, True, True), (False, False, True), (False, True, False),
])
def test_callback_compares_physical_outcomes_only_for_matching_controller(
        monkeypatch, callback, current, reference, same):
    instance, row = callback(current, reference)
    assert instance.compare_initial_physics is same
    row['success'] = False
    monkeypatch.setattr(run.PhysicalEpisodes, '_on_step', lambda self: (self.rows.append(row) or True))
    if same:
        with pytest.raises(AssertionError, match='Initial physical rollout'):
            instance._on_step()
    else:
        assert instance._on_step()


def test_callback_still_rejects_a_changed_scene_when_controller_differs(monkeypatch, callback):
    instance, row = callback(True, None)
    row['case'] = {'seed': 99}
    monkeypatch.setattr(run.PhysicalEpisodes, '_on_step', lambda self: (self.rows.append(row) or True))
    with pytest.raises(AssertionError, match='Training scene stream'):
        instance._on_step()


@pytest.mark.parametrize('setting', (True, False))
@pytest.mark.parametrize('changed', (None, 'resolved_environment', 'resolved_controller', 'terminal_failure'))
def test_long_contact_verification_accepts_only_the_intentional_setting(
        monkeypatch, tmp_path, setting, changed):
    actual, reference = tmp_path / 'actual', tmp_path / 'reference'
    actual.mkdir()
    reference.mkdir()
    monkeypatch.setattr(longer, 'OUT', actual)
    monkeypatch.setattr(longer, 'REFERENCE', reference)
    config = {'total_timesteps': longer.periodic.STEPS, 'validation': {'episodes': 100}, 'other': 7}
    old_config = {**config, 'total_timesteps': 50176}
    (actual / 'configuration.json').write_text(json.dumps(config))
    (reference / 'configuration.json').write_text(json.dumps(old_config))
    manifest = {'resolved_environment': {'timestep': .002},
                'resolved_controller': {'ik': {'iterations': 100}}, 'terminal_failure': {'penalty': 10.}}
    updated = deepcopy(manifest)
    updated['resolved_controller']['unloaded_finger_correction'] = setting
    if changed == 'resolved_controller':
        updated[changed]['ik']['iterations'] = 101
    elif changed is not None:
        updated[changed]['unexpected_change'] = True
    (actual / 'manifest.json').write_text(json.dumps(updated))
    (reference / 'manifest.json').write_text(json.dumps(manifest))
    state = {'weight': torch.zeros(1)}
    policy = SimpleNamespace(state_dict=lambda: state, optimizer=SimpleNamespace(state={}),
        features_extractor=SimpleNamespace(contact_projection=torch.nn.Parameter(torch.zeros(2, 2))),
        reference_encoder=SimpleNamespace(contact_projection=torch.zeros(2, 2)))
    model = SimpleNamespace(policy=policy, num_timesteps=0)
    monkeypatch.setattr(longer, 'ORIGINAL_VERIFY', lambda *args, **kwargs: None)
    monkeypatch.setattr(longer, 'load_from_zip_file', lambda *args, **kwargs: (None, {'policy': state}, None))
    monkeypatch.setattr(longer.contacts, 'check_production', lambda: 89)
    if changed is not None:
        with pytest.raises(AssertionError):
            longer.verify(model)
    else:
        longer.verify(model)
        assert (actual / 'experiment.json').exists()
