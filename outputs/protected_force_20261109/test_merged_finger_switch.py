"""Merged-only configuration and instance isolation contracts."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from controller.acquisition import GraspAcquisition
from environment.config import load_yaml
from outputs.merged_best_100k_corrections import fingers
from outputs.merged_best_100k_corrections.test_fingers import hold
from outputs.protected_force_20261109 import merged_native92 as merged


@pytest.fixture
def factory(monkeypatch):
    def initialize(self, environment, controller, config):
        self.controller_config = controller
    monkeypatch.setattr(merged.shared.MergedEnv, '__init__', initialize)
    monkeypatch.setattr(merged.shared.MergedEnv, '_prepare_command', lambda self: None)
    return lambda config: merged.Native92Env({}, config, {})


@pytest.mark.parametrize('setting', (None, True, False))
def test_switch_and_command(factory, hold, setting):
    config = {} if setting is None else {'unloaded_finger_correction': setting}
    original_config = deepcopy(config)
    env = factory(config)
    assert 'unloaded_finger_correction' not in env.controller_config
    assert env.unloaded_finger_correction is (setting is not False)
    env.controller = SimpleNamespace(acquisition=hold)
    original = GraspAcquisition.pressure_command
    env._prepare_command()
    expected = fingers.pressure_command if setting is not False else original
    assert hold.pressure_command.__func__ is expected
    np.testing.assert_array_equal(hold.pressure_command(.5, contacts=[]),
                                  expected(hold, .5, contacts=[]))
    assert GraspAcquisition.pressure_command is original
    assert config == original_config
    bound = hold.pressure_command
    env._prepare_command()
    if setting is not False:
        assert hold.pressure_command is bound


def test_instances_and_reset_replacement_are_independent(factory, hold):
    enabled, disabled = factory({}), factory({'unloaded_finger_correction': False})
    other = deepcopy(hold)
    enabled.controller = SimpleNamespace(acquisition=hold)
    disabled.controller = SimpleNamespace(acquisition=other)
    enabled._prepare_command()
    disabled._prepare_command()
    assert hold.pressure_command.__func__ is fingers.pressure_command
    assert other.pressure_command.__func__ is GraspAcquisition.pressure_command
    replacement = deepcopy(other)
    enabled.controller.acquisition = replacement
    enabled._prepare_command()
    assert replacement.pressure_command.__func__ is fingers.pressure_command
    assert other.pressure_command.__func__ is GraspAcquisition.pressure_command


@pytest.mark.parametrize('value', ('false', 0, 1, None))
def test_invalid_switch_rejected(factory, value):
    with pytest.raises(ValueError, match='true or false'):
        factory({'unloaded_finger_correction': value})


def test_config_defaults_on():
    assert load_yaml(merged.Path(merged.__file__).with_name('merged_controller.yaml')) == {
        'unloaded_finger_correction': True}


@pytest.mark.parametrize('enabled', (True, False))
@pytest.mark.parametrize('contact_inputs', (False, True))
def test_real_reset_consumes_experimental_setting_before_native_planning(enabled, contact_inputs):
    import json
    from pathlib import Path

    import torch

    from controller.grasp_network import Generator
    from outputs.protected_force_20261109.contact_ablation.observations import ContactInputEnv

    root = Path('runs/historical92_seed43_balanced200k_20261113')
    manifest = json.loads((root / 'manifest.json').read_text())
    config = json.loads((root / 'configuration.json').read_text())
    environment = deepcopy(manifest['resolved_environment'])
    environment['viewer']['mode'] = 'off'
    controller = deepcopy(manifest['resolved_controller'])
    controller['unloaded_finger_correction'] = enabled
    original_config = deepcopy(controller)
    saved = torch.load(root / 'checkpoints/postupdate_000100352/grasp_generator.pt',
                       weights_only=True, map_location='cpu')
    network = Generator(saved['config']).eval()
    network.load_state_dict(saved['state'])
    cases = json.loads(Path('outputs/historical92_seed43_balanced200k_20261113/cases.json').read_text())
    case = next(case for case in cases if case['seed'] == 96074)
    env_type = ContactInputEnv if contact_inputs else merged.Native92Env
    env = env_type(environment, controller, config, case=case, grasp_network=network)
    try:
        observation, info = env.reset(seed=case['seed'])
        assert info['plan_available'], info.get('error')
        assert 'unloaded_finger_correction' not in env.controller_config
        assert controller == original_config
        command = env.controller.acquisition.pressure_command.__func__
        expected = fingers.pressure_command if enabled else GraspAcquisition.pressure_command
        assert command is expected
        if contact_inputs:
            assert observation['contact_patch'].shape == (36,)
    finally:
        env.close()
