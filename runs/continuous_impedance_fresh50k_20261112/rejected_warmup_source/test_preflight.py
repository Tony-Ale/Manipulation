"""Preflight diagnostics must detect defects without touching live dynamics."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from outputs.protected_force_20261109.continuous_impedance.actions import ContinuousImpedanceResidual
from outputs.protected_force_20261109.continuous_impedance.preflight import NativeContracts, paid_reward, selected_cases
from outputs.protected_force_20261109.continuous_impedance.test_actions import scene, template


def test_reward_ledger_excludes_potential_values_but_includes_terminal_penalty():
    terms = dict(success=0., shaping=.25, potential=.8, effective_next_potential=.7,
                 contact_loss=-.1, dense_progress=.02, terminal_failure=-10.)
    assert paid_reward(terms) == pytest.approx(-9.83)


def test_case_loader_uses_recorded_parameters_not_seed_sampling(tmp_path):
    items = [dict(seed=17, blocks=[2], success=False)]
    case = dict(seed=17, object_type='cup', object_dimensions={'height': .12345})
    (tmp_path/'selected.json').write_text(json.dumps(items))
    (tmp_path/'events_2.json').write_text(json.dumps([dict(seed=17, case=case)]))
    assert selected_cases(tmp_path) == [(items[0], case)]
    case2 = {**case, 'object_dimensions': {'height': .9}}
    (tmp_path/'events_2.json').write_text(json.dumps([dict(seed=17, case=case), dict(seed=17, case=case2)]))
    with pytest.raises(ValueError, match='inconsistent'):
        selected_cases(tmp_path)


def test_independent_torque_check_and_firmness_probe_preserve_live_state(scene):
    adapter = ContinuousImpedanceResidual(scene)
    command = scene.data.ctrl.copy()
    command[scene.hand_u] = scene.data.qpos[scene.hand_q]+.0002
    env = SimpleNamespace(scene=scene, residual=adapter, nominal_command=command)
    audit = NativeContracts(env)
    original = {name: getattr(scene.data, name).copy() for name in ('qpos', 'qvel', 'ctrl', 'actuator_force')}
    audit.check(np.zeros(17))
    report = audit.report()
    assert report['endpoint_checks'] == 1
    assert report['maximum_native_force_error'] < 1e-9
    assert report['maximum_stiffness_torque_change_nm'] > 0.
    for name, value in original.items():
        np.testing.assert_array_equal(getattr(scene.data, name), value)


def test_independent_check_rejects_incorrect_servo_conversion(scene):
    adapter = ContinuousImpedanceResidual(scene)
    env = SimpleNamespace(scene=scene, residual=adapter, nominal_command=scene.data.ctrl.copy())
    original = adapter.apply

    def incorrect(baseline, action):
        command = original(baseline, action)
        command[scene.hand_u] += .01
        return command

    adapter.apply = incorrect
    with pytest.raises(AssertionError):
        NativeContracts(env).check(np.zeros(17))
