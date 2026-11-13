"""Contracts for the isolated impedance environment, without PPO training."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from controller.acquisition import FINGERS
from controller.finger_pads import closure_position
from outputs.protected_force_20261109.continuous_impedance.env import (
    ContinuousImpedanceEnv, ContactMeasuredEnv, closing_equilibrium,
)


def acquisition():
    opening = np.linspace(-.2, .2, 7)
    touch = opening+np.r_[0., np.linspace(.1, .6, 6)]
    return SimpleNamespace(opening=opening, touch=touch,
        touch_waypoint=opening+.3*(touch-opening), closing=touch+.1,
        duration=2., plan=SimpleNamespace(demonstration=SimpleNamespace(
            events={'grasp': {'start_seconds': 1.}})))


@pytest.mark.parametrize('elapsed', [-1., 0., .25, .5, 1., 1.5, 2., 4.])
def test_planned_equilibrium_keeps_existing_waypoint_schedule(elapsed):
    hold = acquisition()
    expected = hold.opening.copy()
    fraction = float(np.clip(elapsed, 0., 1.))
    fraction = fraction*fraction*(3.-2.*fraction)
    for _, joints in FINGERS:
        expected[joints] = closure_position(hold.opening[joints],
            hold.touch_waypoint[joints], hold.touch[joints], fraction)
    extra = float(np.clip(elapsed-1., 0., 1.))
    expected += extra*extra*(3.-2.*extra)*(hold.closing-hold.touch)
    np.testing.assert_array_equal(closing_equilibrium(hold, 1.+2.*elapsed), expected)


@pytest.mark.parametrize('time,released', [(0., False), (2., False), (6., True)])
def test_prepare_keeps_arm_target_and_original_approach_release(monkeypatch, time, released):
    env = object.__new__(ContinuousImpedanceEnv)
    env.scene = SimpleNamespace(hand_u=np.arange(7, 14))
    hold = acquisition()
    env.controller = SimpleNamespace(acquisition=hold, plan=hold.plan,
        source_time=time, release=object() if released else None)
    original = np.linspace(-.3, .6, 14)
    wrist = np.eye(4)
    calls = []

    def prepare(self):
        calls.append(True)
        self.nominal_command = original.copy()
        self.target_hand = wrist
        self.command_time = time

    monkeypatch.setattr(ContactMeasuredEnv, '_prepare_command', prepare)
    env._prepare_command()
    assert calls == [True]
    assert env.target_hand is wrist and env.command_time == time
    np.testing.assert_array_equal(env.nominal_command[:7], original[:7])
    expected = (closing_equilibrium(hold, time) if time >= 1. and not released
                else original[7:])
    np.testing.assert_array_equal(env.nominal_command[7:], expected)


def test_physics_refresh_uses_only_impedance_feedback():
    env = object.__new__(ContinuousImpedanceEnv)
    env.nominal_command = np.zeros(14)
    env.previous_action = np.linspace(-.2, .2, 17)
    env.scene = SimpleNamespace(data=SimpleNamespace(ctrl=np.zeros(14)))
    env.local_active = True
    env.holding_failure = SimpleNamespace(release_started=False)
    env.hold_ticks = 0
    env.command_time = 2.
    calls = []

    def forbidden(*args):
        raise AssertionError('The replaced pressure controller must not run at physics rate')

    def apply(nominal, action):
        assert nominal is env.nominal_command and action is env.previous_action
        calls.append(True)
        return np.full(14, len(calls), dtype=float)

    def step(command, *, feedback):
        assert command is initial
        for _ in range(5):
            env.scene.data.ctrl[:] = feedback()

    env.scene.step = step
    env.controller = SimpleNamespace(feedback=forbidden, feedback_required=lambda: False,
                                     plan=acquisition().plan)
    env.residual = SimpleNamespace(apply=apply, requires_feedback=lambda action: True)
    initial = np.zeros(14)
    result = env._advance(initial)
    assert len(calls) == 5
    assert env.hold_ticks == 1
    np.testing.assert_array_equal(result, np.full(14, 5.))
    assert result is not env.scene.data.ctrl


def test_reset_preserves_physics_rate_phase_updates_but_discards_old_pressure(monkeypatch):
    from outputs.protected_force_20261109.continuous_impedance import env as module
    env = object.__new__(ContinuousImpedanceEnv)
    env.minimum_stiffness = .25
    env.scene = SimpleNamespace(hand_u=np.arange(7))
    env.nominal_command = np.zeros(7)
    updates = []

    def original(command):
        updates.append('phase_updated')
        return command+100.

    required = lambda: True
    env.controller = SimpleNamespace(feedback=original, feedback_required=required)
    monkeypatch.setattr(ContactMeasuredEnv, 'reset', lambda self, **kwargs: (None, {'reset': True}))
    monkeypatch.setattr(module, 'ContinuousImpedanceResidual', lambda *args, **kwargs: object())
    monkeypatch.setattr(module, 'observe', lambda self: self.previous_action.copy())
    env._augment = lambda observation: observation
    observation, info = env.reset(seed=42)
    command = np.zeros(7)
    assert env.controller.feedback(command) is command
    np.testing.assert_array_equal(command, np.zeros(7))
    assert updates == ['phase_updated']
    assert env.controller.feedback_required is required
    assert info == {'reset': True} and observation.shape == (17,)


def test_failed_plan_reset_and_terminal_keep_reward_and_observation_semantics(monkeypatch):
    """Use real model/observation/reward stack, skip only expensive planning."""
    setup = json.loads(Path('outputs/cup_no_carton_fresh50k_20261110/settings.json').read_text())
    setup['environment']['viewer']['mode'] = 'off'

    def unavailable(*args, **kwargs):
        raise RuntimeError('deliberate planning failure for transition contract')

    monkeypatch.setattr('rl.env.Controller', unavailable)
    reference = ContactMeasuredEnv(setup['environment'], setup['controller'],
        setup['config'], case=setup['cases'][0])
    candidate = ContinuousImpedanceEnv(setup['environment'], setup['controller'],
        setup['config'], case=setup['cases'][0])
    try:
        old, old_info = reference.reset(seed=42)
        new, new_info = candidate.reset(seed=42)
        initial_time = candidate.scene.data.time
        assert candidate.action_space.shape == (17,)
        assert candidate.observation_space.contains(new)
        assert new_info == old_info
        # The three extra previous-action channels are the only layout insertion.
        np.testing.assert_array_equal(np.r_[new['state'][:119], new['state'][122:]], old['state'])
        np.testing.assert_array_equal(new['state'][105:122], np.zeros(17))
        np.testing.assert_array_equal(new['geometry'], old['geometry'])
        np.testing.assert_array_equal(new['contact_patch'], old['contact_patch'])
        old_end = reference.step(np.zeros(14))
        new_end = candidate.step(np.zeros(17))
        assert new_end[1:] == old_end[1:]
        assert new_end[2] and not new_end[3]
        assert candidate.observation_space.contains(new_end[0])
        assert candidate.scene.data.time == reference.scene.data.time == initial_time
        with pytest.raises(RuntimeError, match='reset'):
            candidate.step(np.zeros(17))
        reset, _ = candidate.reset(seed=42)
        assert candidate.observation_space.contains(reset)
        np.testing.assert_array_equal(candidate.previous_action, np.zeros(17))
    finally:
        candidate.close()
        reference.close()
