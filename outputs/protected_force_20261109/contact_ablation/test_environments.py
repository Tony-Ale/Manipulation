"""Lightweight contracts for the one-term approach reward wrapper."""
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest

from outputs.protected_force_20261109.contact_ablation.environments import (
    ApproachEnv, TrainingEnv, pay_approach_disturbance,
)


def ledger(cost=-.03):
    return dict(reward_terms=dict(shaping=.04, secure_grasp=.01, contact_loss=-.02,
        slip=-.005, terminal_failure=0.),
        grasp_hold=dict(terms=dict(approach_disturbance=cost, shaping=.2, quality=.1, failure=0.),
            ticks=5, elapsed=.05, boundary_reason=None),
        acquisition_credit=dict(active=True, boundary=False, reward=.27),
        metrics=dict(inside=False), success=False)


def test_only_existing_negative_term_is_paid_and_parent_ledger_is_not_mutated():
    info = ledger()
    original = deepcopy(info)
    reward, updated = pay_approach_disturbance(.025, info)
    assert reward == .025-.03
    assert updated['reward_terms'] == {**original['reward_terms'], 'approach_disturbance': -.03}
    assert info == original
    for name in set(info)-{'reward_terms'}:
        assert updated[name] is info[name]


def test_duplicate_task_term_is_rejected_instead_of_charged_twice():
    reward, info = pay_approach_disturbance(.025, ledger())
    with pytest.raises(ValueError, match='already present'):
        pay_approach_disturbance(reward, info)


@pytest.mark.parametrize('cost', [0., -.03])
def test_actual_wrapper_steps_parent_once_and_preserves_nonreward_outputs(cost):
    env = object.__new__(ApproachEnv)
    observation, action = {'state': np.zeros(203)}, np.arange(14)/20
    info = ledger(cost)
    with patch.object(TrainingEnv, 'step', return_value=(observation, .025, True, False, info)) as parent:
        actual_obs, reward, done, truncated, actual_info = env.step(action)
    parent.assert_called_once_with(action)
    assert actual_obs is observation
    assert (done, truncated) == (True, False)
    assert reward == .025+cost
    assert actual_info['reward_terms']['approach_disturbance'] == cost
    assert actual_info['grasp_hold'] is info['grasp_hold']


def test_existing_parent_timing_is_reused_without_any_new_clock_gate():
    env = object.__new__(ApproachEnv)
    # The parent can aggregate a partial interval before grasp start. The wrapper
    # pays that exact cost, then pays zero for the following post-start interval.
    costs = [-.002, 0.]
    returns = [({}, .1, False, False, ledger(cost)) for cost in costs]
    with patch.object(TrainingEnv, 'step', side_effect=returns):
        values = [env.step(np.zeros(14))[1] for _ in costs]
    assert values == [.098, .1]


def test_inactive_or_unplanned_local_objective_leaves_task_reward_unchanged():
    reward, info = pay_approach_disturbance(-10., dict(reward_terms={'terminal_failure': -10.}))
    assert reward == -10.
    assert info['reward_terms'] == dict(terminal_failure=-10., approach_disturbance=0.)


@pytest.mark.parametrize('cost', [.01, float('nan'), float('inf')])
def test_invalid_sign_or_nonfinite_local_term_fails_loudly(cost):
    with pytest.raises(ValueError, match='finite non-positive'):
        pay_approach_disturbance(.025, ledger(cost))
