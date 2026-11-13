"""Task tilt feedback must not require loss of contact or relative hand slip."""
import pytest

from outputs.force_features_fresh_20261104.reward import grasp_objective as reference
from outputs.grasp_error_exploration_fresh_20261104.upright_reward import grasp_objective

SETTINGS = dict(success=1., contact_loss_weight=1., secure_grasp_weight=.34)


def terms(tilt=0., pose=1., contacts=1., retention=1., security=1.):
    return dict(grasp=(pose+contacts+security)/3., finger_fraction=contacts,
        grasp_retention=retention, grasp_security=security, task_upright=1./(1.+tilt/10.))


def total(row):
    return sum(row.values())


def test_upright_holding_retains_reference_and_tilt_costs_even_without_slip():
    for t in (terms(), terms(pose=.6, contacts=2/3, retention=.3, security=.1)):
        kwargs = dict(hold_required=True, time_fraction=.01/22, acquired=True)
        result = grasp_objective(t, SETTINGS, **kwargs)
        assert result.pop('tilt') == 0.
        assert result == pytest.approx(reference(t, SETTINGS, **kwargs))
    rewards = [total(grasp_objective(terms(tilt), SETTINGS, hold_required=True, time_fraction=.05/22))
               for tilt in (0., 10., 45., 90., 180.)]
    assert all(a>b for a,b in zip(rewards,rewards[1:]))


@pytest.mark.parametrize('hold', [False, True])
def test_precontact_and_withdrawal_tilt_feedback_has_fixed_integrated_budget(hold):
    for dt in (.002, .01, .05):
        r = grasp_objective(terms(90., pose=.2, contacts=1/3, retention=.05, security=.01),
            SETTINGS, hold_required=hold, time_fraction=dt/22)
        cost = -(r['contact_loss']+r['slip'])*22/dt
        assert 0. <= cost <= SETTINGS['contact_loss_weight']
        assert 0. < -r['tilt']*22/dt <= SETTINGS['success']
        assert 0. <= r['secure_grasp']*22/dt <= SETTINGS['secure_grasp_weight']
    zero = grasp_objective(terms(), SETTINGS, hold_required=False, time_fraction=.01/22)
    assert total(zero) == 0.


def test_tilt_does_not_weaken_contact_or_pose_recovery_incentive():
    for hold in (False, True):
        for tilt in (0., 90., 180.):
            for t in (terms(tilt), terms(tilt, pose=.2, contacts=1/3, retention=.1, security=.05)):
                kwargs = dict(hold_required=hold, time_fraction=.01/22)
                result = grasp_objective(t, SETTINGS, **kwargs)
                result.pop('tilt')
                assert result == pytest.approx(reference(t, SETTINGS, **kwargs))
