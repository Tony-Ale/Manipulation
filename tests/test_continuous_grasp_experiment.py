"""Physical grasp progress must remain graded after scheduled handoff."""
from itertools import product
import pytest

from outputs.force_features_fresh_20261104.reward import grasp_objective

SETTINGS = dict(contact_loss_weight=1., secure_grasp_weight=.34)


def score(pose, contacts, security, retention, acquired=True, hold=True):
    terms = dict(grasp=(pose+contacts+security)/3., grasp_security=security,
                 finger_fraction=contacts, grasp_retention=retention)
    return grasp_objective(terms, SETTINGS, hold_required=hold,
                           time_fraction=1., acquired=acquired)


def test_missing_contact_still_has_pose_progress_after_handoff():
    poor, close = score(.33, 0, 0, 1), score(.83, 0, 0, 1)
    assert sum(close.values()) > sum(poor.values())
    assert close == score(.83, 0, 0, 1, acquired=False)
    assert sum(score(1, 1, 1, 1).values()) > sum(close.values())


def test_pose_contacts_and_retention_have_consistent_credit():
    assert sum(score(.8, 1, .2, .5).values()) > sum(score(.8, .5, .2, .5).values())
    assert sum(score(.8, 1, .2, .9).values()) > sum(score(.8, 1, .2, .1).values())
    assert sum(score(.8, 1, .8, .9).values()) > sum(score(.8, 1, .2, .9).values())


def test_existing_loss_budget_and_release_exemption():
    for values in product((0., .5, 1.), repeat=4):
        reward = score(*values)
        cost = reward['contact_loss']+reward['slip']
        assert -1.-1e-12 <= cost <= 1e-12
        assert score(*values, hold=False) == dict(secure_grasp=0., contact_loss=0., slip=0.)
    assert sum(score(0, 0, 0, 0).values()) == pytest.approx(-1.)
    assert sum(score(1, 1, 1, 1).values()) == pytest.approx(.34)
