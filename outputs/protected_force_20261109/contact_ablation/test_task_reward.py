import numpy as np
import pytest
from controller.warp import pose_similarity
from outputs.protected_force_20261109.contact_ablation.task_reward import task_terms


def terms(**overrides):
    return task_terms(**dict(dict(tilt_degrees=0., upright_degrees=10., transport=1.,
        picked=False, released=False, fraction=.05/22.), **overrides))


def test_tilt_cost_recovers_and_does_not_require_object_motion():
    assert terms(tilt_degrees=45.)['acquisition_upright'] < terms(tilt_degrees=10.)['acquisition_upright'] < 0
    assert terms()['acquisition_upright'] == 0


def test_normal_lift_and_useful_regrasp_have_no_anchor_cost():
    assert terms(picked=True)['acquisition_upright'] == 0
    actual = np.eye(4)
    actual[2, 3] = .1
    assert pose_similarity(actual, actual, .1) == 1.
    assert terms(picked=True)['direct_transport'] > 0


def test_tracking_current_object_pose_rewards_correction():
    assert terms(picked=True, transport=.9)['direct_transport'] > terms(picked=True, transport=.1)['direct_transport']
    assert terms(transport=1.)['direct_transport'] == 0


def test_legitimate_release_has_neither_new_term():
    assert sum(terms(picked=True, released=True, tilt_degrees=50.).values()) == 0


def test_short_terminal_interval_and_budget():
    assert terms(picked=True, fraction=.01/22.)['direct_transport'] == pytest.approx(terms(picked=True)['direct_transport']/5)
    assert sum(terms(picked=True)['direct_transport'] for _ in range(440)) == pytest.approx(1.)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -1., 1.1])
def test_invalid_transport_rejected(value):
    with pytest.raises(ValueError):
        terms(transport=value)
