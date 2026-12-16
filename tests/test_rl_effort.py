"""Finger actions produce the intended forces within the native actuator limits."""

import mujoco
import numpy as np
import pytest

from environment.config import load_yaml
from environment.scene import Scene
from rl.actions import FingerEffortResidual, NativeResidual


@pytest.fixture(scope="module")
def scene():
    return Scene(load_yaml("configs/environment.yaml"))


def test_position_to_effort_handoff_is_latched_for_the_whole_action(scene):
    from rl.actions import PhaseResidual
    state = {'acquired': False}
    adapter = PhaseResidual(scene, acquired=lambda:state['acquired'])
    base = scene.data.ctrl.copy()
    action = np.zeros(14)
    action[7:] = .02
    expected = NativeResidual(scene).apply(base, action)
    np.testing.assert_array_equal(adapter.apply(base, action), expected)
    state['acquired'] = True
    np.testing.assert_array_equal(adapter.apply(base, action), expected)
    assert not adapter.requires_feedback(action)
    adapter.begin_action()
    np.testing.assert_array_equal(adapter.apply(base, action), FingerEffortResidual(scene).apply(base, action))
    assert adapter.requires_feedback(action)
    np.testing.assert_array_equal(adapter.apply(base, np.zeros(14)), NativeResidual(scene).apply(base,np.zeros(14)))


@pytest.mark.parametrize("magnitude", [-1., -.01, .01, 1.])
def test_native_effort_inversion_and_limits(scene, magnitude):
    adapter = FingerEffortResidual(scene)
    base = scene.data.ctrl.copy()
    action = np.zeros(14)
    action[7:] = magnitude
    result = adapter.apply(base, action)
    assert np.all(result[adapter.actuators] >= adapter.lower)
    assert np.all(result[adapter.actuators] <= adapter.upper)
    baseline = NativeResidual(scene).apply(base, np.zeros(14))
    lo, hi = baseline.copy(), baseline.copy()
    lo[scene.hand_u], hi[scene.hand_u] = adapter.lower[7:], adapter.upper[7:]
    nominal = adapter.effort(baseline)
    desired = nominal + magnitude * (adapter.effort(hi) - nominal if magnitude >= 0
                                     else nominal - adapter.effort(lo))
    np.testing.assert_allclose(adapter.effort(result), desired, atol=1e-12, rtol=0)
    # Independent native dynamics evaluation, not just the adapter's own formula.
    data = mujoco.MjData(scene.model)
    mujoco.mj_copyData(data, scene.model, scene.data)
    data.ctrl[:] = result
    mujoco.mj_forward(scene.model, data)
    np.testing.assert_allclose(data.qfrc_actuator[adapter.qvel], desired, atol=1e-12, rtol=0)
