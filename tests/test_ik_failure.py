"""An infeasible IK command and a recoverable solver failure have different outcomes."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from controller.ik import InfeasibleIK, InverseKinematics
from environment.config import load_yaml


def measured_ik():
    model = mujoco.MjModel.from_xml_string('''
        <mujoco><worldbody><body><joint type="hinge" range="-1 1"/>
        <geom type="sphere" size=".1"/><site name="grasp" pos=".2 0 0"/>
        </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[0] = .1  # Native XML angle range is in degrees; measured state exceeds it.
    mujoco.mj_forward(model, data)
    scene = SimpleNamespace(model=model, data=data, config={"controller_timestep": .01})
    ik = InverseKinematics(scene, load_yaml("configs/controller.yaml")["ik"])
    target = np.eye(4)
    target[:3, :3] = data.site_xmat[0].reshape(3, 3)
    target[:3, 3] = data.site_xpos[0]
    return ik, target


def test_proven_joint_collision_conflict_is_explicit_and_does_not_move_state():
    ik, target = measured_ik()

    class NoNegativeDisplacement:
        def compute_qp_inequalities(self, configuration, dt):
            # An existing contact forbids the direction required by joint recovery.
            return SimpleNamespace(G=np.array([[-1.]]), h=np.array([0.]), inactive=False)

    ik.limits.append(NoNegativeDisplacement())
    before = ik.configuration.q.copy()
    with pytest.raises(InfeasibleIK, match="constraints are infeasible"):
        ik.step(target)
    np.testing.assert_array_equal(ik.configuration.q, before)


def test_feasible_solver_failure_recovers_the_same_command(monkeypatch):
    ik, target = measured_ik()
    ordinary = ik.step(target)
    recovery, target = measured_ik()

    monkeypatch.setattr('controller.ik.qpsolvers.solve_problem', lambda *args, **kwargs: SimpleNamespace(found=False))
    recovered = recovery.step(target)
    np.testing.assert_allclose(recovered, ordinary, atol=1e-6, rtol=0)
