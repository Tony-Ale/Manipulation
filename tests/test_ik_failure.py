"""Distinguish impossible hard constraints from unrelated solver failures."""
from types import SimpleNamespace

import mink
import mujoco
import numpy as np
import pytest
from qpsolvers import Problem

from controller.ik import InfeasibleIK, InverseKinematics, WaypointInfeasibleIK, _recover_feasible_qp
from environment.config import load_yaml


@pytest.mark.parametrize('level,budget', [(1, 25), (2, 50), (3, 75), (4, 100), (5, 200), (None, 100)])
@pytest.mark.parametrize('reachable', [True, False])
def test_planning_fit_budget_and_early_convergence(level, budget, reachable):
    from copy import deepcopy
    from controller.ik import planning_settings
    config = load_yaml('configs/controller.yaml')
    if level is None:
        config['grasp'].pop('refinement_level', None)
    else:
        config['grasp']['refinement_level'] = level
    original = deepcopy(config)
    solver = InverseKinematics.__new__(InverseKinematics)
    solver.settings = planning_settings(config)
    solver.site = 0
    data = SimpleNamespace(site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).reshape(1, 9))
    solver.configuration = SimpleNamespace(update=lambda seed: None, data=data)
    solver.posture = SimpleNamespace(set_target=lambda seed: None)
    calls = []
    constraints = [object()]
    def step(target, **kwargs):
        assert kwargs['constraints'] is constraints
        calls.append(target)
        return np.zeros(1)
    solver.step = step
    target = np.eye(4)
    target[0, 3] = 0. if reachable else 1.
    _, report = solver.fit(np.zeros(1), target, constraints=constraints)
    assert len(calls) == (1 if reachable else budget)
    assert report['converged'] == reachable
    assert np.isfinite(report['angle'])
    assert config == original
    assert solver.settings['iterations'] == original['ik']['iterations']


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


def test_successful_primary_solver_does_not_run_recovery(monkeypatch):
    ik, target = measured_ik()

    def unexpected(*args, **kwargs):
        pytest.fail('Successful IK must not invoke feasibility/recovery solvers')

    monkeypatch.setattr('controller.ik.linprog', unexpected)
    monkeypatch.setattr('controller.ik.minimize', unexpected)
    assert np.all(np.isfinite(ik.step(target)))


def test_damping_is_uniform_even_at_zero_frame_error(monkeypatch):
    ik, target = measured_ik()
    assert ik.frame.lm_damping == 0.
    build = mink.build_ik
    observed = []
    def capture(*args, **kwargs):
        observed.append(kwargs['damping'])
        return build(*args, **kwargs)
    monkeypatch.setattr(mink, 'build_ik', capture)
    ik.step(target)
    assert observed == [ik.settings['damping']]



def test_unsuccessful_recovery_preserves_original_solver_error(monkeypatch):
    ik, target = measured_ik()
    monkeypatch.setattr('controller.ik.qpsolvers.solve_problem', lambda *args, **kwargs: SimpleNamespace(found=False))
    monkeypatch.setattr('controller.ik._recover_feasible_qp', lambda *args: None)
    before = ik.configuration.q.copy()
    with pytest.raises(mink.NoSolutionFound) as caught:
        ik.step(target)
    assert isinstance(caught.value, mink.NoSolutionFound)
    np.testing.assert_array_equal(ik.configuration.q, before)


def test_recovery_respects_equalities_and_inequalities():
    problem = Problem(np.eye(2), np.array([-2., -3.]),
        np.array([[1., 0.], [-1., 0.]]), np.array([1., 0.]),
        np.array([[0., 1.]]), np.array([.25]))
    result = _recover_feasible_qp(problem, np.array([0., .25]),
                                 {'ftol': 1e-6, 'maxiter': 100})
    np.testing.assert_allclose(result, [1., .25], atol=1e-6)


@pytest.mark.parametrize('success,values', [(False, [0.]), (True, [2.]), (True, [np.nan])])
def test_bad_recovery_results_are_never_commands(monkeypatch, success, values):
    problem = Problem(np.eye(1), np.zeros(1), np.ones((1, 1)), np.ones(1))
    monkeypatch.setattr('controller.ik.minimize', lambda *args, **kwargs:
        SimpleNamespace(success=success, x=np.array(values), fun=0.))
    assert _recover_feasible_qp(problem, np.zeros(1), {'ftol': 1e-6, 'maxiter': 100}) is None


def test_waypoint_conflict_is_not_reported_as_physical_infeasibility():
    ik, target = measured_ik()
    ik.configuration.update(np.array([1.]))
    before = ik.configuration.q.copy()
    with pytest.raises(WaypointInfeasibleIK, match="physical constraints are feasible"):
        ik.step(target)
    np.testing.assert_array_equal(ik.configuration.q, before)


def test_solver_failure_and_physical_diagnosis_reuse_one_qp(monkeypatch):
    ik, target = measured_ik()
    ik.configuration.update(np.array([1.]))
    build = mink.build_ik
    calls = []
    def capture(*args, **kwargs):
        calls.append(True)
        return build(*args, **kwargs)
    monkeypatch.setattr(mink, 'build_ik', capture)
    with pytest.raises(WaypointInfeasibleIK):
        ik.step(target)
    assert len(calls) == 1


def test_waypoint_bound_preserves_nonzero_recovery_constraint(monkeypatch):
    """The old post-solve scaling violated dq[1] <= -0.1 in this minimal case."""
    model = mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/>
      <worldbody><body><joint type="hinge" range="-2 2"/>
      <geom type="sphere" size=".1"/><body pos=".2 0 0">
      <joint type="hinge" range="-2 2"/><geom type="sphere" size=".1"/>
      <site name="grasp"/></body></body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ik = InverseKinematics(SimpleNamespace(model=model, data=data,
        config={"controller_timestep": .01}), load_yaml("configs/controller.yaml")["ik"])
    original_build = mink.build_ik

    def build(*args, **kwargs):
        problem = original_build(*args, **kwargs)
        problem.P = np.eye(2)
        problem.q = np.array([-1., .1])
        problem.G = np.vstack((problem.G, [0., 1.]))
        problem.h = np.r_[problem.h, -.1]
        return problem

    # Exercise the real primary solver; patch its objective/one recovery row only.
    monkeypatch.setattr(mink, 'build_ik', build)
    q = ik.step(np.eye(4))
    np.testing.assert_allclose(q, [.5, -.1], atol=1e-6)
