"""Mink IK with native joint limits and unmodified MuJoCo position actuators."""

import mink
import qpsolvers
import numpy as np
from math import ceil
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog, minimize
from .collisions import collision_limit, robot_collision_groups
from .finger_pads import refinement_multiplier


def planning_settings(config):
    """Pass the refinement level to pose fitting without changing execution IK."""
    return {**config['ik'], 'refinement_level': config['grasp'].get('refinement_level', 4)}


def arm_solver(scene, settings):
    """Arm-only IK for placement planning and controller execution."""
    arm = scene.joint_v[:7]
    solver = InverseKinematics(scene, settings, controlled_dofs=arm)
    solver.limits.append(collision_limit(scene.model, robot_collision_groups(scene.model),
                                         resolution=settings['position_tolerance'],
                                         recover_penetration=True, controlled_dofs=arm))
    fixed = np.setdiff1d(np.arange(scene.model.nv), arm)
    return solver, [mink.DofFreezingTask(scene.model, fixed.tolist())]


class InfeasibleIK(RuntimeError):
    """The measured state admits no displacement satisfying the hard IK limits."""


class WaypointInfeasibleIK(RuntimeError):
    """Physical constraints are feasible, but not within one configured waypoint."""


class WaypointLimit(mink.Limit):
    """Bound IK displacement inside the QP, not by scaling its feasible solution."""

    def __init__(self, nv, step):
        self.constraint = mink.Constraint(G=np.vstack((np.eye(nv), -np.eye(nv))),
                                          h=np.full(2 * nv, step))

    def compute_qp_inequalities(self, configuration, dt):
        return self.constraint


class ControlledConfigurationLimit(mink.ConfigurationLimit):
    """Native bounds for commanded DOFs, not frozen measured finger compliance."""

    def __init__(self, model, dofs):
        super().__init__(model)
        self.controlled = np.asarray(dofs)

    def compute_qp_inequalities(self, configuration, dt):
        constraint = super().compute_qp_inequalities(configuration, dt)
        if constraint.inactive:
            return constraint
        rows = np.any(constraint.G[:, self.controlled] != 0., axis=1)
        return mink.Constraint(G=constraint.G[rows], h=constraint.h[rows])


def _feasibility(problem):
    """Classify the exact QP constraints only when the primary solve fails."""
    finite = np.isfinite(problem.h) if problem.h is not None else None
    return linprog(np.zeros(len(problem.q)),
        A_ub=problem.G[finite] if finite is not None else None,
        b_ub=problem.h[finite] if finite is not None else None,
        A_eq=problem.A, b_eq=problem.b,
        bounds=[(None, None)] * len(problem.q), method="highs")


def _recover_feasible_qp(problem, initial, options):
    """Solve the identical convex QP with SLSQP after primary-solver failure only.

    Analytic derivatives preserve the objective and all finite hard constraints;
    unsuccessful or constraint-violating results are never actuator commands.
    """
    constraints = []
    if problem.G is not None:
        finite = np.isfinite(problem.h)
        G, h = problem.G[finite], problem.h[finite]
        constraints.append(dict(type='ineq', fun=lambda x: h - G @ x, jac=lambda x: -G))
    if problem.A is not None:
        A, b = problem.A, problem.b
        constraints.append(dict(type='eq', fun=lambda x: A @ x - b, jac=lambda x: A))
    result = minimize(lambda x: .5 * x @ problem.P @ x + problem.q @ x,
        initial, jac=lambda x: problem.P @ x + problem.q, method='SLSQP',
        constraints=constraints, options=options)
    if not result.success or not np.all(np.isfinite(result.x)) or not np.isfinite(result.fun):
        return None
    for constraint in constraints:
        residual = constraint['fun'](result.x)
        violation = -residual if constraint['type'] == 'ineq' else np.abs(residual)
        if not np.all(np.isfinite(residual)) or np.any(violation > options['ftol']):
            return None
    return result.x


class InverseKinematics:
    def __init__(self, scene, settings, *, controlled_dofs=None):
        self.model, self.settings = scene.model, settings
        self.site = scene.model.site('grasp').id
        self.dt = scene.config["controller_timestep"]
        self.configuration = mink.Configuration(scene.model, q=scene.data.qpos.copy())
        self.frame = mink.FrameTask("grasp", "site", position_cost=settings["position_cost"],
                                    orientation_cost=settings["orientation_cost"])
        self._last_target = None
        self.posture = mink.PostureTask(scene.model, cost=settings["posture_cost"])
        self.posture.set_target(scene.data.qpos.copy())
        self.limits = [mink.ConfigurationLimit(scene.model) if controlled_dofs is None
                       else ControlledConfigurationLimit(scene.model, controlled_dofs)]
        self.waypoint_limit = WaypointLimit(scene.model.nv, settings["joint_waypoint_step_rad"])

    def step(self, target, *, constraints=None):
        """ORION Appendix B: IK then joint interpolation. Mink replaces the paper's
        robot-specific IK; the 0.5-rad setting is waypoint spacing, not a speed limit.
        """
        if target is not None and not np.array_equal(target, self._last_target):
            self.frame.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(target[:3, :3]), target[:3, 3]))
            self._last_target = target.copy()
        tasks = [self.frame, self.posture]
        # Uniform QP damping stays active near zero error, unlike FrameTask's
        # error-dependent LM term. It regularizes IK, not native robot physics.
        # https://kevinzakka.github.io/mink/tutorial/tasks_and_limits.html
        limits = [*self.limits, self.waypoint_limit]
        # Retain Mink's exact QP for failure diagnosis instead of rebuilding
        # its objective and all collision rows up to three times.
        self.configuration.check_limits(safety_break=False)
        problem = mink.build_ik(self.configuration, tasks, self.dt,
                               damping=self.settings['damping'], limits=limits,
                               constraints=constraints)
        result = qpsolvers.solve_problem(problem, solver=self.settings['solver'])
        if result.found:
            velocity = result.x / self.dt
        else:
            error = mink.NoSolutionFound(self.settings['solver'])
            # Diagnose only on failure; never relax native/collision constraints.
            feasible = _feasibility(problem)
            if feasible.status == 2:
                # WaypointLimit is the final 2*nv rows; everything preceding
                # it is the identical native joint/collision constraint system.
                rows = 2*self.model.nv
                physical = qpsolvers.Problem(problem.P, problem.q,
                    problem.G[:-rows], problem.h[:-rows], problem.A, problem.b)
                physical_feasible = _feasibility(physical)
                if physical_feasible.status == 2:
                    raise InfeasibleIK("Measured-state IK joint/collision constraints are infeasible") from error
                if physical_feasible.success:
                    raise WaypointInfeasibleIK("IK recovery exceeds configured waypoint spacing; physical constraints are feasible") from error
                raise error
            if not feasible.success:
                raise error
            displacement = _recover_feasible_qp(problem, feasible.x, self.settings['solver_recovery'])
            if displacement is None:
                raise error
            velocity = displacement / self.dt
        # Never scale afterward: recovery constraints need not contain zero.
        self.configuration.integrate_inplace(velocity, self.dt)
        return self.configuration.q

    def fit(self, seed, target, *, constraints=None):
        """Numerical pose fitting for grasp selection; residuals are not task guards."""
        self.configuration.update(seed)
        self.posture.set_target(seed)
        iterations = max(1, ceil(self.settings['iterations']*
                                refinement_multiplier(self.settings.get('refinement_level', 4))))
        for iteration in range(iterations):
            # The target is constant during fitting. Reuse its SE(3) conversion
            # while retaining every QP iteration and convergence check.
            q = self.step(target if iteration == 0 else None, constraints=constraints)
            data = self.configuration.data
            site = self.site
            position = float(np.linalg.norm(target[:3, 3] - data.site_xpos[site]))
            # Orientation cannot make an out-of-position iterate converge.
            # Defer its conversion until it can affect stopping, or is needed
            # for the final diagnostic. QPs and their iteration budget are unchanged.
            if position <= self.settings["position_tolerance"] or iteration == iterations - 1:
                angle = float(Rotation.from_matrix(target[:3, :3].T @ data.site_xmat[site].reshape(3, 3)).magnitude())
                if position <= self.settings["position_tolerance"] and angle <= self.settings["orientation_tolerance"]:
                    break
        return q, {"position": position, "angle": angle,
                   "converged": position <= self.settings["position_tolerance"] and angle <= self.settings["orientation_tolerance"]}
