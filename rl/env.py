"""Gymnasium adapter: frozen demonstration controller plus native-bound residuals."""

from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np

from controller.baseline import BaselineController, generate_live_graph, graph_matches
from controller.ik import InfeasibleIK
from environment.cases import sample_case_geometry
from environment.scene import Scene, placement_ready
from environment.visualization.config import VisualizationConfig
from environment.visualization.session import Visualizer
from .actions import PhaseResidual
from .grasp import empty_grasp_feedback, measure_grasp
from .config import validate_task_settings
from .observations import observation_space, observe
from .reward import grasp_objective, grasp_terms, potential_terms, shaped_reward, stage_scores


class ResidualEnv(gym.Env):
    """One simulator and one nominal controller; PPO changes only actuator targets.

    ORION supplies the nominal manipulation. Residual RL and reward shaping are
    our extension, not methods claimed to be in the ORION paper.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, environment_config, controller_config, rl_config, case=None,
                 output=None, render_mode=None, *, learned_force=True, case_geometry=None):
        self.policy_outputs = True
        self.learned_force = learned_force
        self.environment_config = deepcopy(environment_config)
        self.controller_config = deepcopy(controller_config)
        self.rl_config = deepcopy(rl_config)
        validate_task_settings(self.rl_config)
        self.fixed_case = deepcopy(case)
        self.fixed_geometry = case_geometry
        self.output = None if output is None else Path(output)
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("Unknown render mode")
        self.render_mode = render_mode
        self.action_space = gym.spaces.Box(-1., 1., shape=(14,), dtype=np.float32)
        self.observation_space = observation_space()
        self.dt = environment_config["controller_timestep"]
        episode = self.rl_config["episode"]
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("controller_timestep must be finite and positive")
        ticks = episode["time_step"] / self.dt
        self.control_steps_per_action = round(ticks)
        if self.control_steps_per_action < 1 or not np.isclose(
                ticks, self.control_steps_per_action, rtol=0., atol=1e-9):
            raise ValueError("episode.time_step must be a positive integer multiple of controller_timestep")
        self.policy_dt = self.control_steps_per_action * self.dt
        self.horizon_steps = episode["episode_length"] * self.control_steps_per_action
        # Discount is configured per PPO decision. Internal shaping must use the
        # corresponding controller-tick discount so aggregation telescopes.
        self.control_gamma = self.rl_config["ppo"]["gamma"] ** (1. / self.control_steps_per_action)
        self.viewer = self.scene = None
        self._episode = 0
        self._done = True

    def reset(self, *, seed=None, options=None, sampled_case=None, compute_reward=True):
        """Seeded valid scene -> nominal plan -> first command and observation.

        A failed plan is retained, not resampled: its next step is a terminal
        failure. Proven runtime IK infeasibility is also a terminal failure.
        Invalid numerical computation during execution instead raises;
        it must not silently become an ordinary training transition.
        """
        if options:
            raise ValueError("This environment does not accept reset options")
        if seed is None and self._episode == 0:
            seed = self.rl_config["seed"]
        super().reset(seed=seed)
        self.close()
        self.compute_reward = self.policy_outputs and compute_reward
        self._episode += 1
        geometry = self.fixed_geometry
        if sampled_case is not None:
            self.case, geometry = sampled_case
        elif self.fixed_case is None:
            # Episode seeds come from this environment's own stream; no reserved ranges.
            case_seed = int(self.np_random.integers(0, 2**32))
            self.case, geometry = sample_case_geometry(self.environment_config, case_seed)
        else:
            self.case = deepcopy(self.fixed_case)
        self.scene = Scene(self.environment_config, self.case, geometry=geometry)
        self.controller = None
        self.steps = 0
        self.policy_steps = 0
        self.executed_control_steps = 0
        self.stable_seconds = 0.
        self.collision_seconds = 0.
        self.previous_action = np.zeros(14)
        self.nominal_command = self.scene.data.ctrl.copy()
        self.target_hand = self.scene.pose("grasp")
        self.target_object = self.scene.pose("object")
        self.source_time = 0.
        self.error = None
        self.acquired_once = False
        self.grasp_feedback = empty_grasp_feedback()
        try:
            self.controller = BaselineController(self.scene, self.controller_config, learned_force=self.learned_force)
        except (ValueError, RuntimeError) as error:
            self.error = str(error)
        self.plan_available = self.controller is not None
        self.residual = PhaseResidual(self.scene, acquired=lambda:
            self.plan_available and self.controller.acquisition.started is not None)
        self._potential = 0.
        state = self.scene.observe()
        metrics = self._measure(state)
        if self.plan_available:
            self.source_time = float(self.controller.plan.demonstration.times[0])
            if self.policy_outputs:
                self.grasp_feedback = measure_grasp(
                    self.scene, self.controller_config['ik']['position_tolerance'], state)
            try:
                self._prepare_command()
            except InfeasibleIK as error:
                self.error = str(error)
                self.plan_available = False
        settings = deepcopy(self.environment_config["viewer"])
        if self.render_mode == "human":
            settings["mode"] = "both" if settings["mode"] in ("record", "both") else "live"
        episode_output = None if self.output is None else self.output / f"episode_{self._episode:06d}"
        self.viewer = Visualizer(self.scene.model, self.scene.data, VisualizationConfig(**settings), episode_output)
        self._done = False
        info = self._info(state=state, metrics=metrics)
        if self.plan_available and self.compute_reward:
            self._potential, _ = self._reward_progress(state, info)
        return observe(self, state), info

    def _measure(self, state):
        metrics, self._bounds, state["object_velocity"] = self.scene.measure(state)
        return metrics

    def _reward_progress(self, state, info, *, grip=None, desired_object=None, placement=None):
        """Return the current shaping potential and any per-decision progress reward."""
        progress = potential_terms(self.scene, self.controller.plan, self.source_time,
            stable_seconds=self.stable_seconds, grasp_feedback=self.grasp_feedback, grip=grip,
            observation=state, metrics=info["metrics"], desired_object=desired_object, placement=placement)
        scores = stage_scores(progress, self.rl_config["reward"])
        info["stage_scores"] = scores
        return float(max(scores.values())), 0.

    def _prepare_command(self):
        """Advance nominal IK once, caching exactly the command the actor will see."""
        plan = self.controller.plan
        first = plan.demonstration.times[0]
        requested = float(first + (self.steps + 1) * self.dt)
        self.nominal_command, self.target_hand = self.controller.command(requested)
        self.command_time = self.controller.source_time
        self.target_object = self.controller.target_object

    def _info(self, *, state, metrics, completed=False):
        """Use the baseline's final-graph and sustained physical-placement criteria."""
        final_match = bool(self.plan_available and graph_matches(
            self.controller.plan.demonstration.graphs[-1], generate_live_graph(state)))
        stable = self.stable_seconds >= (self.environment_config["evaluation"]["stable_seconds"]
                                         - np.finfo(float).eps * self.steps)
        info = {"case": self.case, "plan_available": self.plan_available,
                "completed": completed, "success": bool(completed and final_match and stable),
                "status": ("solver_infeasible" if self.error is not None and self.plan_available
                           else "complete" if completed else ("running" if self.plan_available else "planning_or_solver_error")),
                "final_graph_match": final_match, "stable_seconds": self.stable_seconds,
                "metrics": metrics, "simulation_seconds": float(self.scene.data.time),
                "control_steps": self.steps, "policy_steps": self.policy_steps,
                "executed_control_steps": self.executed_control_steps}
        info["grasp_source"] = "analytical"
        info["acquired"] = self.acquired_once
        info["collision_seconds"] = self.collision_seconds
        if self.error is not None:
            info["error"] = self.error
            info["error_phase"] = "execution" if self.plan_available else "planning"
        info["is_success"] = info["success"]  # SB3's episode-success logging key.
        return info

    def _advance(self, command):
        """Apply one controller tick; experimental interfaces reuse this boundary."""
        acquisition_feedback = self.controller.feedback_required()
        feedback = None
        if acquisition_feedback or self.residual.requires_feedback(self.previous_action):
            feedback = lambda: self.residual.apply(
                self.controller.feedback(self.nominal_command) if acquisition_feedback else self.nominal_command,
                self.previous_action)
        self.scene.step(command, feedback=feedback)

    def step(self, action):
        """Hold one residual while nominal IK and physics continue at their own rates.

        Actions advance the configured controller ticks unless IK is proven
        infeasible. This failure and the task deadline terminate without bootstrapping.
        """
        if self._done:
            raise RuntimeError("Call reset before stepping a finished episode")
        # Validate even failed-plan actions; no hidden fallback controller is used.
        self.residual.begin_action()
        command = self.residual.apply(self.nominal_command, action)
        self.policy_steps += 1
        self.executed_control_steps = 0
        if not self.plan_available:
            self._done = True
            state = self.scene.observe()
            info = self._info(state=state, metrics=self._measure(state))
            if self.compute_reward:
                info["reward_terms"] = {"success": 0., "shaping": 0., "collision": 0.,
                                        "secure_grasp": 0., "contact_loss": 0., "slip": 0.,
                                        "potential": 0., "effective_next_potential": 0.}
                info["stage_scores"] = {name: 0. for name in ("reach", "grasp", "transport", "placement")}
            return observe(self, state), 0., True, False, info
        self.previous_action = np.asarray(action, dtype=float).copy()
        reward = 0.
        info = None
        if self.compute_reward:
            collision_seconds = 0.
            totals = {"success": 0., "shaping": 0., "collision": 0., "secure_grasp": 0., "contact_loss": 0., "slip": 0.}
        for tick in range(self.control_steps_per_action):
            self.viewer.before_step()
            self._advance(command)
            self.collision_seconds += self.scene.unwanted_contact_seconds
            self.steps += 1
            self.executed_control_steps += 1
            self.source_time = self.command_time
            state = self.scene.observe()
            metrics = self._measure(state)
            if self.compute_reward:
                self.grasp_feedback = measure_grasp(
                    self.scene, self.controller_config['ik']['position_tolerance'], state)
            self.acquired_once |= bool(self.controller.acquisition.ready)
            self.stable_seconds = self.stable_seconds + self.dt if metrics["placed"] else 0.
            self._done = self.steps == self.horizon_steps
            # Only the actual task deadline can receive the physical-success bonus.
            if self._done:
                info = self._info(completed=True, state=state, metrics=metrics)
            success = info is not None and info["success"]
            if self.compute_reward:
                grip = grasp_terms(self.grasp_feedback, self.environment_config['evaluation'])
                # _prepare_command advances the target. Reward measures the command just executed.
                executed_target = self.target_object
                # Physical placement readiness exempts release, including an earlier
                # successful placement. Scheduled opening in mid-air is not exempt.
                hold_required = (self.source_time >= self.controller.plan.demonstration.events['grasp']['start_seconds']
                                 and not placement_ready(metrics, self.environment_config['evaluation']))
                direct = grasp_objective(grip, self.rl_config['reward'], hold_required=hold_required,
                                         time_fraction=1./self.horizon_steps)
                discount = self.control_gamma ** tick
                for name, value in direct.items():
                    totals[name] += discount * value
                collision_seconds += discount * self.scene.unwanted_contact_seconds
            if not self._done:
                try:
                    self._prepare_command()
                except InfeasibleIK as error:
                    # A physical state with no admissible nominal command ends
                    # this episode, not training. No fallback command is applied.
                    self.error = str(error)
                    self._done = True
            if not self._done and tick + 1 < self.control_steps_per_action:
                command = self.residual.apply(self.nominal_command, self.previous_action)
            self.viewer.update({"demo_s": round(self.source_time, 2), "placed": metrics["placed"], "residual": True})
            if self._done:
                break
        if self.policy_outputs and not self.compute_reward:
            self.grasp_feedback = measure_grasp(
                self.scene, self.controller_config['ik']['position_tolerance'], state)
        if info is None:
            info = self._info(state=state, metrics=metrics)
        if self.compute_reward:
            next_potential, dense = self._reward_progress(state, info, grip=grip, desired_object=executed_target)
            # Discounted intermediate potential differences cancel within this decision.
            _, terms = shaped_reward(self._potential, next_potential, success, self._done,
                                     self.control_gamma ** self.executed_control_steps,
                                     self.rl_config["reward"], collision_seconds=collision_seconds)
            terms["success"] *= discount
            totals.update(terms)
            totals["dense_progress"] = dense
            reward = sum(totals[name] for name in ("success", "shaping", "collision", *direct)) + dense
            self._potential = next_potential
            info["reward_terms"] = totals
        # The configured deadline defines this finite task, not a TimeLimit
        # truncation. Remaining time is observed; there is no bootstrap at its end.
        return observe(self, state), reward, self._done, False, info

    def render(self):
        """Reuse the centralized viewer; rendering never changes live simulation."""
        if self.viewer is None:
            raise RuntimeError("Call reset before rendering")
        if self.render_mode == "rgb_array":
            return self.viewer.frame()
        self.viewer.update()
        return None

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
