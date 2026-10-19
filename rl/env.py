"""Gymnasium adapter: frozen demonstration controller plus native-bound residuals."""

from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np

from controller.pipeline import Controller, generate_live_graph, graph_matches, sample_pose
from environment.cases import sample_case
from environment.scene import Scene
from environment.visualization.config import VisualizationConfig
from environment.visualization.session import Visualizer
from .actions import NativeResidual
from .config import validate_config
from .observations import FEATURE_SIZES, observe
from .reward import potential, potential_terms, shaped_reward, stage_scores


class ResidualEnv(gym.Env):
    """One simulator and one nominal controller; PPO changes only actuator targets.

    ORION supplies the nominal manipulation. Residual RL and reward shaping are
    our extension, not methods claimed to be in the ORION paper.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, environment_config, controller_config, rl_config, case=None,
                 output=None, render_mode=None):
        self.environment_config = deepcopy(environment_config)
        self.controller_config = deepcopy(controller_config)
        self.rl_config = deepcopy(rl_config)
        validate_config(self.rl_config)
        self.fixed_case = deepcopy(case)
        self.output = None if output is None else Path(output)
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("Unknown render mode")
        self.render_mode = render_mode
        self.action_space = gym.spaces.Box(-1., 1., shape=(14,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
                                              shape=(sum(FEATURE_SIZES.values()),), dtype=np.float32)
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

    def reset(self, *, seed=None, options=None):
        """Seeded valid scene -> nominal plan -> first command and observation.

        A failed plan is retained, not resampled: its next step is a terminal
        failure. Invalid numerical computation during execution instead raises;
        it must not silently become an ordinary training transition.
        """
        if options:
            raise ValueError("Supply a recorded evaluation case to the constructor")
        if seed is None and self._episode == 0:
            seed = self.rl_config["seed"]
        super().reset(seed=seed)
        self.close()
        self._episode += 1
        if self.fixed_case is None:
            # Episode seeds come from this environment's own stream; no reserved ranges.
            case_seed = int(self.np_random.integers(0, 2**32))
            self.case = sample_case(self.environment_config, case_seed)
        else:
            self.case = deepcopy(self.fixed_case)
        self.scene = Scene(self.environment_config, self.case)
        self.residual = NativeResidual(self.scene)
        self.controller = None
        self.steps = 0
        self.policy_steps = 0
        self.executed_control_steps = 0
        self.stable_seconds = 0.
        self.previous_action = np.zeros(14)
        self.nominal_command = self.scene.data.ctrl.copy()
        self.last_command = self.nominal_command.copy()
        self.target_hand = self.scene.pose("grasp")
        self.target_object = self.scene.pose("carton")
        self.source_time = 0.
        self.error = None
        try:
            self.controller = Controller(self.scene, self.controller_config)
        except (ValueError, RuntimeError) as error:
            self.error = str(error)
        self.plan_available = self.controller is not None
        self._potential = 0.
        if self.plan_available:
            self.source_time = float(self.controller.plan.demonstration.times[0])
            self._potential = potential(self.scene, self.controller.plan, self.source_time,
                                        self.rl_config["reward"], stable_seconds=self.stable_seconds)
            self._prepare_command()
        settings = deepcopy(self.environment_config["viewer"])
        if self.render_mode == "human":
            settings["mode"] = "both" if settings["mode"] in ("record", "both") else "live"
        episode_output = None if self.output is None else self.output / f"episode_{self._episode:06d}"
        self.viewer = Visualizer(self.scene.model, self.scene.data, VisualizationConfig(**settings), episode_output)
        self._done = False
        return observe(self), self._info()

    def _prepare_command(self):
        """Advance nominal IK once, caching exactly the command the actor will see."""
        plan = self.controller.plan
        first, last = plan.demonstration.times[[0, -1]]
        self.command_time = float(min(last, first + (self.steps + 1) * self.dt))
        self.nominal_command, self.target_hand = self.controller.command(self.command_time)
        self.target_object = sample_pose(plan.demonstration.times, plan.object_poses, self.command_time)

    def _info(self, completed=False):
        """Use the baseline's final-graph and sustained physical-placement criteria."""
        final_match = bool(self.plan_available and graph_matches(
            self.controller.plan.demonstration.graphs[-1], generate_live_graph(self.scene.observe())))
        stable = self.stable_seconds >= (self.environment_config["evaluation"]["stable_seconds"]
                                         - np.finfo(float).eps * self.steps)
        info = {"case": self.case, "plan_available": self.plan_available,
                "completed": completed, "success": bool(completed and final_match and stable),
                "status": "complete" if completed else ("running" if self.plan_available else "planning_or_solver_error"),
                "final_graph_match": final_match, "stable_seconds": self.stable_seconds,
                "metrics": self.scene.metrics(), "simulation_seconds": float(self.scene.data.time),
                "control_steps": self.steps, "policy_steps": self.policy_steps,
                "executed_control_steps": self.executed_control_steps}
        if self.error is not None:
            info["error"] = self.error
        info["is_success"] = info["success"]  # SB3's episode-success logging key.
        return info

    def step(self, action):
        """Hold one residual while nominal IK and physics continue at their own rates.

        Every action advances the configured number of controller ticks. The
        configured episode deadline terminates the task without value bootstrapping.
        """
        if self._done:
            raise RuntimeError("Call reset before stepping a finished episode")
        # Validate even failed-plan actions; no hidden fallback controller is used.
        command = self.residual.apply(self.nominal_command, action)
        self.policy_steps += 1
        self.executed_control_steps = 0
        if not self.plan_available:
            self._done = True
            info = self._info()
            info["reward_terms"] = {"success": 0., "shaping": 0., "potential": 0., "effective_next_potential": 0.}
            info["stage_scores"] = {name: 0. for name in ("reach", "grasp", "transport", "placement")}
            return observe(self), 0., True, False, info
        self.previous_action = np.asarray(action, dtype=float).copy()
        reward = 0.
        totals = {"success": 0., "shaping": 0.}
        for tick in range(self.control_steps_per_action):
            self.viewer.before_step()
            self.scene.step(command)
            self.last_command = command
            self.steps += 1
            self.executed_control_steps += 1
            self.source_time = self.command_time
            metrics = self.scene.metrics()
            self.stable_seconds = self.stable_seconds + self.dt if metrics["placed"] else 0.
            self._done = self.steps == self.horizon_steps
            # Only the actual task deadline can receive the physical-success bonus.
            success = self._info(completed=True)["success"] if self._done else False
            next_potential = potential(self.scene, self.controller.plan, self.source_time,
                                        self.rl_config["reward"], stable_seconds=self.stable_seconds)
            tick_reward, terms = shaped_reward(self._potential, next_potential, success, self._done,
                                               self.control_gamma, self.rl_config["reward"])
            discount = self.control_gamma ** tick
            reward += discount * tick_reward
            for name in totals:
                totals[name] += discount * terms[name]
            self._potential = next_potential
            if not self._done:
                self._prepare_command()
                command = self.residual.apply(self.nominal_command, self.previous_action)
            self.viewer.update({"demo_s": round(self.source_time, 2), "placed": metrics["placed"], "residual": True})
        info = self._info(completed=self._done)
        info["reward_terms"] = {**totals, "potential": terms["potential"],
                                "effective_next_potential": terms["effective_next_potential"]}
        info["stage_scores"] = stage_scores(potential_terms(
            self.scene, self.controller.plan, self.source_time, stable_seconds=self.stable_seconds),
            self.rl_config["reward"])
        # The configured deadline defines this finite task, not a TimeLimit
        # truncation. Remaining time is observed; there is no bootstrap at its end.
        return observe(self), reward, self._done, False, info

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
