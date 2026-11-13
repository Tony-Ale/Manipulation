"""Gymnasium adapter: frozen demonstration controller plus native-bound residuals."""

from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np

from controller.pipeline import Controller, generate_live_graph, graph_matches
from controller.ik import InfeasibleIK
from environment.cases import sample_case
from environment.scene import Scene, placement_ready
from environment.visualization.config import VisualizationConfig
from environment.visualization.session import Visualizer
from .actions import FingerEffortResidual, PhaseResidual
from .grasp import empty_grasp_feedback, measure_grasp
from .config import validate_config
from .observations import observation_space, observe
from .reward import grasp_objective, potential, potential_terms, shaped_reward, stage_scores


class ResidualEnv(gym.Env):
    """One simulator and one nominal controller; PPO changes only actuator targets.

    ORION supplies the nominal manipulation. Residual RL and reward shaping are
    our extension, not methods claimed to be in the ORION paper.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    residual_type = FingerEffortResidual

    def __init__(self, environment_config, controller_config, rl_config, case=None,
                 output=None, render_mode=None, grasp_network=None, collect_grasps=False,
                 learned_force=None, grasp_fallback=False):
        self.policy_outputs = True
        self.grasp_network = grasp_network
        self.collect_grasps = collect_grasps
        self.grasp_fallback = grasp_fallback
        if grasp_fallback and not controller_config.get('planning_checks', True):
            raise ValueError('Analytical fallback requires planning_checks: true')
        self.learned_force = (rl_config['observations']['acquisition']
                              if learned_force is None else learned_force)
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
        self.observation_space = observation_space(self.rl_config["observations"])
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
        failure. Proven runtime IK infeasibility is also a terminal failure.
        Invalid numerical computation during execution instead raises;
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
        self.grasp_capture = None
        if self.collect_grasps:
            from .grasp_learning import GraspCapture, initial_label_clearance, scene_input
            self.grasp_capture = GraspCapture(
                scene_input(self.scene, self.rl_config['observations']['point_count'],
                            surface_resamples=self.rl_config['grasp_generator']['surface_resamples']),
                self.scene.data.qpos[self.scene.hand_q],
                predict_placement=self.rl_config['grasp_generator']['model'].get('predict_placement', False),
                label_clearance=initial_label_clearance(self.scene))
        if self.rl_config["observations"]["object_geometry"]:
            self.object_points = self.scene.geometry.sample_surface(
                self.rl_config["observations"]["point_count"])[0].astype(np.float32)
        self.residual = self.residual_type(self.scene)
        self.controller = None
        self.steps = 0
        self.policy_steps = 0
        self.executed_control_steps = 0
        self.stable_seconds = 0.
        self.collision_seconds = 0.
        self.previous_action = np.zeros(14)
        self.nominal_command = self.scene.data.ctrl.copy()
        self.last_command = self.nominal_command.copy()
        self.target_hand = self.scene.pose("grasp")
        self.target_object = self.scene.pose("carton")
        self.source_time = 0.
        self.error = None
        self.grasp_source = "analytical" if self.grasp_network is None else "neural"
        self.grasp_fallback_reason = ""
        self.grasp_generated = False
        self.acquired_once = False
        self.grasp_feedback = empty_grasp_feedback()
        try:
            options = {'learned_force': self.learned_force}
            if self.grasp_network is not None:
                from controller.grasp_network import generated_grasp
                from functools import partial
                generate = partial(generated_grasp, model=self.grasp_network,
                    point_count=self.rl_config['observations']['point_count'],
                    use_placement=self.rl_config['grasp_generator']['model'].get('predict_placement', False))
                def traced_generator(scene, config):
                    grasp = generate(scene, config)
                    self.grasp_generated = True
                    return grasp
                options['grasp_generator'] = traced_generator
            try:
                self.controller = Controller(self.scene, self.controller_config,
                                             duration_seconds=self.horizon_steps*self.dt, **options)
            except (ValueError, RuntimeError) as error:
                if self.grasp_network is None or not self.grasp_fallback:
                    raise
                self.grasp_source = "fallback"
                stage = "approach_or_placement" if self.grasp_generated else "generation"
                self.grasp_fallback_reason = f"{stage}: {error}"
                # Training may fall back to the ordinary analytical planner. No
                # simulation has advanced; inference never enables this silently.
                self.controller = Controller(self.scene, self.controller_config,
                    duration_seconds=self.horizon_steps*self.dt, learned_force=self.learned_force)
            if self.learned_force:
                self.residual = PhaseResidual(self.scene, acquired=lambda:
                    self.controller.acquisition.started is not None)
        except (ValueError, RuntimeError) as error:
            self.error = str(error)
        self.plan_available = self.controller is not None
        if self.plan_available and self.grasp_capture is not None:
            self.grasp_capture.closing = self.controller.plan.grasp['closing'].copy()
        self._potential = 0.
        if self.plan_available:
            self.source_time = float(self.controller.plan.demonstration.times[0])
            if self.policy_outputs or self.collect_grasps:
                self.grasp_feedback = measure_grasp(self.scene, self.controller.plan.grasp,
                    self.controller_config['ik']['position_tolerance'], self.scene.observe())
                self._potential = potential(self.scene, self.controller.plan, self.source_time,
                                            self.rl_config["reward"], grasp_feedback=self.grasp_feedback,
                                            stable_seconds=self.stable_seconds)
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
        return observe(self), self._info()

    def _prepare_command(self):
        """Advance nominal IK once, caching exactly the command the actor will see."""
        plan = self.controller.plan
        first, last = plan.demonstration.times[[0, -1]]
        requested = float(first + (self.steps + 1) * self.dt)
        capture = self.grasp_capture
        before_release = (capture is not None and capture.predict_placement
                          and self.controller.release is None)
        self.nominal_command, self.target_hand = self.controller.command(requested)
        if before_release and self.controller.release is not None:
            # Record the held wrist once, before the opening command executes.
            # The settled object pose can be unreachable with a hand attached.
            from .observations import pose_features
            capture.placement = pose_features(np.linalg.inv(self.scene.pose('container')) @
                                              self.scene.pose('grasp')).astype(np.float32)
        self.command_time = self.controller.source_time
        self.target_object = self.controller.target_object

    def _info(self, completed=False, *, state=None, metrics=None):
        """Use the baseline's final-graph and sustained physical-placement criteria."""
        if state is None:
            state = self.scene.observe()
        if metrics is None:
            metrics = self.scene.metrics(state)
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
        info["grasp_source"] = self.grasp_source
        if self.plan_available and self.grasp_source == 'neural':
            rank = self.controller.plan.grasp.get('neural_proposal')
            if rank is not None:
                info['neural_proposal_rank'] = rank+1
        info["grasp_fallback_reason"] = self.grasp_fallback_reason
        info["acquired"] = self.acquired_once
        info["collision_seconds"] = self.collision_seconds
        if self.error is not None:
            info["error"] = self.error
        info["is_success"] = info["success"]  # SB3's episode-success logging key.
        if completed and self.grasp_capture is not None:
            info['grasp_label'] = self.grasp_capture.outcome(info['success'])
            example = self.grasp_capture.complete(info['success'])
            if example is not None:
                info['grasp_example'] = example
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
        return self.scene.data.ctrl.copy()

    def step(self, action):
        """Hold one residual while nominal IK and physics continue at their own rates.

        Actions advance the configured controller ticks unless IK is proven
        infeasible. This failure and the task deadline terminate without bootstrapping.
        """
        if self._done:
            raise RuntimeError("Call reset before stepping a finished episode")
        # Validate even failed-plan actions; no hidden fallback controller is used.
        if isinstance(self.residual, PhaseResidual):
            self.residual.begin_action()
        command = self.residual.apply(self.nominal_command, action)
        self.policy_steps += 1
        self.executed_control_steps = 0
        if not self.plan_available:
            self._done = True
            info = self._info()
            info["reward_terms"] = {"success": 0., "shaping": 0., "collision": 0.,
                                    "secure_grasp": 0., "contact_loss": 0., "slip": 0.,
                                    "potential": 0., "effective_next_potential": 0.}
            info["stage_scores"] = {name: 0. for name in ("reach", "grasp", "transport", "placement")}
            return observe(self), 0., True, False, info
        self.previous_action = np.asarray(action, dtype=float).copy()
        reward = 0.
        totals = {"success": 0., "shaping": 0., "collision": 0., "secure_grasp": 0., "contact_loss": 0., "slip": 0.}
        for tick in range(self.control_steps_per_action):
            self.viewer.before_step()
            applied_command = self._advance(command)
            self.collision_seconds += self.scene.unwanted_contact_seconds
            self.last_command = applied_command
            self.steps += 1
            self.executed_control_steps += 1
            self.source_time = self.command_time
            state = self.scene.observe()
            metrics = self.scene.metrics(state)
            if self.policy_outputs or self.collect_grasps:
                self.grasp_feedback = measure_grasp(self.scene, self.controller.plan.grasp,
                    self.controller_config['ik']['position_tolerance'], state)
            self.acquired_once |= bool(self.controller.acquisition.ready)
            if self.grasp_capture is not None:
                self.grasp_capture.tick(
                    fingers=self.scene.data.qpos[self.scene.hand_q],
                    pose=np.linalg.inv(state['carton']) @ state['grasp'],
                    feedback=self.grasp_feedback, acquired=self.controller.acquisition.ready,
                    before_closure=self.source_time < self.controller.plan.demonstration.events['grasp']['start_seconds'],
                    airborne=not (state['relations']['floor'] or state['relations']['container']),
                    placed=bool(metrics['inside'] and
                                (metrics['supported'] or self.controller.release is not None)))
            self.stable_seconds = self.stable_seconds + self.dt if metrics["placed"] else 0.
            self._done = self.steps == self.horizon_steps
            # Only the actual task deadline can receive the physical-success bonus.
            success = self._info(completed=True, state=state, metrics=metrics)["success"] if self._done else False
            if self.policy_outputs:
                progress = potential_terms(
                    self.scene, self.controller.plan, self.source_time, stable_seconds=self.stable_seconds,
                    grasp_feedback=self.grasp_feedback,
                    observation=state, metrics=metrics, desired_object=self.target_object)
                scores = stage_scores(progress, self.rl_config["reward"])
                # Physical placement readiness exempts release, including an earlier
                # successful placement. Scheduled opening in mid-air is not exempt.
                hold_required = (self.source_time >= self.controller.plan.demonstration.events['grasp']['start_seconds']
                                 and not placement_ready(metrics, self.environment_config['evaluation']))
                direct = grasp_objective(progress, self.rl_config['reward'], hold_required=hold_required,
                                         time_fraction=1./self.horizon_steps,
                                         acquired=self.controller.acquisition.ready)
                next_potential = float(max(scores.values()))
            if not self._done:
                try:
                    self._prepare_command()
                except InfeasibleIK as error:
                    # A physical state with no admissible nominal command ends
                    # this episode, not training. No fallback command is applied.
                    self.error = str(error)
                    self._done = True
            if self.policy_outputs:
                tick_reward, terms = shaped_reward(self._potential, next_potential, success, self._done,
                                                   self.control_gamma, self.rl_config["reward"],
                                                   collision_seconds=self.scene.unwanted_contact_seconds)
                tick_reward += sum(direct.values())
                terms.update(direct)
                discount = self.control_gamma ** tick
                reward += discount * tick_reward
                for name in ('success', 'shaping', 'collision', *direct):
                    totals[name] = totals.get(name, 0.) + discount * terms[name]
                self._potential = next_potential
            if not self._done:
                command = self.residual.apply(self.nominal_command, self.previous_action)
            self.viewer.update({"demo_s": round(self.source_time, 2), "placed": metrics["placed"], "residual": True})
            if self._done:
                break
        info = self._info(completed=self.steps == self.horizon_steps, state=state, metrics=metrics)
        if self.policy_outputs:
            info["reward_terms"] = {**totals, "potential": terms["potential"],
                                    "effective_next_potential": terms["effective_next_potential"]}
            info["stage_scores"] = scores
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
