"""Acquisition trials with one fixed executor and coherent stationary goals."""
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import numpy as np

import controller.grasp_network as neural
from controller.warp import PoseTrajectory
from outputs.grasp_approach_20261113.environment import hold_interval_seconds
from outputs.protected_force_20261109.merged_native92 import Native92Env
from rl.reward import grasp_components

from .proposal import ProposalAdapter


class HoldWindow:
    """Every measured interval in the final window must satisfy the criteria."""

    def __init__(self, start, end):
        self.start, self.end = float(start), float(end)
        self.elapsed = self.secure_seconds = self.held_seconds = 0.
        self.interrupted = False

    def record(self, time, elapsed, secure):
        duration = hold_interval_seconds(time, elapsed, self.start, self.end)
        self.elapsed += duration
        self.secure_seconds += duration * bool(secure)
        self.interrupted |= duration > 0. and not secure
        if duration > 0.:
            self.held_seconds = self.held_seconds + duration if secure else 0.
        return duration

    @property
    def success(self):
        tolerance = 32. * np.finfo(float).eps * max(1., self.end)
        return self.elapsed >= self.end - self.start - tolerance and not self.interrupted


def hold_measurement(feedback, airborne, tilt, criteria, evaluation):
    """Use load-weighted inner-face alignment, including incidental side loads."""
    angles = np.degrees(np.arccos(np.clip(feedback['alignment'], -1., 1.)))
    loads = np.asarray(feedback['inner_load'])
    relative = feedback['relative_velocity']
    failures = []
    if not airborne:
        failures.append('not_airborne')
    if not np.all(loads > criteria['min_inner_load']):
        failures.append('missing_inner_load')
    if not np.all(angles <= criteria['max_pad_angle_degrees']):
        failures.append('pad_alignment')
    if np.linalg.norm(relative[:3]) > evaluation['linear_speed']:
        failures.append('relative_linear_motion')
    if np.linalg.norm(relative[3:]) > evaluation['angular_speed']:
        failures.append('relative_angular_motion')
    if tilt > evaluation['upright_degrees']:
        failures.append('tilt')
    return not failures, angles, failures


class AcquisitionEnv(Native92Env):
    def __init__(self, *args, proposal_source, executor='analytical', criteria,
                 hold_seconds=.6332333333333335, **kwargs):
        if executor not in ('analytical', 'learned'):
            raise ValueError('Unknown acquisition executor')
        angle, load = criteria.get('max_pad_angle_degrees'), criteria.get('min_inner_load')
        if (angle is None or load is None or not np.isfinite([angle, load]).all()
                or not 0. < angle <= 90. or load < 0.):
            raise ValueError('Supply explicit physical pad-angle and numerical load criteria')
        if not np.isfinite(hold_seconds) or hold_seconds <= 0.:
            raise ValueError('hold_seconds must be finite and positive')
        kwargs['learned_force'] = executor == 'learned'
        super().__init__(*args, **kwargs)
        self.executor = executor
        self.criteria = dict(criteria)
        self.hold_seconds = float(hold_seconds)
        self.proposal_source = proposal_source
        self.adapter = ProposalAdapter(proposal_source)

    def reset(self, **kwargs):
        self.adapter.record = None
        self.proposal = None
        self.hold_window = None
        self.hold_pose = self.hold_object_pose = None
        self._recorded_step = 0
        self._deadline_reached = False
        self._last_physics_time = None
        self.physical_steps = 0
        self.pickup_observed = False
        self.first_pickup_simulation_seconds = None
        self.pre_pickup_tilt_peak = 0.
        self.quality_sum = self.quality_seconds = 0.
        self.quality_components = dict.fromkeys(('pose', 'contacts', 'security'), 0.)
        self.three_pad_seconds = 0.
        self.hold_failures = Counter()
        self.maximum_pad_angle = np.zeros(3)
        self.minimum_inner_load = np.full(3, np.inf)
        self.maximum_relative_speed = np.zeros(2)
        self.maximum_hold_tilt = 0.
        self.maximum_target_translation_error = self.maximum_target_rotation_error = 0.
        self.maximum_effort = np.zeros(7)
        self.saturated_ticks = np.zeros(7, dtype=int)
        self.table_penetration_peak = 0.
        fixed_case = self.fixed_case
        if fixed_case is None and self.proposal_source.scene_sampler is not None:
            self.fixed_case = self.proposal_source.scene_sampler(self.proposal_source.case_index)
            self.proposal_source.case_index += 1
        try:
            with patch.object(neural, 'generated_grasp', self.adapter.generated):
                observation, info = super().reset(**kwargs)
        finally:
            self.fixed_case = fixed_case
        self.proposal = self.adapter.record
        return observation, info

    def _prepare_command(self):
        plan = self.controller.plan
        first = float(plan.demonstration.times[0])
        if self.hold_window is None:
            self.lift_end = float(plan.demonstration.events['lift_off']['end_seconds'])
            settle = self.environment_config['evaluation']['settle_seconds']
            self.hold_start = self.lift_end + settle
            self.hold_deadline = self.lift_end + settle + self.hold_seconds
            self.physics_origin = float(self.scene.data.time)
            self._last_physics_time = self.physics_origin
            self.hand_to_object = np.linalg.inv(plan.grasp['object_to_hand'])
            self.table_id = self.scene.model.geom('table').id
            self.table_height = (self.scene.data.geom_xpos[self.table_id, 2]
                                 + self.scene.model.geom_size[self.table_id, 2])
            self.container_up = self.scene.pose('container')[:3, 2]
            self.hand_geom_mask = np.zeros(self.scene.model.ngeom, dtype=bool)
            self.hand_geom_mask[list(self.scene.hand_geoms)] = True
            self.hold_window = HoldWindow(self.hold_start - first,
                                          self.hold_deadline - first)
        self._record_tick()
        physical_elapsed = float(self.scene.data.time) - self.physics_origin
        if physical_elapsed >= self.hold_window.end:
            self._deadline_reached = self._done = True
            return
        requested = first + (self.steps + 1) * self.dt
        if self.hold_pose is None and requested >= self.lift_end:
            self.hold_pose = plan.hand_trajectory.sample(self.lift_end)
            self.hold_object_pose = self.hold_pose @ self.hand_to_object
            times = [self.lift_end, self.hold_deadline + self.policy_dt]
            plan.hand_trajectory = PoseTrajectory(times, [self.hold_pose, self.hold_pose])
            plan.object_trajectory = PoseTrajectory(times, [self.hold_object_pose, self.hold_object_pose])
        return super()._prepare_command()

    def _record_tick(self):
        # ResidualEnv refreshed grasp_feedback before requesting the next command.
        if self.steps == self._recorded_step or self.hold_window is None:
            return
        self._recorded_step = self.steps
        now = float(self.scene.data.time)
        elapsed = now - self._last_physics_time
        self._last_physics_time = now
        time = now - self.physics_origin
        scene, feedback = self.scene, self.grasp_feedback
        pose = scene.pose('carton')
        tilt = float(np.degrees(np.arccos(np.clip(self.container_up @ pose[:3, 2], -1., 1.))))
        bottom = float(np.min(scene.geometry.vertices @ pose[2, :3]) + pose[2, 3])
        airborne = bottom > self.table_height + self.controller_config['ik']['position_tolerance']
        if not self.pickup_observed:
            self.pre_pickup_tilt_peak = max(self.pre_pickup_tilt_peak, tilt)
        picked_up = bool(airborne and np.any(feedback['inner_load'] > 0.))
        if picked_up and not self.pickup_observed:
            self.first_pickup_simulation_seconds = now
        self.pickup_observed |= picked_up
        parts = grasp_components(feedback, self.environment_config['evaluation'])
        for name in self.quality_components:
            self.quality_components[name] += parts[name] * elapsed
        self.quality_sum += sum(parts[name] for name in self.quality_components) / 3. * elapsed
        self.quality_seconds += elapsed
        secure, angles, failures = hold_measurement(feedback, airborne, tilt,
            self.criteria, self.environment_config['evaluation'])
        duration = self.hold_window.record(time, elapsed, secure)
        if duration > 0.:
            self.hold_failures.update(failures)
            self.maximum_pad_angle = np.maximum(self.maximum_pad_angle, angles)
            self.minimum_inner_load = np.minimum(self.minimum_inner_load, feedback['inner_load'])
            self.three_pad_seconds += duration * bool(np.all(feedback['inner_load'] > 0.))
            relative = feedback['relative_velocity']
            self.maximum_relative_speed = np.maximum(self.maximum_relative_speed,
                [np.linalg.norm(relative[:3]), np.linalg.norm(relative[3:])])
            self.maximum_hold_tilt = max(self.maximum_hold_tilt, tilt)
        if self.hold_pose is not None:
            implied = self.target_hand @ self.hand_to_object
            self.maximum_target_translation_error = max(self.maximum_target_translation_error,
                float(np.linalg.norm(implied[:3, 3] - self.target_object[:3, 3])))
            rotation = implied[:3, :3].T @ self.target_object[:3, :3]
            self.maximum_target_rotation_error = max(self.maximum_target_rotation_error,
                float(np.arccos(np.clip((np.trace(rotation) - 1.) / 2., -1., 1.))))
        forces = np.asarray(scene.data.actuator_force[scene.hand_u])
        self.maximum_effort = np.maximum(self.maximum_effort, np.abs(forces))
        self.saturated_ticks += (np.isclose(forces, self.residual.force_lower, rtol=1e-9, atol=0.)
                                | np.isclose(forces, self.residual.force_upper, rtol=1e-9, atol=0.))
        contacts = scene.data.contact
        relevant = (((contacts.geom1 == self.table_id) & self.hand_geom_mask[contacts.geom2])
                    | ((contacts.geom2 == self.table_id) & self.hand_geom_mask[contacts.geom1]))
        if np.any(relevant):
            self.table_penetration_peak = max(self.table_penetration_peak,
                -float(np.min(contacts.dist[relevant])))

    def step(self, action):
        if self.executor == 'analytical' and np.any(np.asarray(action) != 0.):
            raise ValueError('The analytical executor requires zero residual actions')
        observation, reward, terminated, truncated, info = super().step(action)
        self.physical_steps += 1
        if self.plan_available:
            self._record_tick()  # The ordinary final/failed tick has no next-command call.
        success = bool(self.plan_available and self._deadline_reached and self.hold_window.success)
        complete = bool(terminated or truncated)
        if complete:
            info = dict(info, success=success, is_success=success,
                status=('acquired_and_held' if success else 'acquisition_failed')
                       if self._deadline_reached else info['status'])
        elapsed = self.hold_window.elapsed if self.hold_window is not None else 0.
        grasp = self.controller.plan.grasp if self.plan_available else {}
        grip = self.controller.acquisition if self.plan_available else None
        info.update(acquisition_success=success, physical_pickup=self.pickup_observed,
            first_pickup_simulation_seconds=self.first_pickup_simulation_seconds,
            held_seconds=self.hold_window.held_seconds if self.hold_window is not None else 0.,
            secure_hold_seconds=self.hold_window.secure_seconds if self.hold_window is not None else 0.,
            hold_window_seconds=elapsed, hold_failure_ticks=dict(self.hold_failures),
            all_three_hold_fraction=self.three_pad_seconds / elapsed if elapsed else None,
            mean_grasp_quality=self.quality_sum / self.quality_seconds if self.quality_seconds else 0.,
            grasp_quality_components={name: value / self.quality_seconds if self.quality_seconds else 0.
                                      for name, value in self.quality_components.items()},
            final_hold_max_pad_angle_degrees=self.maximum_pad_angle.tolist() if elapsed else None,
            final_hold_min_inner_load=self.minimum_inner_load.tolist() if elapsed else None,
            final_hold_max_relative_speed=self.maximum_relative_speed.tolist() if elapsed else None,
            final_hold_max_tilt_degrees=self.maximum_hold_tilt if elapsed else None,
            pre_pickup_tilt_peak=self.pre_pickup_tilt_peak,
            target_translation_error_m=self.maximum_target_translation_error,
            target_rotation_error_rad=self.maximum_target_rotation_error,
            finger_effort_peak=self.maximum_effort.tolist(),
            finger_force_saturated_ticks=self.saturated_ticks.tolist(),
            effort_started_seconds=grip.started if grip is not None else None,
            grip_reason=grip.reason if grip is not None else None,
            grip_phase=grip.phase if grip is not None else None,
            preload_margin=grip.preload_margin if grip is not None else None,
            table_penetration_peak_m=self.table_penetration_peak,
            physical_steps=self.physical_steps, controller_ticks=self.steps,
            executed_rank=grasp.get('proposal_mode'), requested_mode=grasp.get('requested_proposal_mode'),
            proposal_edited=grasp.get('proposal_edited'),
            proposal_action=None if self.proposal is None else deepcopy(self.proposal['action']),
            proposal_record=deepcopy(self.proposal) if complete else None)
        return observation, reward, terminated, truncated, info
