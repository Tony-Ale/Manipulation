"""Passive policy-endpoint acquisition/holding measurements shared by ablations.

No physics, observation, controller, or random-number call is made here. Tilt
comes from the existing info metrics; contacts and relative speed come from the
existing grasp feedback. Cached physical-pickup/opening flags define holding.
Peaks and retention fractions describe sampled endpoints, not intervening ticks.
"""
import math

import numpy as np


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _vector(value, size):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return result if result.shape == (size,) and np.isfinite(result).all() else None


class EpisodeTelemetry:
    """Small accumulator; no raw trajectory storage or unobserved zero filling."""

    def __init__(self, policy_interval_seconds=None):
        self.policy_interval_seconds = _number(policy_interval_seconds)
        self.endpoint_count = 0
        self.previous_time = None
        self.pickup_state_count = 0
        self.pickup_observed = False
        self.first_pickup_time = None
        self.pickup_interval = None
        self.first_opening_time = None
        self.tilt = {phase: [] for phase in ('pre_closure', 'pre_pickup')}
        self.holding_count = 0
        self.contact_count = 0
        self.loaded_counts = np.zeros(3, dtype=int)
        self.all_three_count = 0
        self.contact_loss_transitions = 0
        self.previous_all_three = None
        self.motion_count = 0
        self.linear_sum = self.angular_sum = 0.
        self.linear_peak = self.angular_peak = None

    def observe(self, info, feedback, *, before_closure=None, picked=None, opening=None):
        """Observe one completed policy step; None states/measurements are unknown."""
        self.endpoint_count += 1
        now = _number(info.get('simulation_seconds'))
        tilt = _number(info.get('metrics', {}).get('tilt_degrees'))
        if before_closure is True and tilt is not None:
            self.tilt['pre_closure'].append(tilt)
        if picked is not None:
            self.pickup_state_count += 1
        if picked is False and not self.pickup_observed and tilt is not None:
            self.tilt['pre_pickup'].append(tilt)
        if picked is True and not self.pickup_observed:
            self.pickup_observed = True
            self.first_pickup_time = now
            self.pickup_interval = [self.previous_time, now] if now is not None else None
        if opening is True and self.first_opening_time is None:
            self.first_opening_time = now
        if picked is True and opening is False:
            self.holding_count += 1
            loads = _vector(feedback.get('inner_load'), 3)
            if loads is not None and np.all(loads >= 0.):
                loaded = loads > 0.
                all_three = bool(np.all(loaded))
                self.contact_count += 1
                self.loaded_counts += loaded
                self.all_three_count += int(all_three)
                self.contact_loss_transitions += int(self.previous_all_three is True and not all_three)
                self.previous_all_three = all_three
            else:
                # Do not count a transition across a gap in measured contacts.
                self.previous_all_three = None
            velocity = _vector(feedback.get('relative_velocity'), 6)
            if velocity is not None:
                linear, angular = float(np.linalg.norm(velocity[:3])), float(np.linalg.norm(velocity[3:]))
                self.motion_count += 1
                self.linear_sum += linear
                self.angular_sum += angular
                self.linear_peak = linear if self.linear_peak is None else max(self.linear_peak, linear)
                self.angular_peak = angular if self.angular_peak is None else max(self.angular_peak, angular)
        else:
            self.previous_all_three = None
        self.previous_time = now

    def summary(self):
        def tilt_summary(values):
            return dict(samples=len(values), peak_degrees=max(values) if values else None)

        return dict(
            sampling='completed_policy_step_endpoints',
            nominal_interval_seconds=self.policy_interval_seconds,
            endpoint_count=self.endpoint_count,
            pre_closure_tilt=tilt_summary(self.tilt['pre_closure']),
            pre_pickup_tilt=tilt_summary(self.tilt['pre_pickup']),
            physical_pickup_observed=(self.pickup_observed
                if self.pickup_state_count else None),
            pickup_state_samples=self.pickup_state_count,
            first_pickup_seconds=self.first_pickup_time,
            first_pickup_observation_interval_seconds=self.pickup_interval,
            first_opening_seconds=self.first_opening_time,
            holding_samples=self.holding_count,
            contact_samples=self.contact_count,
            inner_pad_loaded_fraction=(self.loaded_counts/self.contact_count).tolist()
                if self.contact_count else None,
            all_three_inner_pads_loaded_fraction=self.all_three_count/self.contact_count
                if self.contact_count else None,
            all_three_to_fewer_loaded_transitions=self.contact_loss_transitions
                if self.contact_count else None,
            relative_motion_samples=self.motion_count,
            mean_relative_linear_speed_m_s=self.linear_sum/self.motion_count if self.motion_count else None,
            peak_relative_linear_speed_m_s=self.linear_peak,
            mean_relative_angular_speed_rad_s=self.angular_sum/self.motion_count if self.motion_count else None,
            peak_relative_angular_speed_rad_s=self.angular_peak,
        )


class EpisodeMeasurements:
    """Place first in an environment MRO; add only terminal info metadata.

    Pre-closure means cached source_time < the existing grasp start. Pre-pickup
    excludes the first picked endpoint. Holding includes the first picked
    endpoint and excludes every opening endpoint, including intended opening.
    inner_load > 0 uses the native inner-pad classifier, with no force threshold.
    pads_valid is not a sensor-validity flag and must not filter missing pads.
    """

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self._ablation_telemetry = EpisodeTelemetry(getattr(self, 'policy_dt', None))
        return result

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        available = bool(getattr(self, 'plan_available', False))
        before_closure = picked = opening = None
        feedback = {}
        if available:
            controller = getattr(self, 'controller', None)
            failure = getattr(self, 'holding_failure', None)
            picked = bool(failure.picked) if failure is not None else None
            opening = controller.release is not None if controller is not None else None
            source_time = _number(getattr(self, 'source_time', None))
            if controller is not None and source_time is not None:
                start = _number(controller.plan.demonstration.events['grasp']['start_seconds'])
                before_closure = source_time < start if start is not None else None
            feedback = getattr(self, 'grasp_feedback', {})
        self._ablation_telemetry.observe(info, feedback, before_closure=before_closure,
            picked=picked, opening=opening)
        if terminated or truncated:
            info = {**info, 'ablation_metrics': self._ablation_telemetry.summary()}
        return observation, reward, terminated, truncated, info
