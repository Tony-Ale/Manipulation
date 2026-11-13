"""Side-experiment reward targets; controller, actions and task reward unchanged.

Reuse AcquisitionPolicy/PPO: only the local reward and its boundary change.
The approach cost uses world object speed, already observable, not hidden pose
history or hand-relative speed. Its unit budget is an experimental choice.
"""
import mujoco
import numpy as np
from rl.reward import grasp_components
from .terminal_failure50k import TerminalEnv


def disturbance(linear_speed, angular_speed, criteria):
    scaled = linear_speed/criteria['linear_speed'] + angular_speed/criteria['angular_speed']
    return float(scaled/(1.+scaled))


def local_transition(previous, current, *, elapsed, horizon, gamma, boundary,
                     approach_cost, failure_penalty):
    """Signed, recoverable current quality; no worst-ever score or lift bonus."""
    terms = dict(shaping=gamma*(0. if boundary else current)-previous,
                 quality=current*elapsed/horizon,
                 approach_disturbance=-approach_cost,
                 failure=failure_penalty)
    return float(sum(terms.values())), terms


class GraspHoldEnv(TerminalEnv):
    include_local_failure_penalty = True

    def quality(self):
        parts = grasp_components(self.grasp_feedback, self.environment_config['evaluation'])
        return (parts['pose']+parts['contacts']+parts['security'])/3.

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.local_active = bool(self.plan_available)
        self.local_potential = self.quality() if self.local_active else 0.
        self.local_return = 0.
        self.local_outcome = None
        self.local_boundary_reason = None
        self.approach_cost = 0.
        self.hold_ticks = 0
        return result

    def _advance(self, command):
        # Sample only before opening; actual executed ticks handle partial steps.
        active = self.local_active and not self.holding_failure.release_started
        result = super()._advance(command)
        if active:
            self.hold_ticks += 1
            demo = self.controller.plan.demonstration
            grasp_start = demo.events['grasp']['start_seconds']
            if self.command_time < grasp_start:
                velocity = np.empty(6)
                mujoco.mj_objectVelocity(self.scene.model, self.scene.data,
                    mujoco.mjtObj.mjOBJ_BODY, self.scene.body_ids['carton'], velocity, 0)
                score = disturbance(np.linalg.norm(velocity[3:]), np.linalg.norm(velocity[:3]),
                                    self.environment_config['evaluation'])
                self.approach_cost += score*self.dt/(grasp_start-demo.times[0])
        return result

    def step(self, action):
        active, previous = self.local_active, self.local_potential
        self.approach_cost, self.hold_ticks = 0., 0
        obs, task_reward, terminated, truncated, info = super().step(action)
        reward, terms, boundary = 0., {}, False
        if active:
            released = self.holding_failure.release_started
            boundary = bool(released or terminated or truncated)
            current = self.quality()
            # A release boundary can contain opening ticks. Do not penalize the
            # disappearance of contacts that the existing controller intended.
            sampled_quality = previous if released else current
            reward, terms = local_transition(previous, sampled_quality,
                elapsed=self.hold_ticks*self.dt, horizon=self.horizon_steps*self.dt,
                gamma=self.rl_config['ppo']['gamma'], boundary=boundary,
                approach_cost=self.approach_cost,
                failure_penalty=info['reward_terms'].get('terminal_failure', 0.)
                    if self.include_local_failure_penalty and not released else 0.)
            self.local_potential = current
            self.local_return += reward
            if boundary:
                self.local_active = False
                self.local_outcome = self.local_return
                self.local_boundary_reason = ('release_inside' if released else
                    info.get('terminal_failure_reason') or ('terminated' if terminated else 'timeout'))
        info['acquisition_credit'] = dict(active=active, boundary=boundary, reward=reward)
        info['grasp_hold'] = dict(terms=terms, ticks=self.hold_ticks,
            elapsed=self.hold_ticks*self.dt, boundary_reason=self.local_boundary_reason)
        if terminated or truncated:
            info['grasp_hold_return'] = self.local_outcome
        return obs, task_reward, terminated, truncated, info
