"""Read-only acquisition metrics with three snapshots and no geometry queries."""
import numpy as np

from controller.acquisition import FINGERS


class TrainingMeasurements:
    def __init__(self):
        self.snapshots, self.contact_times = {}, {}
        self.maximum_penetration = 0.
        self.bound_samples = np.zeros(7, dtype=int)
        self.samples = 0
        self.finger_mask = self.object_mask = None

    def __call__(self, env, observation, info):
        if not env.plan_available:
            return
        scene, grip = env.scene, env.controller.acquisition
        if self.finger_mask is None:
            self.finger_mask = np.zeros(scene.model.ngeom, dtype=bool)
            self.object_mask = np.zeros(scene.model.ngeom, dtype=bool)
            for name, _ in FINGERS:
                self.finger_mask[list(scene.finger_geoms[name])] = True
            self.object_mask[list(scene.object_geoms)] = True
        contacts = scene.data.contact
        a, b = contacts.geom1, contacts.geom2
        relevant = ((self.finger_mask[a] & self.object_mask[b])
                    | (self.object_mask[a] & self.finger_mask[b]))
        if np.any(relevant):
            self.maximum_penetration = max(self.maximum_penetration, -float(np.min(contacts.dist[relevant])))
        self.contact_times = {FINGERS[index][0]: float(time) for index, time in grip.contact_times.items()}
        lower, upper = grip.servo[:2]
        applied = env.last_command[scene.hand_u]
        self.bound_samples += (np.isclose(applied, lower, rtol=0., atol=1e-10)
                               | np.isclose(applied, upper, rtol=0., atol=1e-10))
        self.samples += 1
        events = env.controller.plan.demonstration.events
        targets = dict(closure_end=events['grasp']['end_seconds'],
            before_lift=events['lift_off']['start_seconds'] - env.policy_dt, lift_end=env.lift_end)
        due = [name for name, time in targets.items()
               if name not in self.snapshots and env.source_time >= time - 1e-8]
        if not due:
            return
        wrist, obj = scene.pose('grasp'), scene.pose('carton')
        relative = np.eye(4)
        relative[:3, :3] = wrist[:3, :3].T @ obj[:3, :3]
        relative[:3, 3] = (obj[:3, 3] - wrist[:3, 3]) @ wrist[:3, :3]
        row = dict(source_seconds=float(env.source_time), simulation_seconds=float(scene.data.time),
            next_command_source_seconds=float(env.command_time),
            next_wrist_target=env.target_hand.tolist(), achieved_wrist=wrist.tolist(),
            object_in_wrist=relative.tolist(), next_nominal_hand=env.nominal_command[scene.hand_u].tolist(),
            last_applied_hand=applied.tolist(), hand_position=scene.data.qpos[scene.hand_q].tolist(),
            opening=grip.opening.tolist(), touch=grip.touch.tolist(), closing=grip.closing.tolist(),
            active_grip_phase=grip.phase, effort_started_simulation_seconds=grip.started,
            inner_load_N=env.grasp_feedback['inner_load'].tolist(),
            alignment=env.grasp_feedback['alignment'].tolist())
        for name in due:
            self.snapshots[name] = row

    def summary(self):
        drift = None
        if 'closure_end' in self.snapshots and 'before_lift' in self.snapshots:
            first = np.asarray(self.snapshots['closure_end']['object_in_wrist'])
            last = np.asarray(self.snapshots['before_lift']['object_in_wrist'])
            translation = 1000. * (last[:3, 3] - first[:3, 3])
            cosine = (np.trace(last[:3, :3] @ first[:3, :3].T) - 1.) / 2.
            drift = dict(translation_wrist_mm=translation.tolist(),
                translation_mm=float(np.linalg.norm(translation)),
                rotation_degrees=float(np.degrees(np.arccos(np.clip(cosine, -1., 1.)))))
        times = list(self.contact_times.values())
        return dict(first_accepted_contact_simulation_seconds=self.contact_times.copy(),
            all_three_contact_spread_seconds=max(times) - min(times) if len(times) == 3 else None,
            maximum_sampled_finger_object_penetration_mm=1000. * self.maximum_penetration,
            native_bound_hit_samples=self.bound_samples.tolist(), native_clipping_count=None,
            policy_step_samples=self.samples, closure_to_prelift_drift=drift, snapshots=self.snapshots)
