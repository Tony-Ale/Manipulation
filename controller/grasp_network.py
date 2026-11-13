"""Metric surface-to-grasp network shared by online training and inference."""
import time

import mujoco
import numpy as np
import torch
from torch import nn

from .grasp import pad_contacts_valid
from .grasp_contacts import GraspContacts
from .grasp_posture import private_scene
from .ik import InfeasibleIK, InverseKinematics, planning_settings
from .release import clearance_pose
from environment.model import HAND_NAMES, native_position_bounds
from rl.observations import pose_features


class Generator(nn.Module):
    def __init__(self, config):
        super().__init__()
        widths = [6, *config['point_layers']]
        layers = []
        for a, b in zip(widths, widths[1:]):
            layers.extend([nn.Linear(a, b), nn.ReLU()])
        self.points = nn.Sequential(*layers)
        width = config['hidden']
        self.proposals = config['proposals']
        self.predict_placement = config.get('predict_placement', False)
        self.output_size = 39 if self.predict_placement else 30
        condition = widths[-1]+24
        self.decoder = nn.Sequential(nn.Linear(condition, width), nn.ReLU(),
                                     nn.Linear(width, width), nn.ReLU(), nn.Linear(width, self.proposals*30))
        if self.predict_placement:
            self.placement = nn.Sequential(nn.Linear(condition+30, width), nn.ReLU(), nn.Linear(width, 9))
        # Multiple valid grasps need separate modes, not an averaged posture.
        # This head chooses one neural output; no geometric search is added.
        self.mode_probabilities = nn.Linear(condition, self.proposals) if self.proposals > 1 else None
        self.register_buffer('mean', torch.zeros(self.output_size))
        self.register_buffer('scale', torch.ones(self.output_size))

    def predict(self, condition):
        grasp = self.decoder(condition).reshape(-1, self.proposals, 30)
        if not self.predict_placement:
            return grasp
        context = condition[:, None].expand(-1, self.proposals, -1)
        return torch.cat([grasp, self.placement(torch.cat([context, grasp], -1))], -1)

    def condition(self, points, context):
        # Fixed metre-to-centimetre conversion conditions the small geometric
        # differences numerically. Object size is preserved; no per-object
        # resizing, learned/running input normalization or category ID is used.
        points = points.clone()
        points[..., :3] *= 100.
        context = context.clone()
        context[..., :3] *= 100.
        context[..., 9:12] *= 100.
        context[..., 18:] *= 100.
        return torch.cat([self.points(points).amax(1), context], -1)

    def losses(self, points, context, target):
        condition = self.condition(points, context)
        normalized = (target-self.mean)/self.scale
        prediction = self.predict(condition)
        errors = (prediction-normalized[:, None]).square().mean(-1)
        best = errors.argmin(-1)
        loss = errors.amin(-1)
        if self.mode_probabilities is not None:
            # Mode classification must not distort the geometric encoder.
            loss = loss+nn.functional.cross_entropy(
                self.mode_probabilities(condition.detach()), best, reduction='none')
        return loss

    def forward(self, points, context, target):
        return self.losses(points, context, target).mean()

    def generate(self, points, context, count):
        device = next(self.parameters()).device
        with torch.no_grad():
            condition = self.condition(torch.as_tensor(points, dtype=torch.float32, device=device)[None],
                                       torch.as_tensor(context, dtype=torch.float32, device=device)[None])
            if not 1 <= count <= self.proposals:
                raise ValueError('Requested more proposals than the generator produces')
            values = self.predict(condition)[0]
            if self.mode_probabilities is not None:
                order = self.mode_probabilities(condition).argsort(dim=-1, descending=True)[0]
                values = values[order[:count]]
            else:
                values = values[:count]
            return (values*self.scale+self.mean).cpu().numpy()



def rotation(columns):
    first, second = np.asarray(columns).reshape(2, 3)
    if not np.isfinite(columns).all() or np.linalg.norm(first) <= np.finfo(float).eps:
        raise ValueError('Generated wrist rotation has a degenerate first axis')
    first = first/np.linalg.norm(first)
    second = second-first*(first @ second)
    if np.linalg.norm(second) <= np.finfo(float).eps:
        raise ValueError('Generated wrist rotation axes are collinear')
    second = second/np.linalg.norm(second)
    return np.column_stack([first, second, np.cross(first, second)])

def scene_input(scene, count=128, *, surface_resamples=1):
    samples = [np.column_stack(scene.geometry.sample_surface(count, seed=seed)).astype(np.float32)
               for seed in range(surface_resamples)]
    relative = np.linalg.inv(scene.pose('carton'))
    context = np.r_[pose_features(relative @ scene.pose('grasp')),
                    pose_features(relative @ scene.pose('container')),
                    scene.parameters['container_size'], scene.geometry.size]
    return (samples[0] if surface_resamples == 1 else np.stack(samples)), context.astype(np.float32)


def generated_quality_valid(quality, settings):
    """Optional contact-quality rejection, separate from native IK."""
    return (quality['opening_penetration_m'] <= 0. and not quality['missing_contacts']
            and all(p and p['front_surface'] and p['angle'] < np.pi/2
                    and p['interior_metres'] >= settings['position_tolerance']
                    for p in quality['pad_contacts']))


def generated_grasp(scene, config, model, point_count=128, *, use_placement=None):
    """Direct neural proposal, optional geometric rejection, never grasp fitting."""
    started = time.perf_counter()
    points, context = scene_input(scene, point_count)
    object_from_world = np.linalg.inv(scene.pose('carton'))
    values = model.generate(points, context, model.proposals)
    generated = time.perf_counter()-started
    lower, upper = native_position_bounds(scene.model, HAND_NAMES)
    solver = InverseKinematics(scene, planning_settings(config))
    checks = config.get('planning_checks', True)
    probe = GraspContacts(scene, config['grasp']['closure_samples'], config['grasp']['contact_fraction_tolerance'],
                          method=config['grasp']['method'], height_tolerance=config['ik']['position_tolerance']) if checks else None
    candidates, diagnostics = [], []
    for index, value in enumerate(values):
        if not np.isfinite(value).all():
            diagnostics.append(dict(index=index, reason='nonfinite_prediction')); continue
        target = np.eye(4)
        placement = None
        try:
            target[:3, :3] = rotation(value[3:9]); target[:3, 3] = value[:3]
            if model.predict_placement and use_placement is not False:
                placement = np.eye(4)
                placement[:3, :3] = rotation(value[33:39]); placement[:3, 3] = value[30:33]
        except ValueError as error:
            diagnostics.append(dict(index=index, reason='rotation', error=str(error))); continue
        world = scene.pose('carton') @ target
        touch, opening, closing = [np.clip(v, lower, upper) for v in (value[9:16], value[16:23], value[23:30])]
        seed = scene.data.qpos.copy(); seed[scene.hand_q] = touch
        try:
            q, error = solver.fit(seed, world)
        except InfeasibleIK as error:
            diagnostics.append(dict(index=index, reason='ik', error=str(error))); continue
        if not error['converged']:
            diagnostics.append(dict(index=index, reason='ik', error=error)); continue
        q[scene.hand_q] = touch
        if checks:
            quality = probe.evaluate(q, opening, closing, touch)
            diagnostics.append(dict(index=index, missing_contacts=quality['missing_contacts'],
                opening_penetration_m=quality['opening_penetration_m'],
                pad_angles=[p['angle'] if p else None for p in quality['pad_contacts']]))
            if not generated_quality_valid(quality, config['ik']):
                continue
            # Checking the prescribed closing sweep must not replace the
            # network's finger target with the probe's computed contact pose.
            quality.update(touch_target=touch.tolist(), touch_waypoint=touch.tolist())
        else:
            quality = dict(touch_target=touch.tolist(), touch_waypoint=touch.tolist(),
                           contact_fractions=[1.]*7)
        private = private_scene(scene, scene.data)
        private.data.qpos[:] = q
        mujoco.mj_forward(scene.model, private.data)
        achieved = private.pose('grasp')
        try:
            pregrasp = clearance_pose(private, opening, config['release']['opening_resolution_rad'])
        except ValueError as error:
            diagnostics.append(dict(index=index, reason='pregrasp', error=str(error))); continue
        candidates.append(dict(pose=achieved, pregrasp=pregrasp, joints=q.copy(), opening=opening,
            closing=closing, width=float(np.linalg.norm(scene.geometry.size)),
            object_to_hand=object_from_world @ achieved, withdrawal_delay_fraction=0.,
            contact_quality=quality, constraints_satisfied=pad_contacts_valid(quality, config['ik']) if checks else None,
            neural_proposal=index))
        if placement is not None:
            # The head predicts the held wrist target, not the object's pose
            # after it has fallen/settled following release.
            candidates[-1]['placement'] = (scene.pose('container') @ placement @
                                           np.linalg.inv(candidates[-1]['object_to_hand']))
    if not candidates:
        gate = 'native IK/contact checks' if checks else 'native IK'
        raise ValueError(f'No generated proposal passed {gate}: {diagnostics}')
    return {**candidates[0], 'alternatives': candidates[1:], 'diagnostics': diagnostics,
            'neural_generation_seconds': generated,
            'native_proposal_check_seconds': time.perf_counter()-started-generated}
