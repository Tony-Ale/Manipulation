"""Mode-priority and coherent grasp edits before the existing neural planner."""
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import controller.grasp_network as neural
from controller.grasp import hand_vertices
from environment.model import HAND_NAMES, native_position_bounds
from rl.observations import pose_features


ORIGINAL_GENERATE = neural.generated_grasp


def split_action(action):
    raw = np.asarray(action, dtype=float)
    if raw.shape != (20,) or not np.isfinite(raw).all():
        raise ValueError('Expected one finite mode and 19 finite residual coordinates')
    mode = int(raw[0])
    if raw[0] != mode or not 0 <= mode < 4:
        raise ValueError('Proposal mode must be an integer from zero to three')
    return mode, np.clip(raw[1:], -1., 1.)


def finger_correction_bounds(value, lower, upper):
    """Common touch/closing offsets that keep both postures within native bounds."""
    touch = np.clip(value[9:16], lower, upper)
    closing = np.clip(value[23:30], lower, upper)
    return np.maximum(lower - touch, lower - closing), np.minimum(upper - touch, upper - closing)


def edit_proposals(values, action, size, lower, upper):
    """Correct the requested mode and try it first, retaining remaining prior order."""
    values = np.asarray(values)
    if values.shape != (4, 39) or not np.isfinite(values).all():
        raise ValueError('Expected four finite 39-coordinate neural proposals')
    mode, delta = split_action(action)
    order = [mode, *[index for index in range(4) if index != mode]]
    result = values.copy()
    old, new = values[mode], result[mode]
    if np.any(delta[:6]):
        try:
            old_rotation, placement_rotation = neural.rotation(old[3:9]), neural.rotation(old[33:39])
        except ValueError:
            pass  # The native decoder can reject this mode and retain its alternatives.
        else:
            old_pose = np.eye(4)
            old_pose[:3, :3], old_pose[:3, 3] = old_rotation, old[:3]
            new_pose = old_pose.copy()
            new_pose[:3, :3] = Rotation.from_rotvec(delta[3:6] * np.pi).as_matrix() @ old_pose[:3, :3]
            new_pose[:3, 3] += delta[:3] * size
            placement = np.eye(4)
            placement[:3, :3], placement[:3, 3] = placement_rotation, old[30:33]
            new[:9] = pose_features(new_pose)
            # Preserve the destination object pose while changing the held wrist pose.
            new[30:39] = pose_features(placement @ np.linalg.inv(old_pose) @ new_pose)
    if np.any(delta[12:]):
        lo, hi = finger_correction_bounds(old, lower, upper)
        offset = np.clip(delta[12:] * (upper - lower), lo, hi)
        new[9:16] = np.clip(old[9:16], lower, upper) + offset
        new[23:30] = np.clip(old[23:30], lower, upper) + offset
    return result[order], order


def apply_approach(candidate, delta, scene):
    """Edit the selected candidate's actual geometric pregrasp in object coordinates."""
    if not np.any(delta[6:12]):
        return
    obj = scene.pose('carton')
    local = np.linalg.inv(obj) @ candidate['pregrasp']
    local[:3, 3] += delta[6:9] * scene.geometry.size
    local[:3, :3] = Rotation.from_rotvec(delta[9:12] * np.pi).as_matrix() @ local[:3, :3]
    candidate['pregrasp'] = obj @ local


class NominalApproaches:
    """Desired approach offsets from local hand FK, without an arm IK solve."""
    def __init__(self, scene, resolution):
        if not np.isfinite(resolution) or resolution <= 0.:
            raise ValueError('Opening resolution must be positive and finite')
        self.scene, self.resolution = scene, resolution
        self.data = mujoco.MjData(scene.model)
        self.data.qpos[:] = scene.data.qpos
        self.site = scene.model.site('grasp').id
        self.sweeps = {}

    def local_sweep(self, touch, opening):
        key = (touch.tobytes(), opening.tobytes())
        if key not in self.sweeps:
            count = max(1, int(np.ceil(np.max(np.abs(opening - touch)) / self.resolution)))
            vertices = []
            for fraction in np.linspace(0., 1., count + 1):
                self.data.qpos[self.scene.hand_q] = touch + fraction * (opening - touch)
                mujoco.mj_kinematics(self.scene.model, self.data)
                parts = hand_vertices(self.scene.model, self.data, self.site, include_primitives=True)
                vertices.append(np.vstack(list(parts.values())))
            self.sweeps[key] = vertices
        return self.sweeps[key]

    def features(self, values, lower, upper):
        scene = self.scene
        obj, container = scene.pose('carton'), scene.pose('container')
        normal = container[:3, 2]
        rim = (container[:3, 3] @ normal + scene.parameters['wall_thickness']
               + scene.parameters['container_size'][2])
        top = np.max((scene.geometry.vertices @ obj[:3, :3].T + obj[:3, 3]) @ normal)
        result = []
        for value in values:
            try:
                rotation = obj[:3, :3] @ neural.rotation(value[3:9])
            except ValueError:
                result.append(np.zeros(3))
                continue
            origin = obj[:3, :3] @ value[:3] + obj[:3, 3]
            touch, opening = np.clip(value[9:16], lower, upper), np.clip(value[16:23], lower, upper)
            lowest = min(float(np.min((points @ rotation.T + origin) @ normal))
                         for points in self.local_sweep(touch, opening))
            offset = normal * max(0., max(rim, top) - lowest)
            result.append((obj[:3, :3].T @ offset) / scene.geometry.size)
        return np.asarray(result, dtype=np.float32)


class ProposalSource:
    def __init__(self, head=None, deterministic=False, action=None, seed=43,
                 on_complete=None, scene_sampler=None, case_index=0):
        self.head, self.deterministic, self.action = head, deterministic, action
        self.random = torch.Generator().manual_seed(seed)
        self.version, self.on_complete = 0, on_complete
        self.scene_sampler, self.case_index = scene_sampler, case_index

    def sample(self, observation):
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (328,) or not np.isfinite(observation).all():
            raise ValueError('Expected 328 finite proposal input features')
        if self.action is not None:
            record = dict(observation=observation.copy(), action=np.asarray(self.action).copy(),
                          log_prob=0., value=0.)
        else:
            if self.head is None:
                raise RuntimeError('Attach the proposal head before resetting an episode')
            record = self.head.sample(observation, self.deterministic, generator=self.random)
        mode, _ = split_action(record['action'])
        return dict(record, version=self.version, requested_mode=mode)


class ProposalAdapter:
    def __init__(self, source):
        self.source, self.record = source, None

    def generated(self, scene, config, model, point_count=128, use_placement=None):
        if model.proposals != 4 or model.output_size != 39:
            raise ValueError('This experiment requires the four-mode grasp-and-placement generator')
        original, condition = model.generate, model.condition
        lower, upper = native_position_bounds(scene.model, HAND_NAMES)
        nominal = NominalApproaches(scene, config['release']['opening_resolution_rad'])
        captured, mode_order, priority = [], [], []

        def capture(points, context):
            value = condition(points, context)
            captured.append(value.detach())
            return value

        def propose(points, context, count):
            with patch.object(model, 'condition', capture):
                values = original(points, context, count)
            if np.shape(values) != (4, 39) or not np.isfinite(values).all():
                raise ValueError('Expected four finite grasp-and-placement proposals')
            with torch.no_grad():
                logits = model.mode_probabilities(captured[0])[0]
                ranks = logits.argsort(descending=True)
            mode_order[:] = ranks.cpu().tolist()
            hints = nominal.features(values, lower, upper)
            obj = scene.pose('carton')
            table = scene.model.geom('table').id
            table_z = scene.data.geom_xpos[table, 2] + scene.model.geom_size[table, 2]
            table_plane = np.r_[obj[:3, :3].T @ [0., 0., 1.], (obj[2, 3] - table_z) * 100.]
            normalized = (values - model.mean.cpu().numpy()) / model.scale.cpu().numpy()
            observation = np.r_[captured[0][0].cpu().numpy(), normalized.ravel(),
                                 hints.ravel(), table_plane, logits[ranks].cpu().numpy()].astype(np.float32)
            self.record = self.source.sample(observation)
            mode, _ = split_action(self.record['action'])
            lo, hi = finger_correction_bounds(values[mode], lower, upper)
            self.record.update(generator_mode_order=mode_order.copy(),
                               finger_offset_lower=lo.tolist(), finger_offset_upper=hi.tolist())
            corrected, order = edit_proposals(values, self.record['action'], scene.geometry.size, lower, upper)
            priority[:] = order
            self.record['priority_order'] = order.copy()
            return corrected

        with patch.object(model, 'generate', propose):
            result = ORIGINAL_GENERATE(scene, config, model, point_count, use_placement=use_placement)
        requested, delta = split_action(self.record['action'])
        for candidate in [result, *result.get('alternatives', [])]:
            mode = priority[candidate['neural_proposal']]
            candidate.update(proposal_mode=mode, requested_proposal_mode=requested,
                generator_mode_id=mode_order[mode], requested_generator_mode_id=mode_order[requested],
                proposal_edited=mode == requested)
            if mode == requested:
                apply_approach(candidate, delta, scene)
        return result
