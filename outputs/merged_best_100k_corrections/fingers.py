"""Side-only correction: PPO can move unsupported finger flexion joints."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from controller import acquisition

ORIGINAL_PRESSURE_COMMAND = acquisition.GraspAcquisition.pressure_command


def pressure_command(self, ramp, *, preload_effort=None, contacts=None):
    if not self.learned_force:
        return ORIGINAL_PRESSURE_COMMAND(self, ramp, preload_effort=preload_effort, contacts=contacts)
    scene = self.scene
    if contacts is None:
        contacts = self.pads.support_contacts(scene.data, acquisition.contact_state(scene),
                                             self.height_tolerance, loaded_only=False)
    loaded = {c['finger'] for c in contacts if c['normal_force'] > 0.}
    if loaded == {0, 1, 2}:
        return ORIGINAL_PRESSURE_COMMAND(self, ramp, preload_effort=preload_effort, contacts=contacts)

    # Match the native pressure equation, masking only its final restoration
    # output. Changing the reference before projection can also change thumb
    # opposition through cross-coupling from a zero-load thumb contact.
    lower, upper, gain, bias, *_ = self.servo
    gravity = scene.data.qfrc_bias[scene.joint_v[7:]]
    preload = self.preload_effort if preload_effort is None else np.asarray(preload_effort)
    friction = scene.model.dof_frictionloss[scene.joint_v[7:]]*np.sign(preload)
    normals = []
    if contacts:
        effort = acquisition.contact_maps(scene, contacts, effort_only=True)
        directions = effort.reshape(7, len(contacts), 4).mean(axis=2)
        for finger in range(3):
            indices = [i for i, c in enumerate(contacts) if c['finger'] == finger]
            if indices:
                loads = np.array([contacts[i]['normal_force'] for i in indices])
                weights = loads/loads.sum() if loads.sum() else np.full(len(indices), 1./len(indices))
                normals.append(directions[:, indices] @ weights)
    projector = np.eye(7)
    if normals:
        matrix = np.column_stack(normals)
        projector -= matrix @ np.linalg.pinv(matrix)
    q = scene.data.qpos[scene.hand_q]
    posture = projector @ (bias[:, 1]*(q-self.pressure_reference))
    for finger, (_, joints) in enumerate(acquisition.FINGERS):
        if finger not in loaded:
            posture[joints] = 0.
    position_bias = bias[:, 0]+bias[:, 1]*q
    return np.clip((gravity+ramp*(preload+friction)+posture-position_bias)/gain, lower, upper)


@contextmanager
def unsupported_finger_control():
    """Install only for this process's isolated comparison, then restore."""
    with patch.object(acquisition.GraspAcquisition, 'pressure_command', pressure_command):
        yield
