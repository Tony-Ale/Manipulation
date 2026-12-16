"""Supported contact acquisition and native-servo force regulation.

ORION specifies grip status, not dexterous acquisition. This adaptation uses
friction-constrained wrench capacity (MIT Manipulator Control) and independent
contact feedback (Veiga et al., Sensors 2020). No live object pose is overwritten.
https://manipulation.csail.mit.edu/force.html
https://pmc.ncbi.nlm.nih.gov/articles/PMC7146159/
"""

import mujoco
import numpy as np
from scipy.optimize import linprog

from environment.model import HAND_NAMES, native_position_bounds
from .finger_pads import FingerPads, closure_position, touch_posture

FINGERS = (('thumb', slice(1, 3)), ('index', slice(3, 5)), ('middle', slice(5, 7)))


def upward_capacity(contacts, up):
    """Necessary upward friction-cone bound from native loads, not force closure."""
    return sum(c['normal_force']*(c['frame'][0] @ up+max(
        abs(c['friction'][0]*(c['frame'][1] @ up)), abs(c['friction'][1]*(c['frame'][2] @ up))))
        for c in contacts)


def contact_state(scene):
    """Read native finger/object points, inward normals, friction and actual load."""
    rows = []
    masks = getattr(scene, '_contact_geom_masks', None)
    if masks is None:
        # Geom names are model metadata, not changing contact measurements.
        fingers = np.full(scene.model.ngeom, -1, dtype=int)
        for geom, name in enumerate(scene.geom_names):
            for finger, (prefix, _) in enumerate(FINGERS):
                if name.startswith('right_hand_'+prefix+'_'):
                    fingers[geom] = finger
        objects = np.array([geom in scene.object_geoms for geom in range(scene.model.ngeom)])
        scene._contact_geom_masks = masks = fingers, objects
    fingers, objects = masks
    contacts = scene.data.contact
    first, second = contacts.geom1, contacts.geom2
    relevant = (contacts.efc_address >= 0) & (
        (objects[first] & (fingers[second] >= 0)) | (objects[second] & (fingers[first] >= 0)))
    wrench = np.empty(6)
    for index in np.flatnonzero(relevant):
        contact = contacts[index]
        a, b = int(first[index]), int(second[index])
        if a in scene.object_geoms:
            other, sign = b, -1.
        elif b in scene.object_geoms:
            other, sign = a, 1.
        finger = int(fingers[other])
        mujoco.mj_contactForce(scene.model, scene.data, index, wrench)
        rows.append(dict(finger=finger, geom=other, object_geom=b if sign > 0 else a,
            point=contact.pos.copy(), frame=sign*contact.frame.reshape(3, 3).copy(),
            friction=contact.friction[:2].copy(), normal_force=max(0., float(wrench[0]))))
    body = scene.body_ids['object']
    rotation, origin = scene.data.xmat[body].reshape(3, 3), scene.data.xpos[body]
    for row in rows:
        row['local_point'] = (row['point']-origin) @ rotation
    rows.sort(key=lambda row: (row['geom'], row['object_geom'], *row['local_point']))
    return rows


def contact_maps(scene, contacts, *, effort_only=False):
    """Native pyramidal friction rays -> COM wrench and finger-joint effort.

    The four rays match MuJoCo's condim=3 pyramidal cone. They are a conservative
    inner approximation for an elliptic cone; extra torsional contact capacity is
    not assumed. Native contact patches retain all their individual points.
    """
    count = len(contacts)
    effort = np.zeros((7, 4*count))
    if not effort_only:
        wrench, normal = np.zeros((6, 4*count)), np.zeros((count, 4*count))
    centre = scene.data.xipos[scene.body_ids['object']]
    jacobian = np.zeros((3, scene.model.nv))
    for i, contact in enumerate(contacts):
        n, t1, t2 = contact['frame']
        mu1, mu2 = contact['friction']
        rays = np.array([n+mu1*t1, n-mu1*t1, n+mu2*t2, n-mu2*t2]).T
        columns = slice(4*i, 4*i+4)
        if not effort_only:
            wrench[:3, columns] = rays
            wrench[3:, columns] = np.cross(contact['point']-centre, rays.T).T
        if contact['finger'] is not None:
            mujoco.mj_jac(scene.model, scene.data, jacobian, None, contact['point'],
                          int(scene.model.geom_bodyid[contact['geom']]))
            effort[:, columns] = jacobian[:, scene.joint_v[7:]].T @ rays
        if not effort_only:
            normal[i, columns] = 1.
    return effort if effort_only else (wrench, effort, normal)


def servo_parameters(scene):
    """Read immutable native servo/force limits once, rather than at every substep."""
    model, actuators = scene.model, scene.hand_u
    lower, upper = native_position_bounds(model, HAND_NAMES)
    lo, hi = np.full(7, -np.inf), np.full(7, np.inf)
    for i, name in enumerate(HAND_NAMES):
        joint = model.joint(name).id
        if model.jnt_actfrclimited[joint]:
            lo[i] = max(lo[i], model.jnt_actfrcrange[joint, 0])
            hi[i] = min(hi[i], model.jnt_actfrcrange[joint, 1])
        if model.actuator_forcelimited[actuators[i]]:
            lo[i] = max(lo[i], model.actuator_forcerange[actuators[i], 0])
            hi[i] = min(hi[i], model.actuator_forcerange[actuators[i], 1])
    return lower, upper, model.actuator_gainprm[actuators, 0].copy(), model.actuator_biasprm[actuators].copy(), lo, hi


def effort_bounds(scene, parameters=None):
    """Intersect native joint-force limits with achievable position-servo targets."""
    lower, upper, gain, bias, force_low, force_high = servo_parameters(scene) if parameters is None else parameters
    data = scene.data
    offset = bias[:, 0]+bias[:, 1]*data.qpos[scene.hand_q]+bias[:, 2]*data.qvel[scene.joint_v[7:]]
    lo, hi = np.maximum(gain*lower+offset, force_low), np.minimum(gain*upper+offset, force_high)
    gravity = data.qfrc_bias[scene.joint_v[7:]]-data.qfrc_passive[scene.joint_v[7:]]
    return lo-gravity, hi-gravity, gravity, gain, offset, lower, upper


def grip_preload(scene, contacts, load, settings, parameters):
    """Find the baseline squeeze that maximizes the weakest finger's preload.

    Joint/friction-constrained force optimization follows grasp-force planning;
    the max-min preload objective is our rigid-object G1 adaptation.
    https://elib.dlr.de/99425/
    """
    if not contacts:
        return None
    wrench, effort, normal = contact_maps(scene, contacts)
    low, high, *_ = effort_bounds(scene, parameters)
    normal_effort = effort.reshape(7, len(contacts), 4).mean(axis=2) @ normal
    friction = scene.model.dof_frictionloss[scene.joint_v[7:]]
    low, high = low+friction, high-friction
    # Normalize moment equations by object scale; this changes conditioning,
    # not the physical wrench equality or the native force bounds.
    scale = np.r_[np.ones(3), np.full(3, 1./np.linalg.norm(scene.geometry.size))]
    tolerance = settings['solver_tolerance']
    # Both the complete supporting wrench and the normal-only preload must
    # be actuable. Tangential friction is passive during supported closure.
    A = np.vstack([effort, -effort, normal_effort, -normal_effort])
    A = np.column_stack([A, np.zeros(len(A))])
    common = np.array([normal[[i for i,c in enumerate(contacts) if c['finger'] == finger]].sum(axis=0)
                       for finger in range(3)])
    A = np.vstack([A, np.column_stack([-common, np.ones(3)])])
    b = np.r_[high, -low, high, -low, np.zeros(3)]
    equality = np.column_stack([wrench*scale[:, None], np.zeros(6)])
    objective = np.r_[np.zeros(wrench.shape[1]), -1.]
    result = linprog(objective, A_ub=A, b_ub=b,
        A_eq=equality, b_eq=load*scale, bounds=(0., None), method=settings['solver'],
        options=dict(primal_feasibility_tolerance=tolerance, dual_feasibility_tolerance=tolerance))
    if not result.success or result.x[-1] <= tolerance:
        return None
    return normal_effort @ result.x[:-1]


class GraspAcquisition:
    """Close the fingers, build grip effort and maintain it during the carry.

    Position servos retain the physically selected finger posture. Unlike a
    Cartesian force controller, this does not assume a two-joint finger can
    independently command a three-dimensional contact force.
    """

    def __init__(self, scene, plan, config, *, learned_force=False):
        self.scene, self.plan = scene, plan
        self.learned_force = learned_force
        self.unloaded_finger_correction = config.get("unloaded_finger_correction", False)
        self.settings = config['acquisition']
        self.height_tolerance = config['ik']['position_tolerance']
        self.servo = servo_parameters(scene)
        self.opening, self.closing = plan.grasp['opening'], plan.grasp['closing']
        self.pads = FingerPads(scene)
        self.touch = touch_posture(plan.grasp['contact_quality'], self.opening, self.closing)
        self.touch_waypoint = np.asarray(plan.grasp['contact_quality'].get('touch_waypoint', self.touch))
        event = plan.demonstration.events['grasp']
        self.duration = event['end_seconds']-event['start_seconds']
        self.initial_pose = scene.pose('object')
        self.ready = False
        self.started = None
        self.preload_effort, self.pressure_reference = None, None

    def pressure_command(self, ramp, *, preload_effort=None, contacts=None):
        """Native servo compliance about the touch pose, not a full-curl endpoint."""
        scene = self.scene
        lower, upper, gain, bias, *_ = self.servo
        gravity = scene.data.qfrc_bias[scene.joint_v[7:]]
        preload = self.preload_effort if preload_effort is None else np.asarray(preload_effort)
        friction = scene.model.dof_frictionloss[scene.joint_v[7:]]*np.sign(preload)
        if contacts is None:
            contacts = self.pads.support_contacts(scene.data, contact_state(scene),
                                                 self.height_tolerance, loaded_only=False)
        normals = []
        if contacts:
            # Grip feedback only uses joint effort, not the LP's wrench matrices.
            effort = contact_maps(scene, contacts, effort_only=True)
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
        if self.learned_force and self.unloaded_finger_correction:
            loaded = {contact['finger'] for contact in contacts if contact['normal_force'] > 0.}
            for finger, (_, joints) in enumerate(FINGERS):
                if finger not in loaded:
                    posture[joints] = 0.
        position_bias = bias[:, 0]+bias[:, 1]*q
        return np.clip((gravity+ramp*(preload+friction)+posture-position_bias)/gain, lower, upper)

    def _closing_command(self, elapsed, contacts):
        """Build positional closure only while it is the command being applied."""
        scene, data = self.scene, self.scene.data
        u = float(np.clip(elapsed, 0., 1.))
        command = self.opening.copy()
        for _, joints in FINGERS:
            command[joints] = closure_position(self.opening[joints], self.touch_waypoint[joints],
                                              self.touch[joints], u*u*(3.-2.*u))
        extra = float(np.clip(elapsed-1., 0., 1.))
        command += extra*extra*(3.-2.*extra)*(self.closing-self.touch)
        lower, upper, gain, *_ = self.servo
        dofs = scene.joint_v[7:]
        gravity = data.qfrc_bias[dofs]-data.qfrc_passive[dofs]
        for finger in {c['finger'] for c in contacts if c['normal_force'] > 0.}:
            joints = FINGERS[finger][1]
            command[joints] = data.qpos[scene.hand_q[joints]]+gravity[joints]/gain[joints]
        return np.clip(command, lower, upper)

    def step(self, time):
        """Ramp native closing effort; keep native damping and physical force limits."""
        if self.ready:
            return self.pressure_command(1.)
        scene, data = self.scene, self.scene.data
        now = float(data.time)
        raw_contacts = contact_state(scene)
        contacts = self.pads.support_contacts(data, raw_contacts, self.height_tolerance, loaded_only=False)
        if self.started is None:
            event = self.plan.demonstration.events['grasp']
            elapsed = (time-event['start_seconds'])/self.duration
            # PPO can supply squeeze at pad contact or at the scheduled end of closure.
            # The baseline needs load at all three pads to calculate its squeeze.
            fingers = {c['finger'] for c in contacts if self.learned_force or c['normal_force'] > 0.}
            if fingers != {0, 1, 2} and not (self.learned_force and elapsed >= 1.):
                return self._closing_command(elapsed, raw_contacts)
            if self.learned_force:
                self.preload_effort = np.zeros(7)
            else:
                load = np.r_[-scene.model.body_mass[scene.body_ids['object']]*scene.model.opt.gravity, np.zeros(3)]
                self.preload_effort = grip_preload(scene, contacts, load, self.settings, self.servo)
                if self.preload_effort is None:
                    return self._closing_command(elapsed, raw_contacts)
            self.pressure_reference = data.qpos[scene.hand_q].copy()
            self.started = now
        ramp = float(np.clip((now-self.started)/self.duration, 0., 1.))
        ramp = ramp*ramp*(3.-2.*ramp)
        self.ready = ramp == 1.
        return self.pressure_command(ramp, contacts=contacts)
