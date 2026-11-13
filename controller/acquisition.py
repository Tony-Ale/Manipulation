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
from scipy.spatial.transform import Rotation

from environment.model import HAND_NAMES, native_position_bounds
from .finger_pads import FingerPads, closure_position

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
    body = scene.body_ids['carton']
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
        forces = np.zeros((3*count, 4*count))
    centre = scene.data.xipos[scene.body_ids['carton']]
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
            forces[3*i:3*i+3, columns] = rays
    return effort if effort_only else (wrench, effort, normal, forces)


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


def allocate_forces(scene, contacts, load, settings, *, caps=None, parameters=None, preload=False):
    """Balance a wrench; optionally maximize the weakest finger's native preload.

    Joint/friction-constrained force optimization follows grasp-force planning;
    the max-min preload objective is our rigid-object G1 adaptation.
    https://elib.dlr.de/99425/
    """
    if not contacts:
        return None
    wrench, effort, normal, forces = contact_maps(scene, contacts)
    low, high, *_ = effort_bounds(scene, parameters)
    normal_effort = effort.reshape(7, len(contacts), 4).mean(axis=2) @ normal
    if preload:
        friction = scene.model.dof_frictionloss[scene.joint_v[7:]]
        low, high = low+friction, high-friction
    inequalities, bounds = [effort, -effort], [high, -low]
    if caps is not None:
        inequalities.append(normal)
        bounds.append(np.asarray(caps))
    # Normalize moment equations by object scale; this changes conditioning,
    # not the physical wrench equality or the native force bounds.
    scale = np.r_[np.ones(3), np.full(3, 1./np.linalg.norm(scene.geometry.size))]
    tolerance = settings['solver_tolerance']
    A, b = np.vstack(inequalities), np.concatenate(bounds)
    equality = wrench*scale[:, None]
    objective = np.ones(wrench.shape[1])
    equality_load = load*scale
    if preload:
        # Both the complete supporting wrench and the normal-only preload must
        # be actuable. Tangential friction is passive during supported closure.
        A = np.vstack([A, normal_effort, -normal_effort])
        b = np.r_[b, high, -low]
        A = np.column_stack([A, np.zeros(len(A))])
        common = np.array([normal[[i for i,c in enumerate(contacts) if c['finger'] == finger]].sum(axis=0)
                           for finger in range(3)])
        A = np.vstack([A, np.column_stack([-common, np.ones(3)])])
        b = np.r_[b, np.zeros(3)]
        equality = np.column_stack([equality, np.zeros(6)])
        objective = np.r_[np.zeros(wrench.shape[1]), -1.]
    result = linprog(objective, A_ub=A, b_ub=b,
        A_eq=equality, b_eq=equality_load, bounds=(0., None), method=settings['solver'],
        options=dict(primal_feasibility_tolerance=tolerance, dual_feasibility_tolerance=tolerance))
    if not result.success:
        return None
    coefficients = result.x[:-1] if preload else result.x
    return dict(forces=(forces @ coefficients).reshape(-1, 3), normal=normal @ coefficients,
                effort=effort @ coefficients, normal_effort=normal_effort @ coefficients,
                margin=float(result.x[-1]) if preload else None,
                residual=float(np.max(abs(wrench @ coefficients-load))))


class GraspAcquisition:
    """Synchronized touch -> native-effort ramp -> verified hold -> lifting.

    Position servos retain the physically selected finger posture. Unlike a
    Cartesian force controller, this does not assume a two-joint finger can
    independently command a three-dimensional contact force.
    """

    def __init__(self, scene, plan, config, *, learned_force=False):
        self.scene, self.plan = scene, plan
        self.learned_force = learned_force
        self.settings = config['acquisition']
        self.verify = self.settings.get('verification', True)
        self.height_tolerance = config['ik']['position_tolerance']
        self.servo = servo_parameters(scene)
        self.opening, self.closing = plan.grasp['opening'], plan.grasp['closing']
        self.pads = FingerPads(scene, self.opening, self.closing)
        fractions = np.asarray(plan.grasp['contact_quality']['contact_fractions'], dtype=float)
        self.touch = np.asarray(plan.grasp['contact_quality'].get('touch_target',
            self.opening+np.where(np.isfinite(fractions), fractions, 1.)*(self.closing-self.opening)))
        self.touch_waypoint = np.asarray(plan.grasp['contact_quality'].get('touch_waypoint', self.touch))
        event = plan.demonstration.events['grasp']
        self.duration = event['end_seconds']-event['start_seconds']
        self.settle = self.duration if self.settings['settle_seconds'] is None else self.settings['settle_seconds']
        self.initial_pose = scene.pose('carton')
        self.ready, self.phase, self.stable = False, 'touch', 0.
        self.started = self.last_time = None
        self.contact_times = {}
        self.max_tilt, self.last_force = 0., None
        self.reason = 'contacts_not_established'
        self.last_check, self.capacity = -np.inf, False
        self.contact_heights = {}
        self.verification = None
        self.preload_effort, self.pressure_reference, self.preload_margin = None, None, None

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
        position_bias = bias[:, 0]+bias[:, 1]*q
        return np.clip((gravity+ramp*(preload+friction)+posture-position_bias)/gain, lower, upper)

    def scheduled_effort_ready(self, elapsed):
        """Default timed handoff follows the opening-to-touch segment."""
        return elapsed >= 1.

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
        _, _, gravity, gain, _, lower, upper = effort_bounds(scene, self.servo)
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
        dt = 0. if self.last_time is None else now-self.last_time
        self.last_time = now
        raw_contacts = contact_state(scene)
        contacts = self.pads.support_contacts(data, raw_contacts, self.height_tolerance, loaded_only=False)
        touching = {c['finger'] for c in contacts}
        for finger in touching:
            if any(c['finger'] == finger and c['normal_force'] > 0. for c in contacts):
                self.contact_times.setdefault(finger, now)
        event = self.plan.demonstration.events['grasp']
        elapsed = (time-event['start_seconds'])/self.duration
        loaded_fingers = {c['finger'] for c in contacts if c['normal_force'] > 0.}
        established = loaded_fingers == {0, 1, 2}
        touch_aligned = ((self.learned_force or established) and touching == {0, 1, 2} and self.pads.contacts_valid(
            data, contacts, self.height_tolerance, loaded_only=False))
        # With verification disabled, scheduled closure starts learned effort;
        # contact quality remains observable and rewarded, never a lift gate.
        if not self.verify and self.learned_force and self.scheduled_effort_ready(elapsed):
            touch_aligned = True
        if self.started is None and not touch_aligned:
            self.stable = 0.
            self.reason = 'inner_pads_not_aligned' if touching == {0, 1, 2} else 'contacts_not_established'
            return self._closing_command(elapsed, raw_contacts)
        if self.started is None:
            if self.learned_force:
                # PPO supplies active squeeze; the LP below only verifies the
                # capacity of measured loads before lifting.
                self.preload_effort = np.zeros(7)
            else:
                load = np.r_[-scene.model.body_mass[scene.body_ids['carton']]*scene.model.opt.gravity, np.zeros(3)]
                allocation = allocate_forces(scene, contacts, load, self.settings, parameters=self.servo, preload=True)
                if allocation is None or allocation['margin'] <= self.settings['solver_tolerance']:
                    self.reason = 'preload_infeasible'
                    return self._closing_command(elapsed, raw_contacts)
                self.preload_effort = allocation['normal_effort']
                self.preload_margin = allocation['margin']
            self.pressure_reference = data.qpos[scene.hand_q].copy()
            self.started = now
        ramp = float(np.clip((now-self.started)/self.duration, 0., 1.))
        ramp = ramp*ramp*(3.-2.*ramp)
        # No physics or state update occurred since this contact measurement.
        command = self.pressure_command(ramp, contacts=contacts)
        if not self.verify:
            self.ready = ramp == 1.
            self.phase = 'holding' if self.ready else 'load'
            self.reason = 'verification_disabled'
            return command
        pose = scene.pose('carton')
        up = -scene.model.opt.gravity/np.linalg.norm(scene.model.opt.gravity)
        centre = data.xipos[scene.body_ids['carton']]
        self.contact_heights, centroids = {}, []
        for finger in touching:
            loaded = [c for c in contacts if c['finger'] == finger and c['normal_force'] > 0.]
            if loaded:
                self.contact_heights[finger] = float(sum(c['normal_force']*((c['point']-centre) @ up)
                    for c in loaded)/sum(c['normal_force'] for c in loaded))
        for finger in range(3):
            loaded = [c for c in contacts if c['finger'] == finger and c['normal_force'] > 0.]
            if loaded:
                centroids.append(sum(c['point']*c['normal_force'] for c in loaded)/sum(c['normal_force'] for c in loaded))
        triangle = (len(centroids) == 3 and np.linalg.matrix_rank(
            np.array(centroids[1:])-centroids[0], tol=self.height_tolerance) == 2)
        bottom = np.min((scene.geometry.vertices @ pose[:3, :3].T+pose[:3, 3]) @ up)
        underside = any(c['normal_force'] > 0. and c['point'] @ up <= bottom+self.height_tolerance
                        and c['frame'][0] @ up > 0. for c in contacts)
        tilt = float(Rotation.from_matrix(pose[:3, :3] @ self.initial_pose[:3, :3].T).magnitude())
        if not self.ready:
            self.max_tilt = max(self.max_tilt, tilt)
        object_velocity, hand_velocity = np.empty(6), np.empty(6)
        mujoco.mj_objectVelocity(scene.model, data, mujoco.mjtObj.mjOBJ_BODY, scene.body_ids['carton'], object_velocity, 0)
        mujoco.mj_objectVelocity(scene.model, data, mujoco.mjtObj.mjOBJ_SITE, scene.grasp_site, hand_velocity, 0)
        relative = object_velocity-hand_velocity
        relative[3:] -= np.cross(hand_velocity[:3], data.xipos[scene.body_ids['carton']]-scene.pose('grasp')[:3, 3])
        if ramp == 1. and now-self.last_check >= scene.config['controller_timestep']-1e-12:
            self.last_check = now
            load = np.r_[-scene.model.body_mass[scene.body_ids['carton']]*scene.model.opt.gravity, np.zeros(3)]
            measured = [c['normal_force'] for c in contacts]
            # A necessary upward-force bound rejects unloaded contacts cheaply;
            # passing it still requires the complete wrench/effort LP below.
            upward = upward_capacity(contacts, up)
            self.capacity = (established and upward+self.settings['solver_tolerance'] >= np.linalg.norm(load[:3])
                and allocate_forces(scene, contacts, load, self.settings, caps=measured, parameters=self.servo) is not None)
        self.last_force = np.array([c['normal_force'] for c in contacts])
        criteria = scene.config['evaluation']
        pads_aligned = self.pads.contacts_valid(data, contacts, self.height_tolerance)
        settled = (ramp == 1. and self.capacity and established and pads_aligned and triangle and not underside
            and tilt <= np.deg2rad(criteria['upright_degrees'])
            and np.linalg.norm(relative[3:]) <= criteria['linear_speed']
            and np.linalg.norm(relative[:3]) <= criteria['angular_speed'])
        self.stable = self.stable+dt if settled else 0.
        if self.stable >= self.settle:
            # Recheck the current forces at the lift decision, rather than
            # latching a certificate cached at the preceding controller tick.
            load = np.r_[-scene.model.body_mass[scene.body_ids['carton']]*scene.model.opt.gravity, np.zeros(3)]
            certificate = allocate_forces(scene, contacts, load, self.settings,
                caps=[c['normal_force'] for c in contacts], parameters=self.servo)
            self.ready = certificate is not None
            if self.ready:
                self.verification = dict(time=now, heights_com_m=dict(self.contact_heights),
                    force_by_finger=[sum(c['normal_force'] for c in contacts if c['finger'] == finger)
                                     for finger in range(3)], contact_centroids=np.array(centroids).tolist(),
                    wrench_residual=certificate['residual'], tilt_degrees=float(np.degrees(tilt)),
                    inner_faces_loaded=pads_aligned, preload_margin_n=self.preload_margin)
            else:
                self.stable = 0.
        self.phase = 'holding' if self.ready else 'stabilize' if ramp == 1. else 'load'
        self.reason = ((None if established else 'contacts_lost') if self.ready
                       else 'inner_pads_not_aligned' if established and not pads_aligned else 'hold_not_verified')
        return command
