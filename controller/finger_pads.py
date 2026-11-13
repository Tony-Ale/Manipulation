"""Native G1 inner faces; contact-normal fitting is an adaptation beyond ORION.

Normal alignment and penetration checks follow grasp-pose optimization, rather
than assigning grasp poses to object categories (Diffangle-Grasp, Section 2.3):
https://www.mdpi.com/2313-7673/10/8/492
"""

import mujoco
import numpy as np
from math import ceil
from itertools import product
from scipy.optimize import least_squares, minimize
from scipy.spatial import ConvexHull

from environment.model import ARM_NAMES, HAND_NAMES, native_position_bounds
from .native import contact_derivatives


def closure_position(opening, waypoint, closing, fraction):
    """Interpolate two joint-space segments by their actual arc lengths."""
    first, second = np.linalg.norm(waypoint-opening), np.linalg.norm(closing-waypoint)
    total = first+second
    if total == 0.:
        return closing.copy()
    distance = float(np.clip(fraction, 0., 1.))*total
    if distance <= first and first > 0.:
        return opening+(distance/first)*(waypoint-opening)
    return waypoint+((distance-first)/second)*(closing-waypoint) if second > 0. else closing.copy()


def native_inner_surface(scene, finger, link, index, opening, closing):
    """Recover one native phalanx inner face from its mesh/box and closing axis."""
    from .grasp import native_hand_targets
    opening, closing = native_hand_targets(scene)
    model, data = scene.model, scene.data
    body = model.body(f'right_hand_{finger}_{link}_link').id
    geom = next(g for g, name in enumerate(scene.geom_names)
                if name.startswith(f'right_hand_{finger}_{link}_link')
                and (model.geom_contype[g] or model.geom_conaffinity[g]))
    mesh = model.geom_dataid[geom]
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        local = model.mesh_vert[start:start+count]
    elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        local = np.array(list(product((-1., 1.), repeat=3)))*model.geom_size[geom]
    else:
        raise ValueError('Unsupported native finger collision surface')
    world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
    vertices = (world-data.xpos[body]) @ data.xmat[body].reshape(3, 3)
    joint = model.joint(HAND_NAMES[index]).id
    origin = model.body_ipos[body]
    front = np.sign(closing[index]-opening[index])*np.cross(
        model.jnt_axis[joint], origin-model.jnt_pos[joint])
    front /= np.linalg.norm(front)
    # MuJoCo collides mesh convex hulls, not the decorative STL triangles.
    # Ray through the distal COM locates the central inner collision face;
    # choosing the largest facet could instead select the joint recess.
    hull = ConvexHull(vertices).equations
    if np.max(hull[:, :3] @ origin+hull[:, 3]) > 0.:
        origin = vertices.mean(0)
    direction = hull[:, :3] @ front
    distance = np.divide(-(hull[:, :3] @ origin+hull[:, 3]), direction,
        out=np.full(len(hull), np.inf), where=direction > 0.)
    hit = int(np.argmin(distance))
    centre, collision_normal = origin+front*distance[hit], hull[hit, :3]
    normal = collision_normal
    longitudinal = origin-model.jnt_pos[joint]
    longitudinal -= normal*(longitudinal @ normal)
    longitudinal /= np.linalg.norm(longitudinal)
    tangent = np.column_stack((longitudinal, np.cross(normal, longitudinal)))
    footprint = ConvexHull((vertices-centre) @ tangent).equations
    inner_faces = np.array([face @ normal > np.max(abs(face @ tangent)) for face in hull[:, :3]])
    return dict(body=body, geom=geom, centre=centre, normal=normal,
                tangent=tangent, footprint=footprint, planes=hull, front_plane=hull[hit],
                normals=np.ascontiguousarray(hull[:, :3]),
                inner_faces=inner_faces)


def _interior_distance(pad, local):
    """Signed distance from the projected point to the native pad boundary."""
    uv = (local-pad['centre']) @ pad['tangent']
    boundary = pad['footprint'][:, :2] @ uv+pad['footprint'][:, 2]
    return float(-boundary.max())


class FingerPads:
    """Native proximal/distal inner faces; never count a side/back as support."""

    def __init__(self, scene, opening, closing):
        cached = getattr(scene, '_finger_pad_geometry', None)
        if cached is not None:
            self.pads, self.surfaces = cached
            return
        self.pads, self.surfaces = [], {}
        for number, (finger, distal, index) in enumerate((('thumb', 2, 2), ('index', 1, 4), ('middle', 1, 6))):
            for link, joint in ((distal, index), (distal-1, index-1)):
                pad = native_inner_surface(scene, finger, link, joint, opening, closing)
                pad['finger'] = number
                self.surfaces[pad['geom']] = pad
                if link == distal:
                    self.pads.append(pad)
        scene._finger_pad_geometry = self.pads, self.surfaces

    def world(self, data, finger, geom=None):
        """Return the central inner-face point and outward normal for a phalanx."""
        pad = self.surfaces.get(geom, self.pads[finger])
        rotation = data.xmat[pad['body']].reshape(3, 3)
        return rotation @ pad['centre']+data.xpos[pad['body']], rotation @ pad['normal']

    def measure(self, data, finger, point, geom, inward, spatial=0.):
        """Check the actual contacting phalanx's inner face and projected boundary."""
        pad = self.surfaces.get(geom, self.pads[finger])
        _, normal = self.world(data, finger, geom)
        angle = float(np.arccos(np.clip(normal @ inward, -1., 1.)))
        local = (point-data.xpos[pad['body']]) @ data.xmat[pad['body']].reshape(3, 3)
        faces = pad['normals'] @ local+pad['planes'][:, 3]
        front = pad['front_plane'][:3] @ local+pad['front_plane'][3]
        return dict(angle=angle, interior_metres=_interior_distance(pad, local),
                    front_surface=geom in self.surfaces and pad['finger'] == finger
                    and front >= faces.max()-spatial)

    def support_contacts(self, data, contacts, spatial, *, loaded_only=True):
        """Keep aligned inner-face loads; incidental contacts cannot certify support."""
        result = []
        by_geom = {}
        for contact in contacts:
            by_geom.setdefault(contact['geom'], []).append(contact)
        for geom, pad in self.surfaces.items():
            candidates = by_geom.get(geom)
            if not candidates:
                continue
            group = []
            rotation = data.xmat[pad['body']].reshape(3, 3)
            normal = rotation @ pad['normal']
            for contact in candidates:
                if contact['finger'] != pad['finger']:
                    continue
                if loaded_only and contact['normal_force'] <= 0.:
                    continue
                # Reject back-facing normals before projecting the full mesh hull.
                if not (normal @ contact['frame'][0] > 0.):
                    continue
                group.append(contact)
            if not group:
                continue
            local = np.array([(c['point']-data.xpos[pad['body']]) @ rotation for c in group])
            # Broadcast individual matrix-vector products, preserving their
            # arithmetic while moving the repeated hull projections into NumPy.
            faces = (pad['normals'] @ local[..., None])[..., 0]+pad['planes'][:, 3]
            inner = pad['inner_faces'][np.argmax(faces, axis=1)]
            group = [contact for contact, accepted in zip(group, inner) if accepted]
            if not group:
                continue
            total = sum(c['normal_force'] for c in group)
            centre = (sum(c['normal_force']*c['point'] for c in group)/total
                      if total > 0. else np.mean([c['point'] for c in group], axis=0))
            # Only the patch boundary is needed here; angle and full-hull
            # measurements are for grasp diagnostics, not this support test.
            local = (centre-data.xpos[pad['body']]) @ rotation
            if _interior_distance(pad, local) >= spatial:
                result.extend(group)
        return result

    def contacts_valid(self, data, contacts, spatial, *, loaded_only=True):
        """Require a valid inner face on each of the three fingers."""
        support = self.support_contacts(data, contacts, spatial, loaded_only=loaded_only)
        return {c['finger'] for c in support} == {0, 1, 2}


def opening_posture(probe, q, settings):
    """Open along native finger motions that preserve the inner-face orientation.

    A Cartesian pregrasp and a joint closing target must agree (SpringGrasp,
    RSS 2024). Here native joint Jacobians replace Cartesian finger control;
    native bounds and collision geometry determine the available opening.
    https://www.roboticsproceedings.org/rss20/p042.pdf
    """
    scene, model, data = probe.scene, probe.model, probe.data
    lower, upper = native_position_bounds(model, HAND_NAMES)
    touch = q[scene.hand_q].copy()
    opening = touch.copy()
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for finger, (_, joints, geoms) in enumerate(probe.fingers):
        data.qpos[:] = q
        _update_contact_geometry(model, data)
        point, normal = probe.pads.world(data, finger)
        mujoco.mj_jac(model, data, jacp, jacr, point, probe.pads.pads[finger]['body'])
        dofs = scene.joint_v[7:][joints]
        derivative = np.cross(jacr[:, dofs].T, normal).T
        null = np.eye(len(dofs))-np.linalg.pinv(derivative) @ derivative
        away = -normal @ jacp[:, dofs]
        direction = null @ away
        norm = np.linalg.norm(direction)
        if norm <= np.finfo(float).eps:
            return None
        direction /= norm

        def extent(vector):
            room = np.where(vector > 0., upper[joints]-touch[joints], lower[joints]-touch[joints])
            return float(np.min(np.divide(room, vector, out=np.full(len(vector), np.inf), where=vector != 0.)))

        best, chosen = 0., None
        for fraction in np.linspace(0., extent(direction), probe.samples)[1:]:
            data.qpos[scene.hand_q[joints]] = touch[joints]+fraction*direction
            _update_contact_geometry(model, data)
            _, current_normal = probe.pads.world(data, finger)
            angle = np.arccos(np.clip(normal @ current_normal, -1., 1.))
            distance = probe.nearest(geoms)[0]
            if chosen is not None and distance <= 0.:
                break  # Never select a later opening after passing through the object.
            if angle <= settings['orientation_tolerance'] and distance > best and probe.unwanted_penetration(allow_carton=True) <= 0.:
                best, chosen = distance, data.qpos[scene.hand_q[joints]].copy()
        if chosen is None:
            return None
        opening[joints] = chosen
    return np.clip(opening, lower, upper)


def fit_opposed_pads(scene, width, initials, settings):
    """Fit native pad normals and aperture before choosing the wrist placement."""
    from .grasp import native_hand_targets, hand_vertices, clearance_vertices
    evaluations = max(1, ceil(settings['iterations']*
                             refinement_multiplier(settings.get('refinement_level', 4))))
    pads = FingerPads(scene, *native_hand_targets(scene))
    data = mujoco.MjData(scene.model)
    data.qpos[:] = scene.data.qpos
    lower, upper = native_position_bounds(scene.model, HAND_NAMES)
    spatial, angular = settings['position_tolerance'], settings['orientation_tolerance']
    last_hand, last_local = None, None

    def local(hand):
        nonlocal last_hand, last_local
        if last_hand is not None and np.array_equal(last_hand, hand):
            return last_local
        data.qpos[scene.hand_q] = hand
        mujoco.mj_kinematics(scene.model, data)
        rotation = data.site_xmat[scene.grasp_site].reshape(3, 3)
        origin = data.site_xpos[scene.grasp_site]
        pairs = [pads.world(data, finger) for finger in range(3)]
        last_hand = hand.copy()
        last_local = (np.array([(point-origin) @ rotation for point, _ in pairs]),
                      np.array([rotation.T @ normal for _, normal in pairs]))
        return last_local

    def residual(hand):
        points, normals = local(hand)
        separation = points[1]-points[2]
        separation /= np.linalg.norm(separation)
        tangent = np.cross(separation, normals[1])
        tangent /= max(np.linalg.norm(tangent), np.finfo(float).eps)
        return np.r_[(normals[0]+normals[1])/angular, (normals[1]-normals[2])/angular,
            ((points[0]-points[1:]) @ normals[1]-width)/spatial,
            ((points[0]-(points[1]+points[2])/2) @ tangent)/spatial]

    fitted = []
    # Retain distinct native-boundary solutions. Full-hand collision checks,
    # not a wrist-distance proxy, select among these postures later.
    for seed in initials:
        fit = least_squares(residual, np.clip(seed, lower, upper), bounds=(lower, upper),
            ftol=settings['solver_recovery']['ftol'], xtol=settings['solver_recovery']['ftol'],
            gtol=settings['solver_recovery']['ftol'], max_nfev=evaluations)
        if np.max(abs(residual(fit.x))) > 1.:
            continue
        if any(np.linalg.norm(fit.x-hand) <= angular for hand, *_ in fitted):
            continue
        points, normals = local(fit.x)
        normal = normals[1]/np.linalg.norm(normals[1])
        separation = points[1]-points[2]
        separation -= normal*(separation @ normal)
        separation /= np.linalg.norm(separation)
        frame = np.column_stack([normal, np.cross(separation, normal), separation])
        centre = (points[0]+(points[1]+points[2])/2)/2
        envelope = clearance_vertices(np.vstack(list(hand_vertices(
            scene.model, data, scene.grasp_site, include_primitives=True).values())))
        fitted.append((fit.x.copy(), centre, frame, envelope))
    return fitted


def _update_contact_geometry(model, data):
    """Update poses and contacts for scratch grasp fitting."""
    if model.nflex:
        mujoco.mj_fwdPosition(model, data)
    else:
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)


def refinement_multiplier(level):
    """Scale refinement effort independently of grasp criteria and arm IK."""
    if type(level) is not int or not 1 <= level <= 5:
        raise ValueError('grasp.refinement_level must be an integer from 1 to 5')
    return (.25, .5, .75, 1., 2.)[level-1]


def refine_pad_pose(probe, q, quality, opening, closing, settings):
    """Fit native joints to existing contact points/normals, with full collision checks.

    This refines a sampled grasp, not an object-specific pose. Numerical position
    and orientation resolutions reuse IK settings; native joint limits bound it.
    The ordinary contact probe must still accept the resulting closure.
    """
    multiplier = refinement_multiplier(settings.get('refinement_level', 4))
    evaluations = max(1, ceil(settings['iterations']*multiplier))
    recovery = {**settings['solver_recovery'],
                'maxiter': max(1, ceil(settings['solver_recovery']['maxiter']*multiplier))}
    scene, model, data = probe.scene, probe.model, probe.data
    pose = scene.pose('carton')
    points = np.asarray(quality['contact_points']) @ pose[:3, :3].T+pose[:3, 3]
    normals = -np.asarray(quality['contact_normals']) @ pose[:3, :3].T
    fractions = np.asarray(quality['contact_fractions'], dtype=float)
    touch = np.asarray(quality.get('touch_target', opening+np.where(np.isfinite(fractions), fractions, 1.)*(closing-opening)), dtype=float)
    data.qpos[:] = q
    data.qpos[scene.hand_q] = touch
    initial = data.qpos[scene.joint_q].copy()
    lower, upper = native_position_bounds(model, ARM_NAMES+HAND_NAMES)
    spatial, angular = settings['position_tolerance'], settings['orientation_tolerance']
    moving = sorted(probe.moving)
    moving_index = np.full(model.ngeom, -1, dtype=np.int64)
    moving_index[moving] = np.arange(len(moving))
    joint_indices = scene.joint_q.astype(np.int64, copy=False)
    pads = [(p['body'], p['centre'], p['normal']) for p in probe.pads.pads]
    pad_bodies = np.array([p[0] for p in pads])
    pad_centres = np.array([p[1] for p in pads])
    pad_normals = np.array([p[2] for p in pads])
    posture_weight = np.sqrt(settings['posture_cost'])
    last_joints, contact_clearance = None, None

    def update(joints):
        nonlocal last_joints, contact_clearance
        if last_joints is None or not np.array_equal(last_joints, joints):
            data.qpos[scene.joint_q] = joints
            _update_contact_geometry(model, data)
            last_joints = joints.copy()
            # Both optimizers share the per-geometry minimum at this joint vector.
            contact_clearance = np.zeros(len(moving))
            contacts = data.contact
            penetrating = contacts.dist < 0.
            geoms = contacts.geom[penetrating].ravel()
            indices = moving_index[geoms]
            distances = np.repeat(contacts.dist[penetrating], 2)
            selected = (indices >= 0) & (geoms >= 0)
            np.minimum.at(contact_clearance, indices[selected], distances[selected])
            contact_clearance /= spatial

    def residual(joints):
        update(joints)
        # Return a fresh array: SciPy retains earlier residuals while estimating
        # derivatives. Keep the original arithmetic and seven-row finger order.
        result = np.empty(21 + len(moving) + len(initial))
        rotations = data.xmat[pad_bodies].reshape(3, 3, 3)
        positions = (rotations @ pad_centres[..., None])[..., 0] + data.xpos[pad_bodies]
        directions = (rotations @ pad_normals[..., None])[..., 0]
        offsets = positions-points
        rows = result[:21].reshape(3, 7)
        rows[:, 0] = (offsets[:, None, :] @ normals[..., None])[:, 0, 0]/spatial
        rows[:, 1:4] = (directions-normals)/angular
        rows[:, 4:7] = posture_weight*offsets/spatial
        result[21:21+len(moving)] = -contact_clearance
        result[21+len(moving):] = posture_weight*(joints-initial)
        return result

    last_derivative_joints, last_derivative = None, None

    def jacobian(joints):
        """Share pad/contact derivatives between objective and constraints."""
        nonlocal last_derivative_joints, last_derivative
        if last_derivative_joints is not None and np.array_equal(joints, last_derivative_joints):
            return last_derivative
        update(joints)
        result = np.zeros((21 + len(moving) + len(initial), len(initial)))
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        for finger, (body, centre, pad_normal) in enumerate(pads):
            rotation = data.xmat[body].reshape(3, 3)
            point = rotation @ centre + data.xpos[body]
            normal = rotation @ pad_normal
            mujoco.mj_jac(model, data, jp, jr, point, body)
            position = jp[:, scene.joint_v]
            direction = np.cross(jr[:, scene.joint_v].T, normal).T
            offset = 7*finger
            result[offset] = normals[finger] @ position/spatial
            result[offset+1:offset+4] = direction/angular
            result[offset+4:offset+7] = posture_weight*position/spatial
        # Contact manifolds can switch while a joint moves. Preserve numerical
        # differentiation for those rows; pad and posture rows use exact geometry.
        baseline = contact_clearance.copy()
        steps = np.sqrt(np.finfo(float).eps)*np.maximum(1., np.abs(joints))
        steps = np.where(joints+steps > upper, -steps, steps)
        rows = result[21:21+len(moving)]
        if not contact_derivatives(model, data, joint_indices, joints, steps,
                                   moving_index, baseline, spatial, rows):
            for joint, step in enumerate(steps):
                shifted = joints.copy()
                shifted[joint] += step
                update(shifted)
                rows[:, joint] = -(contact_clearance-baseline)/step
            update(joints)
        result[21+len(moving):] = posture_weight*np.eye(len(initial))
        last_derivative_joints, last_derivative = joints.copy(), result
        return result

    fit = least_squares(residual, np.clip(initial, lower, upper), bounds=(lower, upper),
        jac=jacobian,
        ftol=settings['solver_recovery']['ftol'], xtol=settings['solver_recovery']['ftol'],
        gtol=settings['solver_recovery']['ftol'], max_nfev=evaluations)
    residual(fit.x)
    def nonpenetration(joints):
        update(joints)
        return contact_clearance.copy()

    # SLSQP finite-differences its objective and constraints at the same joint
    # vectors. Share those exact evaluations within this one fit; never reuse
    # geometry from another scene or approximate a neighbouring joint vector.
    from functools import lru_cache

    @lru_cache(maxsize=2*len(initial)+1)
    def evaluation(key):
        joints = np.frombuffer(key, dtype=initial.dtype)
        return residual(joints), nonpenetration(joints)

    def objective(joints):
        values, _ = evaluation(joints.tobytes())
        return .5*np.sum(values**2)

    def clearance(joints):
        return evaluation(joints.tobytes())[1]

    def gradient(joints):
        values, _ = evaluation(joints.tobytes())
        return jacobian(joints).T @ values

    def clearance_jacobian(joints):
        return -jacobian(joints)[21:21+len(moving)]

    # Collision is a feasibility condition, not a reward traded against normal
    # alignment. Correct small or deep overlaps before constructing a closure.
    recovered = minimize(objective, fit.x,
        jac=gradient, method='SLSQP', bounds=list(zip(lower, upper)),
        constraints=[dict(type='ineq', fun=clearance, jac=clearance_jacobian)], options=recovery)
    chosen = recovered.x if recovered.success and np.min(nonpenetration(recovered.x)) >= -settings['solver_recovery']['ftol'] else fit.x
    residual(chosen)
    refined = data.qpos.copy()
    preshape = opening_posture(probe, refined, settings)
    from .grasp import native_hand_targets
    pressure = native_hand_targets(scene)[1]
    pressure[0] = refined[scene.hand_q[0]]
    approach = (opening if preshape is None else preshape).copy()
    approach[0] = pressure[0]  # Abduction is fitted once; it is not a closing hinge.
    return refined, approach, pressure
