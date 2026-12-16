"""ORION RGB geometry grasp heuristic, adapted to the native articulated G1 hand."""

from hashlib import sha256
from itertools import chain, islice, permutations, product
from math import pi

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from environment.model import ARM_NAMES, HAND_NAMES, native_position_bounds
from .ik import InverseKinematics, planning_settings
from .grasp_contacts import GraspContacts
from .grasp_order import ContactOrder, uniform_order
from .finger_pads import refine_pad_pose, fit_opposed_pads


MAX_APPROACHES = 4


def pad_contacts_valid(quality, settings):
    """Inner faces must be flush and inside the pad at existing IK resolution."""
    return len(quality['pad_contacts']) == 3 and all(p is not None and p['front_surface']
               and p['angle'] <= settings['orientation_tolerance']
               and p['interior_metres'] >= settings['position_tolerance']
               for p in quality['pad_contacts'])

def cube_rotations():
    """The 24 proper axis assignments of a cuboid; no preferred task yaw."""
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            rotation = np.eye(3)[:, order] @ np.diag(signs)
            if np.linalg.det(rotation) > 0:
                yield rotation


def hand_collision_meshes(scene):
    """Local vertices of each native hand collision shape, in model order."""
    model = scene.model
    meshes = []
    for geom in sorted(scene.hand_geoms):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        kind = model.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            offset, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[offset:offset + count]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.array(list(product((-1, 1), repeat=3))) * model.geom_size[geom]
        else:
            raise ValueError(f"Unsupported native hand collision shape: {scene.geom_names[geom]}")
        meshes.append((geom, scene.geom_names[geom], local))
    if not meshes:
        raise ValueError("Native hand collision meshes are unavailable")
    return meshes


def hand_vertices(data, site, meshes):
    """Transform the specified collision vertices into the current tool frame."""
    result = {}
    origin, rotation = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
    for geom, name, local in meshes:
        world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        result[name] = (world - origin) @ rotation
    return result


def opposing_points(vertices):
    """Find support points on the opposing distal collision surfaces."""
    thumb = np.vstack([v for name, v in vertices.items() if "thumb_2_link" in name])
    fingers = np.vstack([v for name, v in vertices.items() if "index_1_link" in name or "middle_1_link" in name])
    axis = fingers.mean(axis=0) - thumb.mean(axis=0)
    axis /= np.linalg.norm(axis)
    thumb_point = thumb[np.argmax(thumb @ axis)]
    finger_point = fingers[np.argmin(fingers @ axis)]
    return thumb_point, finger_point, axis


def opposition_frame(vertices):
    """Locate facing support planes of thumb and index/middle distal meshes."""
    thumb_point, finger_point, axis = opposing_points(vertices)
    centre = (thumb_point + finger_point) / 2
    palm = np.vstack([v for name, v in vertices.items() if "palm" in name]).mean(axis=0)
    forward = centre - palm
    forward -= axis * (forward @ axis)
    forward /= np.linalg.norm(forward)
    return centre, np.column_stack([axis, np.cross(forward, axis), forward]), float((finger_point - thumb_point) @ axis)


def open_hand_aperture(scene):
    """Prepare an open-hand width query for the startup size screen."""
    data = mujoco.MjData(scene.model)
    data.qpos[:] = scene.data.qpos
    data.qpos[scene.hand_q] = native_hand_targets(scene)[0]
    tips = [mesh for mesh in hand_collision_meshes(scene)
            if any(link in mesh[1] for link in ("thumb_2_link", "index_1_link", "middle_1_link"))]

    def width(abduction):
        data.qpos[scene.hand_q[0]] = abduction
        mujoco.mj_kinematics(scene.model, data)
        thumb, fingers, axis = opposing_points(hand_vertices(data, scene.grasp_site, tips))
        return float((fingers - thumb) @ axis)

    return width


def native_hand_targets(scene):
    """Map open/close to native ranges, not tuned grasp angles.
    ORION supplies binary grip status; a multi-finger G1 needs this anatomical
    mapping. The posture search replaces the initial thumb-abduction value with
    samples from its native range; flexion endpoints still supply gripping force.
    """
    ranges = np.array([scene.model.joint(name).range for name in HAND_NAMES])
    opening = np.clip(np.zeros(len(HAND_NAMES)), ranges[:, 0], ranges[:, 1])
    closing = opening.copy()
    opening[0] = closing[0] = scene.home[HAND_NAMES[0]]
    opening[1] = ranges[1, 1]
    closing[1:3] = ranges[1:3, 0]
    closing[3:] = ranges[3:, 1]
    return opening, closing


def sample_hand_geometry(scene, settings, abduction):
    """Sample complete collision geometry for a native-range thumb posture."""
    data = mujoco.MjData(scene.model)
    data.qpos[:] = scene.data.qpos
    opening, closing = native_hand_targets(scene)
    opening[0] = closing[0] = abduction
    meshes = hand_collision_meshes(scene)
    shapes = []
    for fraction in np.linspace(0., 1., settings["closure_samples"]):
        data.qpos[scene.hand_q] = opening + fraction * (closing - opening)
        mujoco.mj_kinematics(scene.model, data)
        vertices = hand_vertices(data, scene.grasp_site, meshes)
        centre, rotation, span = opposition_frame(vertices)
        shapes.append((fraction, centre, rotation, span, np.vstack(list(vertices.values()))))
    return shapes, opening, closing


def clearance_vertices(vertices):
    """Keep directional extrema only; never use this subset for grasp-centre means.

    A convex hull preserves min/max projections under rigid transforms. This
    subset accelerates clearance bounds, not collision or contact geometry.
    """
    return vertices[ConvexHull(vertices).vertices]


_hand_hulls = {}


def hand_envelopes(shapes, settings):
    """Cache the open and swept clearance hulls for each sampled thumb angle."""
    if len(_hand_hulls) > 2 * settings['thumb_samples']:
        _hand_hulls.clear()

    def envelope(vertices):
        key = vertices.shape, vertices.dtype.str, sha256(vertices).digest()
        if key not in _hand_hulls:
            _hand_hulls[key] = clearance_vertices(vertices)
        return _hand_hulls[key]

    return envelope(np.vstack([shape[4] for shape in shapes])), envelope(shapes[0][4])


def cuboid_grasp_candidates(scene, shapes, settings):
    """ORION Appendix A.2 uses mesh geometry. Here measured cuboid faces and
    native hand meshes determine opposition, orientation and reaching clearance.
    """
    object_pose = scene.pose("object")
    sweep, open_hand = hand_envelopes(shapes, settings)
    half = np.asarray(scene.parameters["object_size"]) / 2
    angles = np.linspace(-np.pi / 2, np.pi / 2, settings["roll_samples"] + 2)[1:-1]
    for assignment in cube_rotations():
        if (-object_pose[:3, :3] @ assignment[:, 2])[2] <= 0:
            continue
        width = float(np.abs(assignment[:, 0]) @ (2 * half))
        fitting = [shape for shape in shapes if shape[3] <= width]
        if shapes[0][3] < width or not fitting:
            continue
        _, centre, pinch, _, _ = fitting[0]
        for angle in angles:
            candidate = candidate_pose(scene, assignment, angle, centre, pinch, width,
                                       sweep=sweep, open_hand=open_hand)
            if candidate is not None:
                yield dict(candidate, pinch_frame=pinch)


def candidate_pose(scene, assignment, angle, centre, pinch, width, location=None, *, sweep, open_hand):
    """Shared native opening sweep and table/rim clearance for both grasp methods."""
    object_pose = scene.pose("object")
    pose = np.eye(4)
    pose[:3, :3] = object_pose[:3, :3] @ assignment @ Rotation.from_rotvec([angle, 0., 0.]).as_matrix() @ pinch.T
    contact_centre = object_pose[:3, 3].copy()
    if location is not None:
        contact_centre += object_pose[:3, :3] @ location
    pose[:3, 3] = contact_centre - pose[:3, :3] @ centre
    # The clearance-only hull retains the original directional extrema.
    height = sweep @ pose[2, :3] + pose[2, 3]
    shift = max(0., scene.parameters["table_height"] - float(height.min()))
    if scene.geometry.kind == "ball":
        object_top = object_pose[2, 3] + scene.geometry.dimensions["radius"]
    else:
        object_top = np.max(scene.geometry.vertices @ object_pose[2, :3] + object_pose[2, 3])
    if shift > object_top - contact_centre[2]:
        return None
    pose[2, 3] += shift
    hand = open_hand @ pose[:3, :3].T + pose[:3, 3]
    lower, upper = hand.min(axis=0), hand.max(axis=0)
    clearance = max(0., object_top - lower[2])
    for geom in scene.obstacle_geoms:
        if scene.geom_names[geom] == "table":
            continue
        position, extent = scene.data.geom_xpos[geom], scene.model.geom_size[geom]
        if np.all(upper[:2] >= position[:2] - extent[:2]) and np.all(lower[:2] <= position[:2] + extent[:2]):
            clearance = max(clearance, position[2] + extent[2] - lower[2])
    pregrasp = pose.copy()
    pregrasp[2, 3] += clearance
    return {"pose": pose, "pregrasp": pregrasp, "width": width, "pinch_centre": centre}


def surface_face(scene, point, normal, settings):
    """Recover the finite collision face containing a sampled surface point."""
    for part in scene.geometry.parts:
        planes = part.planes
        if np.max(planes[:, :3] @ point+planes[:, 3]) > settings['position_tolerance']:
            continue
        for plane in planes:
            if (np.linalg.norm(plane[:3]-normal) <= settings['orientation_tolerance']
                    and abs(plane[:3] @ point+plane[3]) <= settings['position_tolerance']):
                return part.vertices[np.abs(part.vertices @ plane[:3]+plane[3]) <= settings['position_tolerance']]
    raise ValueError('Sampled contact face is absent from the collision geometry')


def opposed_pad_candidates(scene, fitted, faces, normals, width, angles):
    """Place native pad fits against finite faces, with no object-category poses."""
    inward = -normals[1]
    tangent = faces[1]-faces[1].mean(0)
    tangent -= (tangent @ inward)[:, None]*inward
    separation = np.linalg.svd(tangent, full_matrices=False)[2][0]
    up = scene.pose('object')[:3, :3].T @ np.array([0., 0., 1.])
    if separation @ up < 0.:
        separation = -separation
    assignment = np.column_stack([inward, np.cross(separation, inward), separation])
    location = (faces[0].mean(0)+faces[1].mean(0))/2
    planes = [np.r_[normal, -normal @ face.mean(0)]
              for normal, face in ((normals[0], faces[0]), (normals[1], faces[1]), (normals[1], faces[1]))]
    for touch, centre, pinch, envelope in fitted:
        for angle in angles:
            candidate = candidate_pose(scene, assignment, angle, centre, pinch, width,
                location, sweep=envelope, open_hand=envelope)
            if candidate is not None:
                yield {**candidate, 'touch_hand': touch, 'pad_planes': planes}


def prepare_surface(scene, count, orientation_tolerance):
    """Prepare object-only samples/pair geometry once for all thumb postures."""
    points, normals = scene.geometry.sample_surface(count)
    i, j = np.triu_indices(len(points), 1)
    delta = points[j]-points[i]
    widths = np.linalg.norm(delta, axis=1)
    directions = delta/np.maximum(widths[:, None], np.finfo(float).eps)
    opposition = np.minimum(-np.einsum('ij,ij->i', normals[i], directions),
                            np.einsum('ij,ij->i', normals[j], directions))
    eligible = np.flatnonzero(opposition > 0.)
    ranked = eligible[np.argsort(-opposition[eligible], kind='stable')]
    parallel = np.linalg.norm(normals[i]+normals[j], axis=1) <= orientation_tolerance
    return points, normals, i, j, widths, directions, ranked, parallel


def surface_grasp_candidates(scene, shapes, settings, ik_settings, surface, faces):
    """ORION-style surface proposals with deferred native pad fitting.

    Existing geometric proposals and fitted-pad proposals share the same native
    feasibility tests. Neither proposal family assigns a pose by object category.
    """
    sweep, open_hand = hand_envelopes(shapes, settings)
    points, normals, i, j, widths, directions, ranked, parallel = surface
    native = (widths <= shapes[0][3]) & (widths >= min(shape[3] for shape in shapes))
    count = settings['candidate_count']
    order = dict.fromkeys([*ranked[native[ranked]][:count], *ranked[parallel[ranked]][:count]])
    angles = np.linspace(-np.pi/2, np.pi/2, settings['roll_samples']+2)[1:-1]
    down = scene.pose('object')[:3, :3].T @ np.array([0., 0., -1.])
    for k in order:
        x = directions[k]
        z = down-x*(down @ x)
        if np.linalg.norm(z) < np.finfo(float).eps:
            continue
        z /= np.linalg.norm(z)
        assignment = np.column_stack([x, np.cross(z, x), z])
        _, centre, pinch, _, _ = next((shape for shape in shapes if shape[3] <= widths[k]), shapes[-1])
        if native[k]:
            for angle in angles:
                candidate = candidate_pose(scene, assignment, angle, centre, pinch, float(widths[k]),
                    (points[i[k]]+points[j[k]])/2, sweep=sweep, open_hand=open_hand)
                if candidate is not None:
                    yield dict(candidate, pinch_frame=pinch)
        if parallel[k] and scene.geometry.kind != 'ball':
            candidate = candidate_pose(scene, assignment, 0., centre, pinch, float(widths[k]),
                (points[i[k]]+points[j[k]])/2, sweep=sweep, open_hand=open_hand)
            if candidate is not None:
                for index in (i[k], j[k]):
                    if index not in faces:
                        faces[index] = surface_face(scene, points[index], normals[index], ik_settings)
                yield {**candidate, 'pad_fit': (float((points[i[k]]-points[j[k]]) @ normals[i[k]]),
                    [faces[i[k]], faces[j[k]]],
                    normals[[i[k], j[k]]], shapes)}



def grasp_score(quality):
    """Compare low-level finger fits before checking pad support and reachability."""
    pads = quality['pad_contacts']
    angles = [p['angle'] if p is not None and p['front_surface'] else np.pi for p in pads]
    edge = sum(p is not None and p['interior_metres'] < 0. for p in pads)
    return quality['missing_contacts'], max(angles), edge, quality['underside_contacts'], -quality['opposition']


def clear_closure(quality):
    """Check that both opening and closing clear obstacles."""
    return quality['opening_penetration_m'] <= 0. and quality['obstacle_penetration_m'] <= 0.


def synchronize_grasp(scene, candidate, probe):
    """Store the FK pose and closure endpoints actually used by the contact probe."""
    quality = candidate['contact_quality']
    result = dict(candidate)
    q = result['joints'].copy()
    q[scene.hand_q] = quality['touch_target']
    probe.data.qpos[:] = q
    mujoco.mj_kinematics(scene.model, probe.data)
    pose = np.eye(4)
    pose[:3, :3] = probe.data.site_xmat[scene.grasp_site].reshape(3, 3)
    pose[:3, 3] = probe.data.site_xpos[scene.grasp_site]
    approach = pose.copy()
    approach[:3, 3] += result['pregrasp'][:3, 3]-result['pose'][:3, 3]
    result.update(pose=pose, pregrasp=approach, joints=q)
    return result


def align_grasp(scene, candidate, contacts, settings):
    candidate = synchronize_grasp(scene, candidate, contacts)
    quality = candidate['contact_quality']
    if pad_contacts_valid(quality, settings) or (quality['missing_contacts'] and 'pad_targets' not in candidate):
        return candidate
    fitted = _align_grasp(scene, candidate, contacts, settings)
    return None if fitted is None else synchronize_grasp(scene, fitted, contacts)


def _align_grasp(scene, candidate, contacts, settings):
    """Try native pad refinement; retain a feasible original if refinement is worse.

    ORION does not specify articulated finger fitting. Here its geometry proposal
    is refined toward three flush inner pads, without requiring perfection to act.
    """
    original = candidate
    quality = candidate['contact_quality']
    try:
        q, opening, closing = refine_pad_pose(contacts, candidate['joints'].copy(),
            candidate.get('pad_targets', quality), candidate['opening'],
            candidate.get('touch_hand', candidate['closing']), settings)
        quality = contacts.evaluate(q, opening, closing, q[scene.hand_q].copy())
        if not clear_closure(quality):
            return original if original['contact_quality']['opening_penetration_m'] <= 0. else None
        if clear_closure(original['contact_quality']) and grasp_score(quality) >= grasp_score(original['contact_quality']):
            return original
        return {**candidate, 'joints': q.copy(),
                'opening': opening, 'closing': closing, 'contact_quality': quality}
    except (ValueError, RuntimeError):
        return original if original['contact_quality']['opening_penetration_m'] <= 0. else None


def materialize_candidate(scene, candidate, config, fits):
    """Solve a native hand fit only for shortlisted face separations, once each."""
    if 'pad_fit' not in candidate:
        candidate.pop('pinch_frame', None)
        yield candidate
        return
    width, faces, normals, shapes = candidate['pad_fit']
    key = round(width, 12)
    if key not in fits:
        opening, closing = native_hand_targets(scene)
        initials = [opening+shape[0]*(closing-opening) for shape in shapes]
        settings = planning_settings(config)
        fits[key] = fit_opposed_pads(scene, width, initials, settings)
    angles = np.linspace(-np.pi/2, np.pi/2, config['grasp']['roll_samples']+2)[1:-1]
    for fitted in opposed_pad_candidates(scene, fits[key], faces, normals, width, angles):
        yield {**candidate, **fitted}


def sample_grasp_candidates(scene, config):
    """Search wrist geometry and thumb posture together, without a learned hand model."""
    settings = config['grasp']
    object_from_world = np.linalg.inv(scene.pose('object'))
    surface = None
    faces = {}
    if settings['method'] == 'surface':
        # Object-only proposals are identical for every sampled thumb posture.
        surface = prepare_surface(scene, settings['surface_points'], config['ik']['orientation_tolerance'])
    bounds = scene.model.joint(HAND_NAMES[0]).range
    for abduction in np.linspace(*bounds, settings["thumb_samples"]):
        shapes, opening, closing = sample_hand_geometry(scene, settings, abduction)
        candidates = (cuboid_grasp_candidates(scene, shapes, settings) if settings['method'] == 'cuboid'
                      else surface_grasp_candidates(scene, shapes, settings, config['ik'], surface, faces))
        for candidate in candidates:
            local = object_from_world @ candidate['pose']
            centre = local[:3, 3] + local[:3, :3] @ candidate.pop('pinch_centre')
            yield {**candidate, 'nominal_contact_centre': centre,
                   'opening': opening, 'closing': closing, 'withdrawal_delay_fraction': 0.}


def planar_width_is_uniform(scene, tolerance):
    """Detect whether rotating a horizontal pinch changes the required opening."""
    points = np.asarray(scene.geometry.vertices)[:, :2]
    angles = np.linspace(0.0, pi, 32, endpoint=False)
    widths = np.ptp(points @ np.stack((np.cos(angles), np.sin(angles))), axis=0)
    # Width uses two contact surfaces, each with the native position tolerance.
    return bool(np.ptp(widths) <= 2.0 * tolerance)


class GraspFits:
    """Fit wrist poses in batches, sharing hand and arm solutions across the search."""

    def __init__(self, scene, config, refinement):
        self.scene, self.config = scene, config
        self.refinement = refinement
        self.uniform = planar_width_is_uniform(scene, config['ik']['position_tolerance'])
        self.aligned = []
        self.anchors = []
        self.found_contact = False
        self.repaired = None
        self.tried_regions = set()
        self.examined = 0
        self.hand_fits = {}
        self.pose_fits = {}
        self.processed = set()
        raw = list(sample_grasp_candidates(scene, config))
        if self.uniform:
            self.reserve = uniform_order(scene, raw)
        else:
            self.reserve = ContactOrder(refinement.support, config['grasp']).order(raw)
        self.limit = config['grasp']['candidate_count']
        self.shortlist = islice(self.reserve, self.limit)
        self.extended = islice(self.reserve, max(0, 3 * len(raw) // 4 - self.limit))

    def score(self, grasp):
        quality = grasp['contact_quality']
        score = grasp_score(quality)
        if self.uniform:
            return score
        inset = min(
            (p['interior_metres'] if p and p['front_surface'] else -np.inf for p in quality['pad_contacts']),
            default=-np.inf,
        )
        return score[0], int(inset < self.config['ik']['position_tolerance']), -inset, *score[1:]

    def _remaining(self, ranked):
        """Keep all iterators on one pool so later batches continue where the last stopped."""
        yield from self.shortlist
        if any(c['constraints_satisfied'] for c in ranked):
            return
        if self.extended is not None:
            # With no supported pinch, try to repair a nearby fit before using the last quarter.
            if not self.found_contact:
                yield from self.extended
            self.extended = None
            if not self.found_contact and self.anchors:
                self.repaired = self.refinement.repair(self.anchors)
                if self.repaired is not None:
                    self.shortlist, self.reserve = self.reserve, iter(())
                    return
        yield from self.reserve

    def _extra_contact(self):
        """Try one new three-pad location using only unspent shortlist slots."""
        deferred = []
        for item in self.shortlist:
            if item.get('seats') == 3 and item['region'] not in self.tried_regions:
                self.shortlist = chain(deferred, self.shortlist)
                yield item
                return
            deferred.append(item)
            if item.get('seats') != 3:
                break
        self.shortlist = chain(deferred, self.shortlist)

    def propose(self, ranked, extra):
        self.found_contact = False
        items = self._extra_contact() if extra else self._remaining(ranked)
        for item in items:
            self.tried_regions.add(item.get('region'))
            self.examined += 1
            yield item
            if self.found_contact and self.examined >= self.limit:
                return

    def batch(self, *, extra=False):
        scene, config = self.scene, self.config
        settings = config['ik']
        refinement_settings = planning_settings(config)
        solver = InverseKinematics(scene, refinement_settings)
        contacts = GraspContacts.from_config(scene, config)
        ranked = []
        approximate = []
        size = config['grasp']['wrist_samples']

        def full():
            return len(ranked) >= size and any(c['constraints_satisfied'] for c in ranked)

        for proposal in self.propose(ranked, extra):
            for candidate in materialize_candidate(scene, proposal, config, self.hand_fits):
                signature = tuple(
                    np.asarray(candidate[k]).tobytes() for k in ('pose', 'opening', 'closing')
                ) + (np.asarray(candidate.get('touch_hand', [])).tobytes(),)
                if signature in self.processed:
                    continue
                self.processed.add(signature)
                seed = scene.data.qpos.copy()
                key = seed.tobytes(), candidate['pose'].tobytes()
                if key not in self.pose_fits:
                    q, error = solver.fit(seed, candidate['pose'])
                    self.pose_fits[key] = q.copy(), dict(error)
                q, error = self.pose_fits[key]
                q, error = q.copy(), dict(error)
                if not error['converged']:
                    # Approximate grasps are used only if this batch has no ranked grasp.
                    if ranked:
                        continue
                    # Nonconvergence of a Cartesian goal is not necessarily a hard
                    # joint/collision failure. Keep the achieved FK pose explicitly
                    # as an approximate proposal, never as the requested pose.
                    lower, upper = native_position_bounds(scene.model, ARM_NAMES)
                    if (
                        not np.isfinite(q).all()
                        or np.any(q[scene.arm_q] < lower)
                        or np.any(q[scene.arm_q] > upper)
                    ):
                        continue
                quality = contacts.evaluate(
                    q,
                    candidate['opening'],
                    candidate['closing'],
                    candidate.get('touch_hand') if error['converged'] else None,
                )
                if not self.found_contact:
                    self.anchors.append(
                        dict(
                            joints=q.copy(),
                            opening=candidate['opening'],
                            closing=candidate['closing'],
                            contact_quality=quality,
                            pose=candidate['pose'],
                            pregrasp=candidate['pregrasp'],
                            width=candidate['width'],
                        )
                    )
                if not error['converged']:
                    if quality['opening_penetration_m'] > 0.0:
                        continue
                    contacts.data.qpos[:] = q
                    contacts.data.qpos[scene.hand_q] = candidate['opening']
                    mujoco.mj_kinematics(scene.model, contacts.data)
                    achieved = np.eye(4)
                    achieved[:3, :3] = contacts.data.site_xmat[scene.grasp_site].reshape(3, 3)
                    achieved[:3, 3] = contacts.data.site_xpos[scene.grasp_site]
                    pregrasp = achieved.copy()
                    pregrasp[:3, 3] += candidate['pregrasp'][:3, 3] - candidate['pose'][:3, 3]
                    approximate.append(
                        {
                            **candidate,
                            'pose': achieved,
                            'pregrasp': pregrasp,
                            'joints': q.copy(),
                            'contact_quality': quality,
                            'constraints_satisfied': False,
                            'pose_fit': error,
                        }
                    )
                    continue
                if quality['opening_penetration_m'] > 0.0 and 'touch_hand' not in candidate:
                    continue
                candidate = {**candidate, 'joints': q.copy(), 'contact_quality': quality}
                if 'touch_hand' in candidate:
                    contacts.data.qpos[:] = q
                    contacts.data.qpos[scene.hand_q] = candidate['touch_hand']
                    mujoco.mj_kinematics(scene.model, contacts.data)
                    pose = scene.pose('object')
                    points = []
                    for finger, plane in enumerate(candidate['pad_planes']):
                        centre, _ = contacts.pads.world(contacts.data, finger)
                        local = (centre - pose[:3, 3]) @ pose[:3, :3]
                        points.append(local - plane[:3] * (plane[:3] @ local + plane[3]))
                    candidate['pad_targets'] = dict(
                        contact_points=points,
                        contact_normals=[p[:3] for p in candidate['pad_planes']],
                        contact_fractions=[1.0] * 7,
                    )
                candidate = align_grasp(scene, candidate, contacts, refinement_settings)
                if candidate is None:
                    continue
                self.aligned.append(candidate)
                candidate['constraints_satisfied'] = (
                    pad_contacts_valid(candidate['contact_quality'], settings)
                    and not candidate['contact_quality']['missing_contacts']
                )
                if not clear_closure(candidate['contact_quality']):
                    candidate.update(constraints_satisfied=False, pose_fit=error)
                    approximate.append(candidate)
                    continue
                if not self.found_contact and self.refinement.support.inspect(candidate).fingers:
                    self.found_contact = True
                    self.anchors.clear()
                ranked.append(candidate)
            if full():
                break
        if ranked:
            ranked.sort(key=self.score)
        else:
            ranked = sorted(
                approximate,
                key=lambda c: (
                    *self.score(c),
                    c['pose_fit']['position'] / np.linalg.norm(scene.geometry.size) + c['pose_fit']['angle'],
                ),
            )
        for candidate in ranked[:size]:
            candidate.pop('pinch_centre', None)
            candidate.pop('pad_fit', None)
            candidate.pop('pad_targets', None)
        return ranked[:size]
