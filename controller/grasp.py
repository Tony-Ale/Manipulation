"""ORION RGB geometry grasp heuristic, adapted to the native articulated G1 hand."""

import mujoco
import numpy as np
from itertools import permutations, product
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from environment.model import ARM_NAMES, HAND_NAMES, native_position_bounds
from .ik import InverseKinematics, planning_settings
from .grasp_contacts import GraspContacts
from .finger_pads import refine_pad_pose, fit_opposed_pads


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


def hand_vertices(model, data, site, names=None, *, include_primitives=False):
    """Native hand vertices in the tool frame; optionally include collision boxes.

    Grasp and release planning opt into the complete native collision geometry,
    including the proximal thumb box. Mesh-only callers remain explicit.
    """
    result = {}
    origin, rotation = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        if not name.startswith(("right_hand_", "right_wrist_yaw_link")) or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if names is not None and name not in names:
            continue
        kind = model.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            offset, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[offset:offset + count]
        elif not include_primitives:
            continue
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.array(list(product((-1, 1), repeat=3))) * model.geom_size[geom]
        else:
            raise ValueError(f"Unsupported native hand collision shape: {name}")
        world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        result[name] = (world - origin) @ rotation
    if not result:
        raise ValueError("Native hand collision meshes are unavailable")
    return result


def opposition_frame(vertices):
    """Locate facing support planes of thumb and index/middle distal meshes."""
    thumb = np.vstack([v for name, v in vertices.items() if "thumb_2_link" in name])
    fingers = np.vstack([v for name, v in vertices.items() if "index_1_link" in name or "middle_1_link" in name])
    axis = fingers.mean(axis=0) - thumb.mean(axis=0)
    axis /= np.linalg.norm(axis)
    thumb_point = thumb[np.argmax(thumb @ axis)]
    finger_point = fingers[np.argmin(fingers @ axis)]
    centre = (thumb_point + finger_point) / 2
    palm = np.vstack([v for name, v in vertices.items() if "palm" in name]).mean(axis=0)
    forward = centre - palm
    forward -= axis * (forward @ axis)
    forward /= np.linalg.norm(forward)
    return centre, np.column_stack([axis, np.cross(forward, axis), forward]), float((finger_point - thumb_point) @ axis)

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
    shapes = []
    for fraction in np.linspace(0., 1., settings["closure_samples"]):
        data.qpos[scene.hand_q] = opening + fraction * (closing - opening)
        mujoco.mj_fwdPosition(scene.model, data)
        vertices = hand_vertices(scene.model, data, scene.model.site("grasp").id,
                                 include_primitives=True)
        centre, rotation, span = opposition_frame(vertices)
        shapes.append((fraction, centre, rotation, span, np.vstack(list(vertices.values()))))
    return shapes, opening, closing


def clearance_vertices(vertices):
    """Keep directional extrema only; never use this subset for grasp-centre means.

    A convex hull preserves min/max projections under rigid transforms. This
    subset accelerates clearance bounds, not collision or contact geometry.
    """
    return vertices[ConvexHull(vertices).vertices]


def generate_grasp_candidates(scene, shapes, settings):
    """ORION Appendix A.2 uses mesh geometry. Here measured cuboid faces and
    native hand meshes determine opposition, orientation and reaching clearance.
    """
    object_pose = scene.pose("carton")
    sweep = clearance_vertices(np.vstack([shape[4] for shape in shapes]))
    open_hand = clearance_vertices(shapes[0][4])
    half = np.asarray(scene.parameters["carton_size"]) / 2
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
                yield candidate


def candidate_pose(scene, assignment, angle, centre, pinch, width, location=None, *, sweep, open_hand):
    """Shared native opening sweep and table/rim clearance for both grasp methods."""
    object_pose = scene.pose("carton")
    pose = np.eye(4)
    pose[:3, :3] = object_pose[:3, :3] @ assignment @ Rotation.from_rotvec([angle, 0., 0.]).as_matrix() @ pinch.T
    contact_centre = object_pose[:3, 3].copy()
    if location is not None:
        contact_centre += object_pose[:3, :3] @ location
    pose[:3, 3] = contact_centre - pose[:3, :3] @ centre
    # The clearance-only hull retains the original directional extrema.
    height = sweep @ pose[2, :3] + pose[2, 3]
    shift = max(0., scene.parameters["table_height"] - float(height.min()))
    object_top = np.max(scene.geometry.vertices @ object_pose[2, :3] + object_pose[2, 3])
    if scene.geometry.kind == "ball":
        object_top = object_pose[2, 3] + scene.geometry.dimensions["radius"]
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
    return {"pose": pose, "pregrasp": pregrasp, "width": width}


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
    up = scene.pose('carton')[:3, :3].T @ np.array([0., 0., 1.])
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


def prepare_surface(scene, count):
    """Prepare object-only samples/pair geometry once for all thumb postures."""
    points, normals = scene.geometry.sample_surface(count)
    i, j = np.triu_indices(len(points), 1)
    delta = points[j]-points[i]
    widths = np.linalg.norm(delta, axis=1)
    directions = delta/np.maximum(widths[:, None], np.finfo(float).eps)
    opposition = np.minimum(-np.einsum('ij,ij->i', normals[i], directions),
                            np.einsum('ij,ij->i', normals[j], directions))
    return points, normals, i, j, widths, directions, opposition


def surface_grasp_candidates(scene, shapes, settings, ik_settings, surface):
    """ORION-style surface proposals with deferred native pad fitting.

    Existing geometric proposals and fitted-pad proposals share the same native
    feasibility tests. Neither proposal family assigns a pose by object category.
    """
    sweep = clearance_vertices(np.vstack([shape[4] for shape in shapes]))
    open_hand = clearance_vertices(shapes[0][4])
    points, normals, i, j, widths, directions, opposition = surface
    native = (widths <= shapes[0][3]) & (widths >= min(shape[3] for shape in shapes))
    parallel = np.linalg.norm(normals[i]+normals[j], axis=1) <= ik_settings['orientation_tolerance']
    original = np.flatnonzero((opposition > 0.) & native)
    opposed = np.flatnonzero((opposition > 0.) & parallel)
    order = list(dict.fromkeys([*original[np.argsort(-opposition[original], kind='stable')][:settings['candidate_count']],
                                *opposed[np.argsort(-opposition[opposed], kind='stable')][:settings['candidate_count']]]))
    angles = np.linspace(-np.pi/2, np.pi/2, settings['roll_samples']+2)[1:-1]
    down = scene.pose('carton')[:3, :3].T @ np.array([0., 0., -1.])
    for k in order:
        x = directions[k]
        z = down-x*(down @ x)
        if np.linalg.norm(z) < np.finfo(float).eps:
            continue
        z /= np.linalg.norm(z)
        assignment = np.column_stack([x, np.cross(z, x), z])
        fraction, centre, pinch, _, _ = next((shape for shape in shapes if shape[3] <= widths[k]), shapes[-1])
        if native[k]:
            for angle in angles:
                candidate = candidate_pose(scene, assignment, angle, centre, pinch, float(widths[k]),
                    (points[i[k]]+points[j[k]])/2, sweep=sweep, open_hand=open_hand)
                if candidate is not None:
                    yield candidate
        if parallel[k]:
            candidate = candidate_pose(scene, assignment, 0., centre, pinch, float(widths[k]),
                (points[i[k]]+points[j[k]])/2, sweep=sweep, open_hand=open_hand)
            if candidate is not None:
                yield {**candidate, 'pad_fit': (float((points[i[k]]-points[j[k]]) @ normals[i[k]]),
                    [surface_face(scene, points[index], normals[index], ik_settings) for index in (i[k], j[k])],
                    normals[[i[k], j[k]]], shapes), 'opposition_score': float(opposition[k])}



def grasp_score(quality):
    """Rank three-finger coverage, inner-face pose and opposition; no quality gate."""
    pads = quality['pad_contacts']
    angles = [p['angle'] if p is not None and p['front_surface'] else np.pi for p in pads]
    edge = sum(p is not None and p['interior_metres'] < 0. for p in pads)
    return quality['missing_contacts'], max(angles), edge, quality['underside_contacts'], -quality['opposition']


def clear_closure(quality):
    """Prefer a collision-free hypothetical closure; this is not an admission gate."""
    return quality['opening_penetration_m'] <= 0. and quality['obstacle_penetration_m'] <= 0.


def synchronize_grasp(scene, candidate, probe):
    """Store the FK pose and closure endpoints actually used by the contact probe."""
    quality = candidate['contact_quality']
    result = dict(candidate)
    if 'effective_opening' in quality:
        result.update(opening=np.asarray(quality['effective_opening']),
                      closing=np.asarray(quality['effective_closing']))
    q = result['joints'].copy()
    q[scene.hand_q] = quality['touch_target']
    probe.data.qpos[:] = q
    mujoco.mj_fwdPosition(scene.model, probe.data)
    pose = np.eye(4)
    pose[:3, :3] = probe.data.site_xmat[scene.grasp_site].reshape(3, 3)
    pose[:3, 3] = probe.data.site_xpos[scene.grasp_site]
    approach = pose.copy()
    approach[:3, 3] += result['pregrasp'][:3, 3]-result['pose'][:3, 3]
    result.update(pose=pose, pregrasp=approach, joints=q)
    return result


def align_grasp(scene, candidate, contacts, settings):
    candidate = synchronize_grasp(scene, candidate, contacts)
    fitted, error = _align_grasp(scene, candidate, contacts, settings)
    return (None if fitted is None else synchronize_grasp(scene, fitted, contacts)), error


def _align_grasp(scene, candidate, contacts, settings):
    """Try native pad refinement; retain a feasible original if refinement is worse.

    ORION does not specify articulated finger fitting. Here its geometry proposal
    is refined toward three flush inner pads, without requiring perfection to act.
    """
    original = candidate
    quality = candidate['contact_quality']
    if pad_contacts_valid(quality, settings):
        return candidate, None
    # Missing surfaces cannot supply a normal-fitting objective.
    if quality['missing_contacts'] and 'pad_targets' not in candidate:
        return candidate, None
    try:
        q, opening, closing = refine_pad_pose(contacts, candidate['joints'].copy(),
            candidate.get('pad_targets', quality), candidate['opening'],
            candidate.get('touch_hand', candidate['closing']), settings)
        quality = contacts.evaluate(q, opening, closing, q[scene.hand_q].copy())
        if not clear_closure(quality):
            return (original if original['contact_quality']['opening_penetration_m'] <= 0. else None), {'rejection': 'refined_opening_collision'}
        if clear_closure(original['contact_quality']) and grasp_score(quality) >= grasp_score(original['contact_quality']):
            return original, None
        contacts.data.qpos[:] = q
        mujoco.mj_fwdPosition(scene.model, contacts.data)
        pose = np.eye(4)
        pose[:3, :3] = contacts.data.site_xmat[scene.grasp_site].reshape(3, 3)
        pose[:3, 3] = contacts.data.site_xpos[scene.grasp_site]
        pregrasp = pose.copy()
        pregrasp[:3, 3] += candidate['pregrasp'][:3, 3]-candidate['pose'][:3, 3]
        return {**candidate, 'pose': pose, 'pregrasp': pregrasp, 'joints': q.copy(),
                'opening': opening, 'closing': closing, 'contact_quality': quality}, None
    except (ValueError, RuntimeError) as error:
        return (original if original['contact_quality']['opening_penetration_m'] <= 0. else None), {'rejection': 'refinement', 'error': str(error)}


def geometric_shortlist(scene, candidates, config, *, count=None):
    """Rank inexpensive surface poses before any wrist IK or pad optimization."""
    current = scene.pose('grasp')
    scale = np.linalg.norm(scene.geometry.size)
    def score(candidate):
        travel = np.linalg.norm(candidate['pose'][:3, 3]-current[:3, 3])/scale
        turn = Rotation.from_matrix(current[:3, :3].T @ candidate['pose'][:3, :3]).magnitude()
        return -candidate.get('opposition_score', 0.), travel+turn
    ranked = sorted(candidates, key=score)
    if not ranked:
        return []
    # Farthest-point coverage avoids spending the shortlist on near-identical
    # surface pairs. Distances use object extent, rotation and native abduction.
    bounds = scene.model.joint(HAND_NAMES[0]).range
    features = np.array([np.r_[c['pose'][:3, 3]/scale,
        c['pose'][:3, :3].ravel()/np.sqrt(2.),
        (c['opening'][0]-bounds[0])/(bounds[1]-bounds[0])] for c in ranked])
    nearest = np.full(len(ranked), np.inf)
    selected, index = [], 0
    limit = config['grasp']['candidate_count'] if count is None else count
    for _ in range(min(len(ranked), limit)):
        selected.append(ranked[index])
        delta = features-features[index]
        nearest = np.minimum(nearest, np.einsum('ij,ij->i', delta, delta))
        nearest[index] = -np.inf
        index = int(np.argmax(nearest))
    return selected


def materialize_candidate(scene, candidate, config, fits):
    """Solve a native hand fit only for shortlisted face separations, once each."""
    if 'pad_fit' not in candidate:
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


def select_grasp(scene, candidates, config, *, search=None):
    """Cheap geometry -> bounded IK/refinement -> best feasible approximate grasp.

    No candidate is picked up in simulation. Inner-face pose and three-finger
    contact determine ranking, not admission to PPO. An open reachable approach
    and native joint bounds remain required; search is not a feasibility proof.
    """
    settings = config['ik']
    refinement_settings = planning_settings(config)
    solver = InverseKinematics(scene, refinement_settings)
    contacts = GraspContacts(scene, config['grasp']['closure_samples'],
        config['grasp']['contact_fraction_tolerance'], method=config['grasp']['method'],
        height_tolerance=settings['position_tolerance'])
    search = {} if search is None else search
    ranked = search.pop('pending', [])
    approximate, diagnostics = [], []
    fits = search.setdefault('hand_fits', {})
    pose_fits = search.setdefault('pose_fits', {})
    processed = search.setdefault('processed', set())
    candidates = list(candidates)
    def proposals():
        initial = geometric_shortlist(scene, candidates, config)
        yield from initial
        if any(c['constraints_satisfied'] for c in ranked):
            return
        # Recover unused geometry only when the ordinary bank has no compliant
        # grasp. Reuse hand fits; never replay earlier candidates or simulate lifts.
        yield from geometric_shortlist(scene, candidates, config, count=len(candidates))[len(initial):]

    pending_ready = len(ranked) >= config['grasp']['wrist_samples'] and any(c['constraints_satisfied'] for c in ranked)
    for proposal in (() if pending_ready else proposals()):
        for candidate in materialize_candidate(scene, proposal, config, fits):
            signature = tuple(np.asarray(candidate[k]).tobytes() for k in ('pose','opening','closing')) + (np.asarray(candidate.get('touch_hand', [])).tobytes(),)
            if signature in processed:
                continue
            processed.add(signature)
            seed = scene.data.qpos.copy()
            key = seed.tobytes(), candidate['pose'].tobytes()
            if key not in pose_fits:
                q, error = solver.fit(seed, candidate['pose'])
                pose_fits[key] = q.copy(), dict(error)
            q, error = pose_fits[key]
            q, error = q.copy(), dict(error)
            if not error['converged']:
                diagnostics.append({**error, 'rejection': 'grasp_ik'})
                # Nonconvergence of a Cartesian goal is not necessarily a hard
                # joint/collision failure. Keep the achieved FK pose explicitly
                # as an approximate proposal, never as the requested pose.
                lower, upper = native_position_bounds(scene.model, ARM_NAMES)
                if (not np.isfinite(q).all() or np.any(q[scene.arm_q] < lower)
                        or np.any(q[scene.arm_q] > upper)):
                    continue
                quality = contacts.evaluate(q, candidate['opening'], candidate['closing'])
                if quality['opening_penetration_m'] > 0.:
                    continue
                contacts.data.qpos[:] = q
                contacts.data.qpos[scene.hand_q] = candidate['opening']
                mujoco.mj_fwdPosition(scene.model, contacts.data)
                achieved = np.eye(4)
                achieved[:3, :3] = contacts.data.site_xmat[scene.grasp_site].reshape(3, 3)
                achieved[:3, 3] = contacts.data.site_xpos[scene.grasp_site]
                pregrasp = achieved.copy()
                pregrasp[:3, 3] += candidate['pregrasp'][:3, 3]-candidate['pose'][:3, 3]
                approximate.append({**candidate, 'pose': achieved, 'pregrasp': pregrasp,
                    'joints': q.copy(), 'contact_quality': quality, 'constraints_satisfied': False,
                    'pose_fit': error})
                continue
            quality = contacts.evaluate(q, candidate['opening'], candidate['closing'], candidate.get('touch_hand'))
            if quality['opening_penetration_m'] > 0. and 'touch_hand' not in candidate:
                diagnostics.append({'rejection': 'opening_collision', **quality})
                continue
            candidate = {**candidate, 'joints': q.copy(), 'contact_quality': quality}
            if 'touch_hand' in candidate:
                contacts.data.qpos[:] = q
                contacts.data.qpos[scene.hand_q] = candidate['touch_hand']
                mujoco.mj_fwdPosition(scene.model, contacts.data)
                pose = scene.pose('carton')
                points = []
                for finger, plane in enumerate(candidate['pad_planes']):
                    centre, _ = contacts.pads.world(contacts.data, finger)
                    local = (centre-pose[:3, 3]) @ pose[:3, :3]
                    points.append(local-plane[:3]*(plane[:3] @ local+plane[3]))
                candidate['pad_targets'] = dict(contact_points=points,
                    contact_normals=[p[:3] for p in candidate['pad_planes']], contact_fractions=[1.]*7)
            candidate, rejection = align_grasp(scene, candidate, contacts, refinement_settings)
            if rejection is not None:
                diagnostics.append(rejection)
            if candidate is None:
                continue
            candidate['constraints_satisfied'] = pad_contacts_valid(candidate['contact_quality'], settings) and not candidate['contact_quality']['missing_contacts']
            if not clear_closure(candidate['contact_quality']):
                candidate.update(constraints_satisfied=False, pose_fit=error)
                approximate.append(candidate)
                continue
            ranked.append(candidate)
            ranked.sort(key=lambda c: grasp_score(c['contact_quality']))
            # Stop expensive refinement once the configured usable shortlist is
            # full and contains a compliant proposal. Otherwise search the reserve.
        if len(ranked) >= config['grasp']['wrist_samples'] and any(c['constraints_satisfied'] for c in ranked):
            break
    if not ranked:
        ranked = sorted(approximate, key=lambda c: (*grasp_score(c['contact_quality']),
            c['pose_fit']['position']/np.linalg.norm(scene.geometry.size)+c['pose_fit']['angle']))
    if not ranked:
        from collections import Counter
        raise ValueError('No native-feasible open grasp proposal found within the geometric search budget: '
                         + str(dict(Counter(d['rejection'] for d in diagnostics))))
    search['pending'] = ranked[config['grasp']['wrist_samples']:]
    ranked = ranked[:config['grasp']['wrist_samples']]
    for candidate in ranked:
        candidate.pop('pad_fit', None)
        candidate.pop('pad_targets', None)
    return {**ranked[0], 'alternatives': ranked[1:]}, diagnostics


def sample_grasp_candidates(scene, config):
    """Search wrist geometry and thumb posture together, without a learned hand model."""
    settings = config['grasp']
    surface = None
    if settings['method'] == 'surface':
        # Object-only proposals are identical for every sampled thumb posture.
        surface = prepare_surface(scene, settings['surface_points'])
    bounds = scene.model.joint(HAND_NAMES[0]).range
    for abduction in np.linspace(*bounds, settings["thumb_samples"]):
        shapes, opening, closing = sample_hand_geometry(scene, settings, abduction)
        candidates = (generate_grasp_candidates(scene, shapes, settings) if settings['method'] == 'cuboid'
                      else surface_grasp_candidates(scene, shapes, settings, config['ik'], surface))
        for candidate in candidates:
            yield {**candidate, "opening": opening, "closing": closing, 'withdrawal_delay_fraction': 0.}


def plan_grasp(scene, config, *, search=None):
    """Native postures -> geometry candidates -> contact selection -> grasp transform."""
    search = {} if search is None else search
    if 'candidates' not in search:
        search['candidates'] = list(sample_grasp_candidates(scene, config))
    grasp, diagnostics = select_grasp(scene, search['candidates'], config, search=search)
    object_from_world = np.linalg.inv(scene.pose("carton"))
    alternatives = [{**candidate, 'object_to_hand': object_from_world @ candidate['pose']}
                    for candidate in grasp['alternatives']]
    return {**grasp, "object_to_hand": object_from_world @ grasp["pose"],
            'alternatives': alternatives, "diagnostics": diagnostics}
