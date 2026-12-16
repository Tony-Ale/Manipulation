"""Geometric refinements for a pinch with poor pad support or no usable approach."""

from dataclasses import dataclass
from itertools import permutations
from math import ceil

import mujoco
import numpy as np
from scipy.optimize import LinearConstraint, brentq, least_squares, minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from environment.model import ARM_NAMES, HAND_NAMES, native_position_bounds
from . import grasp as planner
from .finger_pads import _update_contact_geometry, opening_posture, refinement_multiplier
from .grasp_support import COMPARABLE, MIN_SUPPORT, plane_axes, remaining_area, ring_area

ANGLE_LENGTH = 0.035  # Converts a pad direction residual to metres for the local fit.


def faces_above_table(scene, tolerance):
    pose = scene.pose('object')
    for part in scene.geometry.parts:
        local = np.unique(np.round(part.planes, 10), axis=0)
        normals = local[:, :3] @ pose[:3, :3].T
        planes = np.column_stack((normals, local[:, 3] - normals @ pose[:3, 3]))
        for i, plane in enumerate(local):
            vertices = part.vertices[np.abs(part.vertices @ plane[:3] + plane[3]) < tolerance]
            if (
                not len(vertices)
                or np.max(vertices @ pose[2, :3] + pose[2, 3]) <= scene.parameters['table_height'] + tolerance
            ):
                continue
            bounds = planes[np.abs(normals @ normals[i]) < 1.0 - 1.0e-7]
            yield planes[i], bounds


def nearby_pairs(scene, config, anchors, probe):
    faces = list(faces_above_table(scene, config['ik']['position_tolerance']))
    pairs = [
        (i, j) for i, j in permutations(range(len(faces)), 2) if faces[i][0][:3] @ faces[j][0][:3] <= -0.5
    ]
    for anchor in anchors:
        q = anchor['joints'].copy()
        q[scene.hand_q] = anchor['contact_quality']['touch_target']
        probe.data.qpos[:] = q
        mujoco.mj_kinematics(scene.model, probe.data)
        locations = [
            (pad['finger'], geom, *probe.pads.world(probe.data, pad['finger'], geom))
            for geom, pad in probe.pads.surfaces.items()
        ]
        # Each pad/face distance is shared by every pair containing that face.
        costs = []
        for face, bounds in faces:
            by_finger = [[], [], []]
            for finger, geom, point, normal in locations:
                distance = abs(point @ face[:3] + face[3])
                edge = max(0.0, (bounds[:, :3] @ point + bounds[:, 3]).max())
                by_finger[finger].append(
                    (distance + edge + ANGLE_LENGTH * np.linalg.norm(normal + face[:3]), geom)
                )
            costs.append([min(row) for row in by_finger])
        for i, j in pairs:
            thumb = costs[i][0]
            for finger in costs[j][1:]:
                yield max(thumb[0], finger[0]), anchor, q, (thumb[1], finger[1]), (faces[i], faces[j])


def fit_pinch(scene, config, probe, q, geoms, faces, open_hand):
    """Bound the adjustment by the real joint ranges and native refinement budget."""
    model, data = scene.model, probe.data
    lower, upper = native_position_bounds(model, ARM_NAMES + HAND_NAMES)
    tol = config['ik']['position_tolerance']
    initial = q[scene.joint_q].copy()
    allowed = set(geoms)
    moving = probe.moving
    collision_partners = moving | probe.obstacles
    row_for_geom = {geom: index for index, geom in enumerate(sorted(moving))}
    last = None

    def terms(joints):
        nonlocal last
        if last is not None and np.array_equal(joints, last[0]):
            return last[1:]
        data.qpos[:] = q
        data.qpos[scene.joint_q] = joints
        _update_contact_geometry(model, data)
        rows, derivatives = [], []
        jp = np.zeros((3, model.nv))
        jr = jp.copy()
        for geom, (face, bounds) in zip(geoms, faces, strict=True):
            pad = probe.pads.surfaces[geom]
            point, normal = probe.pads.world(data, pad['finger'], geom)
            mujoco.mj_jac(model, data, jp, jr, point, pad['body'])
            dp = jp[:, scene.joint_v]
            dn = np.cross(jr[:, scene.joint_v].T, normal).T
            edge = bounds[:, :3] @ point + bounds[:, 3] + 4 * tol
            rows.extend(
                (
                    [point @ face[:3] + face[3] + tol / 2],
                    ANGLE_LENGTH * (normal + face[:3]),
                    np.maximum(0.0, edge),
                )
            )
            derivatives.extend(
                ((face[:3] @ dp)[None], ANGLE_LENGTH * dn, (edge > 0.0)[:, None] * (bounds[:, :3] @ dp))
            )
        rows.append(0.004 * (joints - initial))
        derivatives.append(0.004 * np.eye(len(initial)))

        # Keep room to open the fingers at this wrist pose as well as to close them.
        for opened in (False, True):
            if opened:
                data.qpos[scene.hand_q[1:]] = open_hand[1:]
                _update_contact_geometry(model, data)
            gaps = np.zeros(len(moving))
            jac = np.zeros((len(moving), len(initial)))
            for contact in data.contact:
                g1, g2 = map(int, contact.geom)
                relevant = (g1 in moving and g2 in collision_partners) or (
                    g2 in moving and g1 in collision_partners
                )
                if contact.dist >= 0 or not relevant:
                    continue
                intended = (g1 in allowed and g2 in probe.object_geoms) or (
                    g2 in allowed and g1 in probe.object_geoms
                )
                gap = contact.dist + (tol if intended and not opened else -tol)
                index = row_for_geom[g1 if g1 in moving else g2]
                if gap >= gaps[index]:
                    continue
                gaps[index] = gap
                gradient = np.zeros(len(initial))
                for geom, sign in ((g1, -1), (g2, 1)):
                    mujoco.mj_jac(model, data, jp, jr, contact.pos, model.geom_bodyid[geom])
                    gradient += sign * contact.frame[:3] @ jp[:, scene.joint_v]
                if opened:
                    gradient[len(scene.arm_q) + 1 :] = 0.0
                jac[index] = gradient
            rows.append(5 * gaps)
            derivatives.append(5 * jac)
        last = joints.copy(), np.concatenate(rows), np.vstack(derivatives)
        return last[1:]

    budget = ceil(
        config['ik']['iterations'] * refinement_multiplier(config['grasp'].get('refinement_level', 4))
    )
    solved = least_squares(
        lambda x: terms(x)[0],
        np.clip(initial, lower, upper),
        jac=lambda x: terms(x)[1],
        bounds=(lower, upper),
        max_nfev=budget,
    )
    out = q.copy()
    out[scene.joint_q] = solved.x
    return out


def local_grasps(scene, config, anchors, support):
    probe = planner.GraspContacts.from_config(scene, config)
    ordered = sorted(nearby_pairs(scene, config, anchors, probe), key=lambda option: option[0])
    families = {}
    for item in ordered:
        face_key = tuple(tuple(face[0]) for face in item[-1])
        families.setdefault(face_key, []).append(item)
    options = (items[i] for i in range(len(ordered)) for items in families.values() if i < len(items))
    seen = set()
    for _, anchor, q, geoms, faces in options:
        key = (
            geoms,
            tuple(np.round(np.concatenate([f[0] for f in faces]), 5)),
            tuple(np.round(q[scene.arm_q], 1)),
        )
        if key in seen:
            continue
        seen.add(key)
        final = fit_pinch(scene, config, probe, q, geoms, faces, anchor['opening'])
        touch = final[scene.hand_q].copy()
        closing = planner.native_hand_targets(scene)[1]
        closing[0] = touch[0]
        for fit_opening in (False, True):
            opening = opening_posture(probe, final, config['ik']) if fit_opening else anchor['opening'].copy()
            if opening is None:
                continue
            opening[0] = touch[0]
            quality = probe.evaluate(final, opening, closing, touch)
            row = dict(
                anchor,
                joints=final.copy(),
                opening=opening,
                closing=closing,
                contact_quality=quality,
                touch_hand=touch,
                withdrawal_delay_fraction=0.0,
            )
            if planner.clear_closure(quality) and support.contacts(row).fingers:
                yield planner.synchronize_grasp(scene, row, probe)
                break
        if len(seen) >= planner.MAX_APPROACHES:
            break


@dataclass(eq=False)
class Pinch:
    aperture_error: float
    wrist_rotation: float
    pad_geoms: tuple
    faces: list
    closed_hand: np.ndarray
    wrist_pose: np.ndarray
    normal: np.ndarray
    width: float
    envelope: np.ndarray
    open_landmarks: np.ndarray
    roll: float
    pad_inset: float


def unit(v):
    return v / max(np.linalg.norm(v), 1.0e-12)


def frame(x, approx_z):
    x = unit(x)
    z = unit(approx_z - x * (x @ approx_z))
    return np.column_stack((x, np.cross(z, x), z))


def side_pairs(support):
    scene = support.scene
    com = scene.model.body_ipos[scene.body_ids['object']]
    up = support.rotation[2]
    facets = []
    for normal, poly in support.faces:
        if abs(normal @ up) > 0.5:
            continue
        centre = poly.mean(axis=0)
        # A surface suitable for an exterior pinch faces away from the mass.
        if normal @ (centre - com) <= support.tolerance:
            continue
        coordinates = (poly - centre) @ plane_axes(normal)
        area = ConvexHull(coordinates).volume
        facets.append((normal, centre, area))
    pairs = []
    for a, pa, aa in facets:
        for b, pb, ab in facets:
            if a @ b > -0.99:
                continue
            d = pb - pa
            width = b @ d
            if width <= 0.0 or np.linalg.norm(d - width * b) > width * 0.5:
                continue
            centre = (pa + pb) / 2.0
            off_axis = np.linalg.norm(np.cross(centre - com, up))
            pairs.append((off_axis, -min(aa, ab), width, b, centre))
    return pairs


def template(scene, width, probe, geom_pair):
    """Fit the projected aperture and two opposing pad normals in hand coordinates."""
    data = probe.data
    data.qpos[:] = scene.data.qpos
    opened, _ = planner.native_hand_targets(scene)
    lo, hi = native_position_bounds(scene.model, HAND_NAMES)

    def local(q):
        data.qpos[scene.hand_q] = q
        mujoco.mj_kinematics(scene.model, data)
        rot = data.site_xmat[scene.grasp_site].reshape(3, 3)
        pos = data.site_xpos[scene.grasp_site]
        vals = [probe.pads.world(data, probe.pads.surfaces[g]['finger'], g) for g in geom_pair]
        return np.array([(p - pos) @ rot for p, n in vals]), np.array([n @ rot for p, n in vals])

    def residual(q):
        p, n = local(q)
        return np.r_[0.035 * (n[0] + n[1]), (p[1] - p[0]) @ unit(n[0] - n[1]) - width]

    q = least_squares(residual, (lo + hi) / 2, bounds=(lo, hi), max_nfev=28).x
    p, n = local(q)
    centre = p.mean(axis=0)
    basis = frame(n[0] - n[1], -centre)
    meshes = planner.hand_collision_meshes(scene)
    envelope = planner.clearance_vertices(
        np.vstack(list(planner.hand_vertices(data, scene.grasp_site, meshes).values()))
    )
    error = np.linalg.norm(residual(q))
    opened[0] = q[0]
    data.qpos[scene.hand_q] = opened
    mujoco.mj_kinematics(scene.model, data)
    hand = planner.hand_vertices(data, scene.grasp_site, meshes)
    landmarks = np.stack([points.mean(axis=0) for points in hand.values()])
    return q, centre, basis, envelope, error, landmarks, p


class PinchRefinement:
    """Refine a nearby posture or build a two-finger pinch on exposed sides."""

    def __init__(self, scene, config, support):
        self.scene, self.config, self.support = scene, config, support
        self.tolerance = support.tolerance

    def repair(self, anchors):
        """Fit from a nearby arm posture, then slide the pads away from edges."""
        for grasp in local_grasps(self.scene, self.config, anchors, self.support):
            contacts = self.support.contacts(grasp)
            fractions, drawings = self.support.measure(grasp, contacts, drawings=True)
            partner = max(contacts.pairs, key=lambda f: fractions[f])
            seated = min(fractions[0], fractions[partner])
            if seated < 1.0 - COMPARABLE:
                shifted = self.seat_on_faces(grasp, contacts, drawings, partner)
                if shifted is not None:
                    better = self.support.inspect(shifted)
                    if better.fingers:
                        areas = self.support.coverage(shifted, better)
                        if min(areas[0], max(areas[f] for f in better.pairs)) > seated:
                            return shifted
            if self.support.inspect(grasp).fingers:
                return grasp
        return None

    def seat_on_faces(self, grasp, contacts, drawings, partner):
        """Smallest sideways motion that brings both pad outlines inside the faces."""
        scene, quality = self.scene, grasp['contact_quality']
        pair = [0, partner]
        normals = contacts.normals[pair]
        _, values, vectors = np.linalg.svd(normals)
        tangent = vectors[np.count_nonzero(values > 1.0e-7) :].T
        coefficients, limits = [], []
        for finger in pair:
            normal, point = contacts.normals[finger], contacts.points[finger]
            axes = plane_axes(normal)
            part = scene.geometry.parts[self.support.part_by_geom[quality['object_geoms'][finger]]]
            vertices = part.vertices[np.abs((part.vertices - point) @ normal) <= self.tolerance]
            face = ConvexHull((vertices - point) @ axes).equations
            patch = drawings[finger]['footprint']
            coefficients.extend(face[:, :2] @ axes.T @ tangent)
            limits.extend(-face[:, 2] - (patch @ face[:, :2].T).max(axis=0) - self.tolerance)
        limits, coefficients = np.asarray(limits), np.asarray(coefficients)
        if np.all(limits >= 0.0):
            return None
        # Millimetres keep this tiny linear-constraint problem well conditioned.
        solved = minimize(
            lambda d: 0.5 * (d @ d),
            np.zeros(tangent.shape[1]),
            jac=lambda d: d,
            constraints=LinearConstraint(coefficients, -np.inf, limits * 1000.0),
            method='SLSQP',
        )
        if not solved.success:
            return None
        local_shift = tangent @ (solved.x / 1000.0)

        def support_margin(fraction):
            supported = []
            for finger in pair:
                drawing = drawings[finger]
                step = local_shift @ plane_axes(contacts.normals[finger])
                outline = drawing['footprint'] + fraction * step
                supported.append(1.0 - remaining_area(outline, drawing['faces']) / ring_area(outline))
            return min(supported) - MIN_SUPPORT

        if support_margin(0.0) < 0.0 < support_margin(1.0):
            fraction = brentq(support_margin, 0.0, 1.0)
            local_shift *= min(1.0, fraction + self.tolerance / np.linalg.norm(local_shift))
        displacement = self.support.rotation @ local_shift
        target = grasp['pose'].copy()
        target[:3, 3] += displacement
        arm = planner.InverseKinematics(scene, planner.planning_settings(self.config))
        joints, err = arm.fit(grasp['joints'].copy(), target)
        if not err['converged']:
            return None
        probe = planner.GraspContacts.from_config(scene, self.config)
        touch = quality['touch_target']
        new_quality = probe.evaluate(joints, grasp['opening'], grasp['closing'], np.asarray(touch))
        if not planner.clear_closure(new_quality):
            return None
        return planner.synchronize_grasp(scene, dict(grasp, joints=joints, contact_quality=new_quality), probe)

    def boundaries(self, part_id, normal, point):
        mesh = self.scene.geometry.parts[part_id]
        planes = np.unique(np.round(mesh.planes, 10), axis=0)
        eligible = planes[np.abs(planes[:, :3] @ point + planes[:, 3]) <= self.tolerance]
        if not len(eligible):
            return None
        face = max(eligible, key=lambda p: p[:3] @ normal)
        vertices = mesh.vertices[np.abs(mesh.vertices @ face[:3] + face[3]) < 1.0e-7]
        if len(vertices) < 3:
            return None
        axes = plane_axes(face[:3])
        edges = ConvexHull(vertices @ axes).equations
        rotation, origin = self.support.rotation, self.support.origin
        world_normal = rotation @ face[:3]
        bounds = edges[:, :2] @ axes.T @ rotation.T
        return (
            np.r_[world_normal, face[3] - world_normal @ origin],
            np.column_stack((bounds, edges[:, 2] - bounds @ origin)),
        )

    def pinch_options(self, probe):
        """Compare the hand opening, pad inset and wrist angle before solving for the arm."""
        scene = self.scene
        rot, origin = self.support.rotation, self.support.origin
        pose = scene.pose('grasp')
        pairs = sorted(side_pairs(self.support), key=lambda x: x[:2])
        maximum = planner.open_hand_aperture(scene)
        lo, hi = native_position_bounds(scene.model, HAND_NAMES)
        aperture = max(maximum(t) for t in np.linspace(lo[0], hi[0], 5))
        pairs = [p for p in pairs if p[2] <= aperture]
        if not pairs:
            return []
        distinct = {}
        for pair in pairs:
            distinct.setdefault(tuple(np.round(pair[3], 4)), pair)
        pairs = list(distinct.values())
        # Compare orientations at the same pair of supporting surfaces before spending IK.
        templates = {}
        options = []
        for _, _, width, n, mid in pairs:
            for finger in (1, 2):
                geoms = tuple(probe.pads.pads[f]['geom'] for f in (0, finger))
                key = (round(width / self.tolerance), geoms)
                if key not in templates:
                    templates[key] = template(scene, width, probe, geoms)
                touch, centre, basis, envelope, error, landmarks, pad_points = templates[key]
                target = rot @ mid + origin
                normal = rot @ n
                vertical = frame(normal, np.array([0.0, 0.0, 1.0]))
                for angle in (0.0, -45.0, 45.0, -80.0, 80.0):
                    R = vertical @ Rotation.from_rotvec(np.radians([angle, 0.0, 0.0])).as_matrix() @ basis.T
                    wrist = target - R @ centre
                    table = scene.parameters['table_height']
                    shift = max(0.0, table - (envelope @ R[2] + wrist[2]).min())
                    wrist[2] += shift
                    loc = mid + rot[2] * shift
                    points = [loc - n * width / 2, loc + n * width / 2]
                    faces = []
                    for point, nm in zip(points, (-n, n)):
                        for pi, part in enumerate(scene.geometry.parts):
                            if np.max(part.planes[:, :3] @ point + part.planes[:, 3]) <= self.tolerance:
                                bounded = self.boundaries(pi, nm, point)
                                if bounded is not None and bounded[0][:3] @ (rot @ nm) > 0.99:
                                    faces.append(bounded)
                                    break
                    if len(faces) != 2:
                        continue
                    predicted = pad_points @ R.T + wrist
                    inset = min(
                        -(bounds[:, :3] @ point + bounds[:, 3]).max()
                        for point, (_, bounds) in zip(predicted, faces)
                    )
                    target_pose = np.eye(4)
                    target_pose[:3, :3] = R
                    target_pose[:3, 3] = wrist
                    rotate = Rotation.from_matrix(pose[:3, :3].T @ R).magnitude()
                    options.append(
                        Pinch(
                            error,
                            rotate,
                            geoms,
                            faces,
                            touch,
                            target_pose,
                            normal,
                            width,
                            envelope,
                            (landmarks @ R.T + wrist - origin) @ rot,
                            angle,
                            inset,
                        )
                    )
        if not options:
            return []
        points = np.array([o.open_landmarks for o in options])
        gaps = np.full(points.shape[:2], np.inf)
        for part in scene.geometry.parts:
            planes = np.unique(np.round(part.planes, 10), axis=0)
            gaps = np.minimum(gaps, (points @ planes[:, :3].T + planes[:, 3]).max(axis=-1))
        risks = {
            o: (
                -min(0.0, gap.min()),
                round(max(0.0, self.tolerance - o.pad_inset) / self.tolerance),
                round(o.aperture_error / self.tolerance),
                o.wrist_rotation,
            )
            for o, gap in zip(options, gaps)
        }
        options.sort(key=risks.__getitem__)
        # Compare a comfortable wrist, a high wrist, and different closing directions.
        first = options[0]
        ordered = [first]
        for group in (
            lambda o: abs(o.normal @ first.normal) < 0.75,
            lambda o: o.roll >= 45.0,
            lambda o: o.roll <= -45.0,
        ):
            option = next((o for o in options if group(o)), None)
            if option is not None:
                ordered.append(option)
        return [*ordered, *options]

    def external_pinches(self):
        """Try the most distinct exterior pinches within the existing fit budget."""
        scene, config = self.scene, self.config
        probe = planner.GraspContacts.from_config(scene, config)
        options = self.pinch_options(probe)
        if not options:
            return
        rot, origin = self.support.rotation, self.support.origin
        opened, closed = planner.native_hand_targets(scene)
        arm = planner.InverseKinematics(scene, planner.planning_settings(config))
        tried = []
        for pinch in options:
            target, touch, width = pinch.wrist_pose, pinch.closed_hand, pinch.width
            if any(
                np.linalg.norm(g[:3, 3] - target[:3, 3]) < 0.01
                and Rotation.from_matrix(g[:3, :3].T @ target[:3, :3]).magnitude() < 0.3
                for g in tried
            ):
                continue
            tried.append(target)
            seed = scene.data.qpos.copy()
            seed[scene.hand_q] = touch
            q, _ = arm.fit(seed, target)
            q[scene.hand_q] = touch
            opened_here = opened.copy()
            opened_here[0] = touch[0]
            q = fit_pinch(scene, config, probe, q, pinch.pad_geoms, pinch.faces, opened_here)
            touch = q[scene.hand_q].copy()
            closing = closed.copy()
            closing[0] = touch[0]
            clearance = max(
                self.tolerance,
                (scene.geometry.vertices @ rot[2] + origin[2]).max()
                - (pinch.envelope @ target[2, :3] + target[2, 3]).min(),
            )
            pre = target.copy()
            pre[2, 3] += clearance
            for alternate in (False, True):
                opened_here = opening_posture(probe, q, config['ik']) if alternate else opened_here
                if opened_here is None:
                    continue
                opened_here[0] = touch[0]
                quality = probe.evaluate(q, opened_here, closing, touch)
                g = planner.synchronize_grasp(
                    scene,
                    dict(
                        joints=q,
                        opening=opened_here.copy(),
                        closing=closing.copy(),
                        contact_quality=quality,
                        touch_hand=touch,
                        pose=target,
                        pregrasp=pre,
                        width=width,
                        withdrawal_delay_fraction=0.0,
                    ),
                    probe,
                )
                if planner.clear_closure(quality) and self.support.inspect(g).fingers:
                    yield g
                    break
            if len(tried) >= planner.MAX_APPROACHES:
                break
