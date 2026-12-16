"""Projected support on exposed object faces, in the closed grasp pose."""

from dataclasses import dataclass
from itertools import product

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from .finger_pads import FingerPads

PAD_ANGLE = np.deg2rad(20.0)
MIN_SUPPORT = 2 / 3
COMPARABLE = 0.01


@dataclass
class Contacts:
    points: np.ndarray
    normals: np.ndarray
    pairs: dict

    @property
    def fingers(self):
        return (0, *self.pairs) if self.pairs else ()


def qualify(parts, quality, part_ids, tolerance):
    """Count inward pads whose witnesses lie on their nominated collision part."""
    points = np.zeros((3, 3))
    normals = np.zeros((3, 3))
    insets = np.zeros(3)
    for finger, (point, normal, pad, part) in enumerate(
        zip(
            quality['contact_points'],
            quality['contact_normals'],
            quality['pad_contacts'],
            part_ids,
            strict=True,
        )
    ):
        if (
            point is None
            or normal is None
            or part is None
            or not pad
            or not pad['front_surface']
            or pad['angle'] > PAD_ANGLE
            or pad['interior_metres'] < tolerance
        ):
            continue
        point, normal = np.asarray(point), np.asarray(normal)
        if not np.isfinite(point).all() or not np.isfinite(normal).all():
            continue
        planes = parts[part]
        plane_error = planes[:, :3] @ point + planes[:, 3]
        if not (-tolerance <= plane_error.max() <= tolerance):
            continue
        points[finger], normals[finger], insets[finger] = point, normal, pad['interior_metres']

    pairs = {}
    for finger in (1, 2):
        if min(insets[0], insets[finger]) == 0.0 or normals[0] @ normals[finger] > -0.5:
            continue
        delta = points[finger] - points[0]
        length = np.linalg.norm(delta)
        if length <= tolerance:
            continue
        line = delta / length
        alignment = min(-normals[0] @ line, normals[finger] @ line)
        if alignment > 0.0:
            pairs[finger] = float(np.clip(alignment, 0.0, 1.0))
    return Contacts(points, normals, pairs)


def polygon(points):
    return points[ConvexHull(points).vertices]


def ring_area(points):
    if len(points) < 3:
        return 0.0
    edge = points[1:-1] - points[0]
    end = points[2:] - points[0]
    return 0.5 * abs(np.sum(edge[:, 0] * end[:, 1] - edge[:, 1] * end[:, 0]))


def clip(points, levels):
    """Clip a convex polygon at level zero, keeping the negative side."""
    inside = levels <= 0.0
    if inside.all():
        return points
    if not inside.any():
        return points[:0]
    out = []
    for i in range(len(points)):
        if inside[i] != inside[i - 1]:
            t = levels[i - 1] / (levels[i - 1] - levels[i])
            out.append(points[i - 1] + t * (points[i] - points[i - 1]))
        if inside[i]:
            out.append(points[i])
    return np.array(out)


def remaining_area(footprint, faces):
    """Subtract each supporting polygon from the uncovered pieces only."""
    remaining = [footprint]
    for face in faces:
        pieces = []
        for piece in remaining:
            if (piece.max(axis=0) < face.min(axis=0)).any() or (face.max(axis=0) < piece.min(axis=0)).any():
                pieces.append(piece)
                continue
            for i, vertex in enumerate(face):
                edge = vertex - face[i - 1]
                level = (piece - face[i - 1]) @ np.array([edge[1], -edge[0]])
                if (level <= 0.0).all():
                    continue
                outside = clip(piece, -level)
                if ring_area(outside) > 1.0e-14:
                    pieces.append(outside)
                piece = clip(piece, level)
                if len(piece) < 3:
                    break
        remaining = pieces
        if not remaining:
            return 0.0
    return sum(ring_area(piece) for piece in remaining)


def plane_axes(normal):
    axis = np.eye(3)[np.argmin(abs(normal))]
    first = np.cross(axis, normal)
    first /= np.linalg.norm(first)
    return np.column_stack((first, np.cross(normal, first)))


def exposed(vertices, normal, blockers):
    pieces = [vertices]
    for lower, upper, planes in blockers:
        visible = []
        for piece in pieces:
            probe = piece + 1.0e-8 * normal
            if np.any(probe.max(axis=0) < lower) or np.any(probe.min(axis=0) > upper):
                visible.append(piece)
                continue
            for plane in planes:
                level = (piece + 1.0e-8 * normal) @ plane[:3] + plane[3]
                if (level <= 0.0).all():
                    continue
                outside = clip(piece, -level)
                if len(outside) >= 3:
                    visible.append(outside)
                piece = clip(piece, level)
                if len(piece) < 3:
                    break
        pieces = visible
    return pieces


def pad_patch(scene, geom, pad, tolerance):
    """Footprint of the convex collision surface within one resolution of the inner face."""
    model, data = scene.model, scene.data
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        local = np.asarray(list(product((-1.0, 1.0), repeat=3))) * model.geom_size[geom]
    else:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        local = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
    world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
    body = pad['body']
    vertices = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
    level = (vertices - pad['centre']) @ pad['normal'] + tolerance
    triangles = ConvexHull(vertices).simplices
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    a, b = edges[(level[edges[:, 0]] >= 0.0) != (level[edges[:, 1]] >= 0.0)].T
    t = level[a] / (level[a] - level[b])
    at_boundary = vertices[a] + t[:, None] * (vertices[b] - vertices[a])
    cap = np.vstack((vertices[level >= 0.0], at_boundary))
    outline = polygon((cap - pad['centre']) @ pad['tangent'])
    return outline @ pad['tangent'].T + pad['centre']


class PadSupport:
    def __init__(self, scene, tolerance):
        self.scene = scene
        self.parts = [part.planes for part in scene.geometry.parts]
        self.part_by_geom = {int(geom): i for i, geom in enumerate(sorted(scene.object_geoms))}
        self.seating = {}
        self.tolerance = tolerance
        self.data = mujoco.MjData(scene.model)
        self.pads = FingerPads(scene).surfaces
        self.patches = {}
        self.faces = []
        solids = [
            (p.vertices.min(axis=0), p.vertices.max(axis=0), np.unique(np.round(p.planes, 10), axis=0))
            for p in scene.geometry.parts
        ]
        for i, part in enumerate(scene.geometry.parts):
            for plane in solids[i][2]:
                vertices = part.vertices[np.abs(part.vertices @ plane[:3] + plane[3]) < 1.0e-7]
                axes = plane_axes(plane[:3])
                order = ConvexHull(vertices @ axes).vertices
                for piece in exposed(vertices[order], plane[:3], solids[:i] + solids[i + 1 :]):
                    if ring_area(piece @ axes) > 1.0e-14:
                        self.faces.append((plane[:3], piece))
        self.normals = np.array([face[0] for face in self.faces])
        obj = scene.pose('object')
        self.rotation, self.origin = obj[:3, :3], obj[:3, 3]
        self.centre = scene.model.body_ipos[scene.body_ids['object']]

    def patch(self, geom):
        if geom not in self.patches:
            self.patches[geom] = pad_patch(self.scene, geom, self.pads[geom], self.tolerance)
        return self.patches[geom]

    def contacts(self, grasp):
        quality = grasp['contact_quality']
        parts = [self.part_by_geom.get(geom) for geom in quality['object_geoms']]
        return qualify(self.parts, quality, parts, self.tolerance)

    def coverage(self, grasp, contacts):
        # The same fitted posture can be reconsidered after trying the approach.
        key = id(grasp['contact_quality']), grasp['joints'][self.scene.arm_q].tobytes()
        if key not in self.seating:
            fractions, _ = self.measure(grasp, contacts)
            self.seating[key] = grasp['contact_quality'], fractions
        return self.seating[key][1]

    def inspect(self, grasp):
        contacts = self.contacts(grasp)
        if contacts.pairs:
            fractions = self.coverage(grasp, contacts)
            # Only relax thumb coverage when both opposing fingers are well seated.
            three = len(contacts.pairs) == 2 and min(fractions[1:]) >= MIN_SUPPORT
            thumb_min = 0.5 if three else MIN_SUPPORT
            contacts.pairs = {
                finger: score for finger, score in contacts.pairs.items()
                if fractions[finger] >= MIN_SUPPORT and fractions[0] >= thumb_min
            }
        return contacts

    def measure(self, grasp, contacts, drawings=False):
        scene, data = self.scene, self.data
        data.qpos[:] = grasp['joints']
        data.qpos[scene.hand_q] = grasp['contact_quality']['touch_target']
        mujoco.mj_kinematics(scene.model, data)
        fractions = np.zeros(3)
        outlines = {}
        for finger in contacts.fingers:
            geom = grasp['contact_quality']['contact_geoms'][finger]
            pad = self.pads[geom]
            body = pad['body']
            rotation = data.xmat[body].reshape(3, 3)
            world = self.patch(geom) @ rotation.T + data.xpos[body]
            normal, point = contacts.normals[finger], contacts.points[finger]
            axes = plane_axes(normal)
            footprint = ((world - self.origin) @ self.rotation - point) @ axes
            # Pad and object normals oppose. Put both polygons in CCW order.
            footprint = footprint[::-1]
            support = []
            # The witnessed contact already passed the pad-angle test. An adjacent
            # outward facet can still back part of the pad within the same depth.
            for index in np.flatnonzero(self.normals @ normal > 1.0e-8):
                _, vertices = self.faces[index]
                relative = vertices - point
                depth = relative @ normal
                if depth.min() > self.tolerance or depth.max() < -self.tolerance:
                    continue
                near = clip(relative, depth - self.tolerance)
                near = clip(near, -near @ normal - self.tolerance)
                face = near @ axes
                if ring_area(face) > 1.0e-14:
                    support.append(face)
            fraction = 1.0 - remaining_area(footprint, support) / ring_area(footprint)
            fractions[finger] = np.clip(fraction, 0.0, 1.0)
            if drawings:
                outlines[finger] = dict(footprint=footprint, faces=support)
        return fractions, outlines
