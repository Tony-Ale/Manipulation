"""Order contact proposals before fitting the arm with inverse kinematics."""

import numpy as np
from scipy.spatial.transform import Rotation

from .finger_pads import FingerPads
from .grasp_support import MIN_SUPPORT, PAD_ANGLE


class ContactOrder:
    """Estimate support at the centre and four edges of each pad in object coordinates."""

    def __init__(self, support, settings):
        self.support = support
        self.up = support.rotation[2]
        self.limit = settings['candidate_count']
        self.angles = np.linspace(-np.pi / 2, np.pi / 2, settings['roll_samples'] + 2)[1:-1]
        scene = support.scene
        pads = FingerPads(scene)
        self.spacing = np.linalg.norm(pads.world(scene.data, 1)[0] - pads.world(scene.data, 2)[0])
        radii = []
        for pad in pads.pads:
            patch = support.patch(pad['geom'])
            edges = (patch - pad['centre']) @ pad['tangent']
            tips = np.vstack((patch[edges.argmin(0)], patch[edges.argmax(0)]))
            radii.append(np.linalg.norm(tips - pad['centre'], axis=1).mean())
        self.radius = np.asarray(radii)

    def probes(self, centres, spread, forward):
        offsets = np.stack((np.zeros_like(forward), spread, forward, -spread, -forward), axis=1)
        return centres[:, :, None, :] + self.radius[None, :, None, None] * offsets[:, None, :, :]

    def native(self, poses):
        transform = np.linalg.inv(self.support.scene.pose('object')) @ np.stack([p['pose'] for p in poses])
        basis = transform[:, :3, :3] @ np.stack([p['pinch_frame'] for p in poses])
        axis, spread, forward = basis.transpose(2, 0, 1)
        widths = np.array([p['width'] for p in poses])
        mid = np.stack([p['nominal_contact_centre'] for p in poses])
        thumb = mid - axis * widths[:, None] / 2
        fingers = mid + axis * widths[:, None] / 2
        offset = spread * self.spacing / 2
        centres = np.stack((thumb, fingers + offset, fingers - offset), axis=1)
        return self.probes(centres, spread, forward), np.stack((axis, -axis, -axis), axis=1)

    def paired(self, fit):
        """Use the same roll axis as the subsequent opposed-pad fit."""
        width, faces, normals, _ = fit
        axis = -normals[1]
        mid = (faces[0].mean(0) + faces[1].mean(0)) / 2
        tangent = faces[1] - faces[1].mean(0)
        tangent -= (tangent @ axis)[:, None] * axis
        vertical = np.linalg.svd(tangent, full_matrices=False)[2][0]
        if vertical @ self.up < 0:
            vertical = -vertical
        angles = self.angles[:, None]
        spread = np.cos(angles) * vertical + np.sin(angles) * np.cross(axis, vertical)
        centres = mid + np.array([1., -1., -1.])[None, :, None] * axis * width / 2
        centres = centres + np.array([0., 1., -1.])[None, :, None] * spread[:, None, :] * self.spacing / 2
        points = self.probes(centres, spread, np.cross(spread, axis))
        return points, np.broadcast_to(-normals[[0, 1, 1]], centres.shape)

    def coverage(self, points, inward, native_count):
        # Count a probe only once at seams between coplanar parts.
        hit = np.zeros(points.shape[:-1], dtype=bool)
        for normal, face in self.support.faces:
            rows, fingers = np.nonzero(inward @ normal <= -np.cos(PAD_ANGLE))
            if not len(rows):
                continue
            probe = points[rows, fingers]
            edges = np.cross(face - np.roll(face, 1, axis=0), normal)
            bounds = np.sum(edges * face, axis=1)
            depth = np.where(rows < native_count, self.radius[fingers], self.support.tolerance)
            near = np.abs(probe @ normal - face[0] @ normal) <= depth[:, None]
            hit[rows, fingers] |= near & (probe @ edges.T <= bounds + 1.e-12).all(axis=-1)
        return hit.mean(axis=-1)

    def order(self, raw):
        if not raw:
            return
        # Group openings that share a face pair. Either side can take the thumb.
        native, pairs = [], {}
        for item in raw:
            if 'pad_fit' not in item:
                native.append(item)
                continue
            width, faces, normals, shapes = item['pad_fit']
            for pair in (item['pad_fit'], (width, faces[::-1], normals[::-1], shapes)):
                key = (round(width, 12), *(face.tobytes() for face in pair[1]), pair[2].tobytes())
                pairs.setdefault(key, {}).setdefault(item['opening'][0], dict(item, pad_fit=pair))

        families = [[item] for item in native] + [list(group.values()) for group in pairs.values()]
        samples, side = [], []
        if native:
            points, inward = self.native(native)
            samples.append((points, inward))
            forward = points[:, 0, 2] - points[:, 0, 0]
            lateral = 2 * (forward @ self.up) ** 2 < np.sum(forward * forward, axis=1)
            side = [item for item, use in zip(native, lateral) if use]
        samples.extend(self.paired(group[0]['pad_fit']) for group in families[len(native):])
        points, normals = (np.concatenate(parts) for parts in zip(*samples))
        fractions = self.coverage(points, normals, len(native))
        seats = fractions >= MIN_SUPPORT
        count = seats[:, 0] * seats.sum(axis=1)
        mid = (points[:, 0, 0] + points[:, 1:, 0].mean(axis=1)) / 2
        balance = np.linalg.norm(np.cross(mid - self.support.centre, self.up), axis=1)

        # Score each face pair by its best roll, then spread fits across contact regions.
        parent = np.repeat(np.arange(len(families)), [1] * len(native) + [len(self.angles)] * len(pairs))
        first = {}
        for index in np.lexsort((balance, -fractions.sum(axis=1), -count)):
            first.setdefault(parent[index], index)
        # Supported pinches first. Within each group prefer a new region to a repeated opening.
        used, buckets = set(), [[], [], [], []]
        for family, index in first.items():
            region = tuple(np.rint(points[index, :, 0, :] / self.radius[:, None]).astype(int).ravel())
            for item in families[family]:
                item.update(seats=int(count[index]), region=region)
                bucket = (0 if count[index] >= 2 else 2) + int(region in used)
                buckets[bucket].append(item)
                used.add(region)
        ranked = [item for bucket in buckets for item in bucket][:len(raw)]
        yield from self.shortlist(ranked, side)

    def shortlist(self, ranked, side):
        """Start with a supported face pair and reserve up to half the budget for side reaches."""
        hand = self.support.scene.pose('grasp')

        def reach(item):
            return (item['pose'][:2, 3] - hand[:2, 3]) @ hand[:2, 2]

        side = sorted(side, key=reach)[:self.limit // 2]
        faces = {}
        for item in ranked:
            if 'pad_fit' in item and item['seats'] >= 2:
                faces.setdefault(item['region'], item)
        fits = list(faces.values())
        if fits:
            # Prefer pairs that reuse the first solved hand opening.
            width = round(fits[0]['pad_fit'][0], 12)
            fits.sort(key=lambda item: round(item['pad_fit'][0], 12) != width)
        first = (fits[:1] + side + fits[1:])[:self.limit]
        used = {id(item) for item in first}
        yield from first
        yield from (item for item in ranked if id(item) not in used)


def uniform_order(scene, raw):
    """Try grasps whose opposing faces have space around the proposed pinch."""
    up = scene.pose("object")[2, :3]
    projections = {}

    def face_support(item):
        _, faces, normals, _ = item["pad_fit"]
        key = id(faces[0]), id(faces[1])
        if key not in projections:
            normal = normals[0]
            vertical = up - (up @ normal) * normal
            if np.linalg.norm(vertical) <= np.finfo(float).eps:
                seed = np.eye(3)[np.argmin(np.abs(normal))]
                vertical = seed - (seed @ normal) * normal
            vertical /= np.linalg.norm(vertical)
            tangent = np.column_stack((np.cross(vertical, normal), vertical))
            a, b = (face @ tangent for face in faces)
            lower = np.maximum(a.min(axis=0), b.min(axis=0))
            upper = np.minimum(a.max(axis=0), b.max(axis=0))
            projections[key] = tangent, lower, upper
        tangent, lower, upper = projections[key]
        point = item["nominal_contact_centre"] @ tangent
        return key, float(np.minimum(point - lower, upper - point).min())

    representatives = {}
    for item in raw:
        if "pad_fit" not in item:
            continue
        key, reserve = face_support(item)
        prior = representatives.get(key)
        if prior is None or reserve > prior[0]:
            representatives[key] = reserve, item
    exposed = sorted(representatives.values(), key=lambda value: value[0], reverse=True)
    yield from (item for _, item in exposed)
    tried = {id(item) for _, item in exposed}
    rest = [item for item in raw if id(item) not in tried]
    yield from diverse_poses(scene, rest)


def diverse_poses(scene, raw):
    """Try a nominal balanced pinch first, then cover different hand poses."""
    if not raw:
        return
    from_world = np.linalg.inv(scene.pose("object"))
    span = float(np.linalg.norm(scene.geometry.size))
    com = scene.model.body_ipos[scene.body_ids["object"]]
    up = scene.pose("object")[2, :3]
    wrist = scene.pose("grasp")[:3, :3]

    def initial_cost(item):
        delta = item["nominal_contact_centre"] - com
        gravity_lever = np.linalg.norm(np.cross(delta, up)) / span
        turn = Rotation.from_matrix(wrist.T @ item["pose"][:3, :3]).magnitude() / np.pi
        return gravity_lever, turn

    first = min(raw, key=initial_cost)
    yield first
    rest = [item for item in raw if item is not first]
    if not rest:
        return

    def feature(item):
        pose = from_world @ item["pose"]
        return np.r_[pose[:3, 3] / span, pose[:3, :3].ravel() / np.sqrt(2.0)]

    features = np.stack([feature(item) for item in rest])
    distances = np.full(len(rest), np.inf)
    point = feature(first)
    for _ in rest:
        delta = features - point
        np.minimum(distances, np.einsum("ij,ij->i", delta, delta), out=distances)
        index = int(np.argmax(distances))
        yield rest[index]
        point = features[index]
        distances[index] = -np.inf
