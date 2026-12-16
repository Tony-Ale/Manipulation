"""G1 grasp geometry checks; not a force-closure certificate or an ORION algorithm.

Contact-aware posture search follows Ciocarlie & Allen (IJRR 2009, Section 3):
https://www.cs.columbia.edu/~allen/PAPERS/ciocarlieallenijrr.pdf
We use native collision surfaces and mesh-derived inner finger faces.
"""

import mujoco
import numpy as np
from scipy.optimize import brentq

from .reaching import task_collision_geometries
from .finger_pads import FingerPads, closure_position, _update_contact_geometry
from .native import geom_distances


class GraspContacts:
    """Probe position-only closure; never clamp or move the live object."""

    @classmethod
    def from_config(cls, scene, config):
        grasp = config['grasp']
        return cls(scene, grasp['closure_samples'], grasp['contact_fraction_tolerance'],
                   method=grasp['method'], height_tolerance=config['ik']['position_tolerance'])

    def __init__(self, scene, samples, tolerance, method="cuboid", height_tolerance=0.):
        self.scene, self.samples, self.tolerance = scene, samples, tolerance
        self.method = method
        self.height_tolerance = height_tolerance
        self.model = scene.model
        self.data = mujoco.MjData(self.model)
        self.pads = FingerPads(scene)
        self.object_geoms = scene.object_geoms
        self.nearest_part = 0
        self.moving, self.obstacles = task_collision_geometries(self.model)
        self.contact_fractions = np.full(len(scene.hand_q), np.nan)
        self.touch_target = np.zeros(len(scene.hand_q))
        self.touch_waypoint = self.touch_target.copy()
        self.fingers = []
        self._distance_buffers = {}
        self._part_geoms = sorted(self.object_geoms)
        self._object_parts = {geom: part for part, geom in enumerate(self._part_geoms)}
        for name, joints in (("thumb", slice(1, 3)), ("index", slice(3, 5)),
                             ("middle", slice(5, 7))):
            geoms = [g for g in self.moving if self.model.geom(g).name.startswith("right_hand_" + name)
                     and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])]
            self.fingers.append((name, joints, geoms))
        self._finger_geoms = {g for _, _, geoms in self.fingers for g in geoms}
        self._sweep_fractions = np.linspace(0., 1., self.samples)

    def nearest(self, geoms):
        """Return the closest native finger surface and its point on the object."""
        key = tuple(geoms)
        if key not in self._distance_buffers:
            pairs = np.array([(geom, object_geom) for geom in geoms for object_geom in self.object_geoms], dtype=np.int64)
            self._distance_buffers[key] = pairs, np.empty(len(pairs)), np.empty((len(pairs), 6))
        pairs, distances, witnesses = self._distance_buffers[key]
        index = geom_distances(self.model, self.data, pairs, np.inf, distances, witnesses)
        if index < 0:
            return None
        geom, object_geom = pairs[index]
        self.nearest_part = self._object_parts[int(object_geom)]
        return float(distances[index]), witnesses[index, 3:].copy(), int(geom)

    def first_contact(self, opening, closing, joints, geoms, via=None):
        """Bracket first surface contact along one finger's native closure synergy.

        The root is only a geometric probe. Runtime closing targets are selected
        separately; first contact alone does not establish a gripping force.
        """
        waypoint = closing if via is None else via
        first = np.linalg.norm(waypoint[joints]-opening[joints])
        total = first+np.linalg.norm(closing[joints]-waypoint[joints])
        split = first/total if total else 1.

        def distance(fraction):
            self.data.qpos[self.scene.hand_q[joints]] = closure_position(
                opening[joints], waypoint[joints], closing[joints], fraction)
            _update_contact_geometry(self.model, self.data)
            self._nearest = self.nearest(geoms)
            return self._nearest[0]

        previous = 0.
        if distance(previous) <= 0:
            return None  # An intersecting open hand is not a valid initial contact.
        fractions = self._sweep_fractions
        if split not in fractions:
            fractions = np.insert(fractions, np.searchsorted(fractions, split), split)
        for fraction in fractions[1:]:
            if distance(fraction) <= 0:
                root = brentq(distance, previous, fraction, xtol=self.tolerance)
                self.contact_fractions[joints] = root
                distance(root)
                self.touch_target[joints] = self.data.qpos[self.scene.hand_q[joints]]
                self.touch_waypoint[joints] = (waypoint[joints] if root >= split else self.touch_target[joints])
                self.sweep_penetration = max(self.sweep_penetration,
                                             self.unwanted_penetration(allow_object=True))
                _, point, geom = self._nearest
                return point, geom, self.nearest_part
            self.sweep_penetration = max(self.sweep_penetration,
                                         self.unwanted_penetration(allow_object=True))
            previous = fraction
        return None

    def evaluate(self, q, opening, closing, via=None):
        """Rank geometric opposition and contact centring, not wrist IK alone.

        Independent fingers stop only in this virtual contact probe. Surface
        normals and contact positions are heuristics, not proof of load support.
        """
        self.data.qpos[:] = q
        self.contact_fractions = np.full(len(opening), np.nan)
        self.touch_target = closing.copy()
        self.touch_waypoint = closing.copy()
        self.data.qpos[self.scene.hand_q] = opening
        _update_contact_geometry(self.model, self.data)
        opening_penetration = self.unwanted_penetration(allow_object=False)
        self.sweep_penetration = 0.
        contacts = []
        for _, joints, geoms in self.fingers:
            contacts.append(self.first_contact(opening, closing, joints, geoms, via))
        # Analytic normals of the measured cuboid at each predicted contact.
        pose = self.scene.pose("object")
        half = np.asarray(self.scene.parameters["object_size"]) / 2
        normals, points = [], []
        for finger, contact in enumerate(contacts):
            if contact is None:
                normals.append(None)
                points.append(None)
                continue
            point = pose[:3, :3].T @ (contact[0] - pose[:3, 3])
            if self.method == "cuboid":
                axis = int(np.argmin(np.abs(np.abs(point) - half)))
                normal = np.zeros(3)
                normal[axis] = np.sign(point[axis])
            else:
                _, pad_normal = self.pads.world(self.data, finger, contact[1])
                normal = self.scene.geometry.normal_at(point, contact[2],
                    direction=-pose[:3, :3].T @ pad_normal, tolerance=self.height_tolerance)
            points.append(point)
            normals.append(normal)
        alignment, centring = [], []
        if points[0] is not None:
            for point, normal in zip(points[1:], normals[1:]):
                if point is None:
                    continue
                delta = point - points[0]
                direction = delta / max(np.linalg.norm(delta), np.finfo(float).eps)
                alignment.append(min(-normals[0] @ direction, normal @ direction))
                centring.append(np.linalg.norm((points[0] + point) / (2 * half)))
        centre = self.model.body_ipos[self.scene.body_ids['object']]
        up = -self.model.opt.gravity/np.linalg.norm(self.model.opt.gravity)
        heights = [None if p is None else float((pose[:3, :3] @ (p-centre)) @ up) for p in points]
        bottom = float(np.min((self.scene.geometry.vertices @ pose[:3, :3].T) @ up))
        # Use the same numerical pose-fit resolution as grasp IK to identify
        # the bottom support face; this is not a new physical safety margin.
        underside = sum(p is not None and (pose[:3, :3] @ normals[i]) @ up < 0
                        and (pose[:3, :3] @ p) @ up <= bottom+self.height_tolerance
                        for i, p in enumerate(points))
        pad_contacts = [None if contact is None else self.pads.measure(
            self.data, finger, contact[0], contact[1], -pose[:3, :3] @ normals[finger], self.height_tolerance)
            for finger, contact in enumerate(contacts)]
        return {"missing_contacts": sum(c is None for c in contacts),
                'pad_contacts': pad_contacts,
                'touch_target': self.touch_target.tolist(),
                'touch_waypoint': self.touch_waypoint.tolist(),
                'contact_points': [None if p is None else p.tolist() for p in points],
                'contact_normals': [None if n is None else n.tolist() for n in normals],
                'contact_geoms': [None if c is None else int(c[1]) for c in contacts],
                'object_geoms': [None if c is None else int(self._part_geoms[c[2]]) for c in contacts],
                'contact_height_com_m': heights,
                'below_com_contacts': sum(h is not None and h < -self.height_tolerance for h in heights),
                'underside_contacts': int(underside),
                "contact_fractions": [float(f) if np.isfinite(f) else None
                                      for f in self.contact_fractions],
                "opposing_fingers": contacts[0] is not None and any(c is not None for c in contacts[1:]),
                "opening_penetration_m": opening_penetration,
                "obstacle_penetration_m": self.sweep_penetration,
                "opposition": min(alignment, default=-1.),
                "centring": max(centring, default=None)}

    def unwanted_penetration(self, *, allow_object):
        """Measure native collisions, excluding intended finger/object contacts."""
        fingers = self._finger_geoms
        depth = 0.
        for contact in self.data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            if not ((a in self.moving and b in self.obstacles)
                    or (b in self.moving and a in self.obstacles)
                    or (a in self.moving and b in self.moving)):
                continue
            if allow_object and ((a in fingers and b in self.object_geoms)
                                 or (b in fingers and a in self.object_geoms)):
                continue
            depth = max(depth, -float(contact.dist))
        # Root/pose resolution only removes floating-point overlap at a contact
        # boundary; it is not an added robot or clearance limit.
        return 0. if depth <= self.tolerance*self.height_tolerance else depth
