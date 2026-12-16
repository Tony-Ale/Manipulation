"""Procedural task geometry shared by physics, grasping and policy observations.

MuJoCo collides convex meshes: cup walls are separate convex sectors, not one
concave mesh whose convex hull would fill the opening. All lengths are metres.
https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-mesh
"""

from dataclasses import dataclass
from itertools import product

from functools import cached_property

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist

from .config import require_keys


# Nominal sizes in metres. Field order fixes the order of seeded dimension draws.
NOMINAL_DIMENSIONS = {
    "carton": {"length": 0.128, "width": 0.089, "height": 0.040},
    "bottle": {"radius": 0.0375, "height": 0.135, "neck_radius": 0.018, "neck_height": 0.0375},
    "cup": {"radius": 0.0375, "height": 0.090, "wall": 0.0045, "floor": 0.0045},
    "mug": {"radius": 0.0375, "height": 0.090, "wall": 0.0045, "floor": 0.0045,
            "handle_width": 0.027, "handle_height": 0.045, "handle_thickness": 0.009},
    "ball": {"radius": 0.050},
    "triangular_prism": {"length": 0.100, "width": 0.090, "height": 0.090},
    "l_block": {"length": 0.100, "width": 0.090, "height": 0.070, "thickness": 0.035},
    "t_block": {"length": 0.100, "width": 0.090, "height": 0.070, "thickness": 0.035},
    "hexagonal_prism": {"radius": 0.050, "height": 0.090},
}
DIMENSIONS = {kind: tuple(values) for kind, values in NOMINAL_DIMENSIONS.items()}


@dataclass
class Part:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    volume: float
    planes: np.ndarray


def convex_part(vertices):
    """Triangulate one convex collision component with outward surface normals."""
    vertices = np.asarray(vertices, dtype=float)
    try:
        hull = ConvexHull(vertices)
    except QhullError as error:
        raise ValueError("Object component is numerically degenerate; check dimensions") from error
    faces = hull.simplices.copy()
    triangles = vertices[faces]
    inward = np.einsum("ij,ij->i", np.cross(triangles[:, 1] - triangles[:, 0],
                                          triangles[:, 2] - triangles[:, 0]), hull.equations[:, :3]) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return Part(vertices, faces, hull.equations[:, :3], float(hull.volume), hull.equations.copy())


def box_part(size, centre=(0., 0., 0.)):
    return convex_part(np.array(list(product((-1., 1.), repeat=3))) * np.asarray(size) / 2 + centre)


def ring(radius, height, segments):
    angles = np.arange(segments) * (2 * np.pi / segments)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles),
                            np.full(segments, height)])


class ObjectGeometry:
    """A union of convex parts in a bottom-centred-height body frame.

The body's z=0 is halfway between its bottom and top, as in the original carton.
The mug handle may make the x bounds asymmetric; it does not shift this frame.
"""

    def __init__(self, kind, dimensions, segments):
        self.kind, self.dimensions = kind, dict(dimensions)
        validate_dimensions(kind, dimensions)
        if type(segments) is not int or segments < 8 or segments % 4:
            raise ValueError("objects.segments must be a multiple of four >=8")
        d = dimensions
        height = 2 * d["radius"] if kind == "ball" else d["height"]
        low, high = -height / 2, height / 2
        if kind == "carton":
            self.parts = [box_part([d["length"], d["width"], height])]
        elif kind in ("l_block", "t_block"):
            # Preserve the recesses by joining two non-overlapping convex bars.
            length, width, thickness = d['length'], d['width'], d['thickness']
            stem_x = (thickness-length)/2 if kind == "l_block" else 0.
            self.parts = [
                box_part([length, thickness, height], [0., (thickness-width)/2, 0.]),
                box_part([thickness, width-thickness, height],
                         [stem_x, thickness/2, 0.]),
            ]
        elif kind == "hexagonal_prism":
            self.parts = [convex_part(np.vstack([ring(d["radius"], low, 6),
                                                 ring(d["radius"], high, 6)]))]
        elif kind == "triangular_prism":
            # Extrude a triangular yz section along x; its rectangular base
            # rests on the table. Physics, normals and points share this mesh.
            self.parts = [convex_part([
                [x, y, z] for x in (-d["length"] / 2, d["length"] / 2)
                for y, z in ((-d["width"] / 2, low), (d["width"] / 2, low), (0., high))])]
        elif kind == "ball":
            # Surface mesh for geometric bounds only; physics and point samples
            # use the analytic sphere, independent of this tessellation.
            latitudes = np.linspace(-np.pi / 2, np.pi / 2, segments // 2 + 1)
            self.parts = [convex_part(np.vstack([
                ring(d["radius"] * np.cos(a), d["radius"] * np.sin(a), segments)
                for a in latitudes]))]
        elif kind == "bottle":
            shoulder = high - d["neck_height"]
            self.parts = [
                convex_part(np.vstack([ring(d["radius"], low, segments),
                                       ring(d["radius"], shoulder, segments)])),
                convex_part(np.vstack([ring(d["neck_radius"], shoulder, segments),
                                       ring(d["neck_radius"], high, segments)])),
            ]
        else:
            radius, inner = d["radius"], d["radius"] - d["wall"]
            self.parts = [convex_part(np.vstack([ring(radius, low, segments),
                                                ring(radius, low + d["floor"], segments)]))]
            outer_lo, outer_hi = ring(radius, low + d["floor"], segments), ring(radius, high, segments)
            inner_lo, inner_hi = ring(inner, low + d["floor"], segments), ring(inner, high, segments)
            for i in range(segments):
                j = (i + 1) % segments
                self.parts.append(convex_part(np.vstack([r[[i, j]] for r in
                                                          (outer_lo, outer_hi, inner_lo, inner_hi)])))
            if kind == "mug":
                # A rectangular loop is a declared procedural handle family.
                # Its horizontal bars overlap the wall and leave the cup hollow.
                t, width, opening = d["handle_thickness"], d["handle_width"], d["handle_height"]
                attach = np.sqrt(radius**2 - (t / 2)**2) - d["wall"] / 2
                length = radius + width + t - attach
                for z in (-(opening + t) / 2, (opening + t) / 2):
                    self.parts.append(box_part([length, t, t], [attach + length / 2, 0., z]))
                self.parts.append(box_part([t, t, opening], [radius + width + t / 2, 0., 0.]))
        self._reference_samples = {}
        self.vertices = np.vstack([p.vertices for p in self.parts])
        self.bounds = np.array([self.vertices.min(0), self.vertices.max(0)])
        self.size = self.bounds[1] - self.bounds[0]

    @cached_property
    def footprint_diameter(self):
        """Largest horizontal span across all upright yaw angles."""
        points = np.unique(self.vertices[:, :2], axis=0)
        return float(pdist(points).max())

    @cached_property
    def hull_vertices(self):
        """Vertices needed for linear half-space constraints under rigid motion."""
        return self.vertices[ConvexHull(self.vertices).vertices]

    def projected_bounds(self, rotation, centre):
        """Extents in a target frame, using the native radius for spheres."""
        if self.kind == "ball":
            radius = self.dimensions["radius"]
            return centre - radius, centre + radius
        vertices = self.vertices @ rotation.T + centre
        return vertices.min(axis=0), vertices.max(axis=0)

    @cached_property
    def _surface_distribution(self):
        """Return component triangles; point sampling removes covered portions."""
        triangles = np.vstack([p.vertices[p.faces] for p in self.parts])
        normals = np.vstack([p.normals for p in self.parts])
        areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                        triangles[:, 2] - triangles[:, 0]), axis=1) / 2
        return triangles, normals, areas / areas.sum()

    def sample_surface(self, count, seed=0):
        """Area-weighted surface samples with an isolated RNG; never training RNG."""
        if seed == 0:
            if count not in self._reference_samples:
                self._reference_samples[count] = self._sample_surface(count, seed)
            return tuple(a.copy() for a in self._reference_samples[count])
        return self._sample_surface(count, seed)

    def _sample_surface(self, count, seed):
        if self.kind == "ball":
            # Isotropic Gaussian directions are uniform on a sphere.
            normals = np.random.default_rng(seed).normal(size=(count, 3))
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            return self.dimensions["radius"] * normals, normals
        triangles, normals, probabilities = self._surface_distribution
        rng = np.random.default_rng(seed)
        planes = [p.planes for p in self.parts]
        epsilon = np.linalg.norm(self.size) * 1e-8  # Floating-point surface probe, not collision clearance.
        accepted, directions, remaining = [], [], count
        while remaining:
            indices = rng.choice(len(triangles), size=2 * remaining, p=probabilities)
            uv = rng.random((len(indices), 2))
            uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
            selected = triangles[indices]
            points = selected[:, 0] + uv[:, :1] * (selected[:, 1] - selected[:, 0]) + uv[:, 1:] * (selected[:, 2] - selected[:, 0])
            probes = points + epsilon * normals[indices]
            # A face point is hidden if its outward side lies inside any part.
            # Test each sampled point, not triangle centres: attachments can
            # cover only part of a face.
            exposed = np.ones(len(points), dtype=bool)
            for equations in planes:
                exposed &= ~np.all(probes @ equations[:, :3].T + equations[:, 3] <= 0., axis=1)
            chosen = np.flatnonzero(exposed)[:remaining]
            accepted.extend(points[chosen])
            directions.extend(normals[indices[chosen]])
            remaining -= len(chosen)
        return np.asarray(accepted), np.asarray(directions)

    def normal_at(self, point, part_index, *, direction=None, tolerance=0.):
        """Outward normal; resolve a shared edge against the contacting pad direction."""
        if self.kind == "ball":
            return point / np.linalg.norm(point)
        part = self.parts[part_index]
        distances = np.abs(np.einsum("ij,ij->i", point - part.vertices[part.faces[:, 0]], part.normals))
        if direction is None:
            return part.normals[np.argmin(distances)]
        adjacent = part.normals[distances <= distances.min()+tolerance]
        return adjacent[np.argmax(adjacent @ direction)]


def validate_dimensions(kind, dimensions):
    if kind not in DIMENSIONS:
        raise ValueError(f"Unknown object type: {kind}")
    require_keys(dimensions, " ".join(DIMENSIONS[kind]))
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0
           for v in dimensions.values()):
        raise ValueError("Object dimensions must be finite and positive")
    d = dimensions
    if kind in ('l_block', 't_block') and d['thickness'] >= min(d['length'], d['width']):
        raise ValueError('Block thickness must be smaller than both outer spans')
    if kind == "bottle" and (d["neck_radius"] > d["radius"] or d["neck_height"] >= d["height"]):
        raise ValueError("Bottle neck must fit its body radius and total height")
    if kind in ("cup", "mug") and (d["wall"] >= d["radius"] or d["floor"] >= d["height"]):
        raise ValueError("Cup must have a positive interior radius and depth")
    if kind == "mug" and (d["handle_height"] + 2 * d["handle_thickness"] > d["height"]
                           or d["handle_thickness"] >= 2 * d["radius"]):
        raise ValueError("Handle attachments must fit the mug body")


def variation_bounds(entry):
    """Return signed percentage bounds for a symmetric value or an explicit range."""
    value = entry["variation_percent"]
    if isinstance(value, dict):
        require_keys(value, "min max")
        low, high = value["min"], value["max"]
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        low, high = -value, value
    else:
        raise ValueError("variation_percent must be a nonnegative percentage or a min/max range")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v)
           for v in (low, high)) or not -100 < low <= high:
        raise ValueError("variation_percent requires -100 < min <= max")
    return low, high


def resolve_objects(settings):
    """Expand the public size range or validate the sampler's resolved per-shape limits."""
    if "variation_percent" in settings:
        require_keys(settings, "types segments variation_percent")
        low, high = variation_bounds(settings)
        settings = {"types": settings["types"], "segments": settings["segments"],
                    **{kind: {"dimensions": dims.copy(), "variation_percent": {"min": low, "max": high}}
                       for kind, dims in NOMINAL_DIMENSIONS.items()}}
    available = [kind for kind in DIMENSIONS if kind in settings]
    require_keys(settings, " ".join(("types", "segments", *available)))
    kinds = settings["types"]
    if not isinstance(kinds, list) or not kinds or len(set(kinds)) != len(kinds) or any(k not in available for k in kinds):
        raise ValueError("objects.types must be a nonempty list of distinct supported types")
    for kind in available:
        entry = settings[kind]
        require_keys(entry, "dimensions variation_percent")
        variation_bounds(entry)
        validate_dimensions(kind, entry["dimensions"])
    if type(settings["segments"]) is not int or settings["segments"] < 8 or settings["segments"] % 4:
        raise ValueError("objects.segments must be a multiple of four >=8")
    return settings


def geometry_from_case(config, case=None):
    """Resolve nominal or sampled geometry without a second source of dimensions."""
    objects = resolve_objects(config["objects"])
    kind = objects["types"][0] if case is None else case["object_type"]
    dimensions = objects[kind]["dimensions"] if case is None else case["object_dimensions"]
    return ObjectGeometry(kind, dimensions, objects["segments"])
