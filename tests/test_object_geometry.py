"""Procedural solids, hollow collision geometry and surface sampling."""

import numpy as np
import pytest

from environment.cases import sample_case
from environment.config import load_yaml
from environment.objects import ObjectGeometry, geometry_from_case
from environment.scene import Scene


@pytest.mark.parametrize("kind", ["carton", "bottle", "cup", "mug", "ball", "triangular_prism", "l_block",
                                  "t_block", "hexagonal_prism"])
def test_geometry_physics_mass_and_sampling(kind):
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = [kind]
    case = sample_case(config, 96001)
    scene = Scene(config, case)
    assert scene.model.body("object").mass[0] == pytest.approx(case["object_mass"])
    assert scene.observe()["relations"]["floor"]
    points, normals = scene.geometry.sample_surface(128)
    assert points.shape == normals.shape == (128, 3)
    assert np.isfinite(points).all()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
    assert np.all(points >= scene.geometry.bounds[0] - 1e-10)
    assert np.all(points <= scene.geometry.bounds[1] + 1e-10)
    for _ in range(5):
        scene.step(scene.data.ctrl.copy())
    assert np.isfinite(scene.data.qpos).all()


@pytest.mark.parametrize("kind", ["cup", "mug"])
def test_cup_opening_is_not_filled_by_a_convex_hull(kind):
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = [kind]
    geometry = geometry_from_case(config)
    from scipy.spatial import ConvexHull
    # The centre above the floor must lie outside every collision component.
    point = np.array([0., 0., 0.])
    hulls = [ConvexHull(part.vertices).equations for part in geometry.parts]
    for planes in hulls:
        assert not np.all(planes[:, :3] @ point + planes[:, 3] <= 1e-12)
    if kind == "mug":
        d = geometry.dimensions
        point = np.array([d["radius"] + d["handle_width"] / 2, 0., 0.])
        assert all(not np.all(planes[:, :3] @ point + planes[:, 3] <= 1e-12) for planes in hulls)
    points, normals = geometry.sample_surface(128)
    probes = points + np.linalg.norm(geometry.size) * 1e-8 * normals
    for planes in hulls:
        assert not np.any(np.all(probes @ planes[:, :3].T + planes[:, 3] <= 0., axis=1))


def test_prism_volume_and_compiled_centre_of_mass():
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["triangular_prism"]
    case = sample_case(config, 96001)
    scene = Scene(config, case)
    d = case["object_dimensions"]
    assert scene.geometry.parts[0].volume == pytest.approx(d["length"] * d["width"] * d["height"] / 2)
    # A uniform triangular section has its centroid one third above its base.
    np.testing.assert_allclose(scene.model.body("object").ipos, [0., 0., -d["height"] / 6], atol=1e-8)
    points, normals = scene.geometry.sample_surface(128)
    np.testing.assert_allclose([scene.geometry.normal_at(p, 0) for p in points], normals, atol=1e-12)


def test_l_block_keeps_corner_empty_and_has_correct_mass_distribution():
    config = load_yaml('configs/environment.yaml')
    config['objects']['types'] = ['l_block']
    config['objects']['variation_percent'] = 0
    scene = Scene(config, sample_case(config, 96001))
    geometry = scene.geometry
    d = geometry.dimensions
    volumes = np.array([d['length']*d['thickness']*d['height'],
                        d['thickness']*(d['width']-d['thickness'])*d['height']])
    np.testing.assert_allclose([p.volume for p in geometry.parts], volumes)
    centres = np.array([[0., (d['thickness']-d['width'])/2, 0.],
                        [(d['thickness']-d['length'])/2, d['thickness']/2, 0.]])
    np.testing.assert_allclose(scene.model.body('object').ipos,
                               np.average(centres, axis=0, weights=volumes), atol=1e-8)
    point = np.array([d['length']/2-d['thickness']/4,
                      d['width']/2-d['thickness']/4, 0.])
    assert all(not np.all(p.planes[:, :3] @ point+p.planes[:, 3] <= 1e-12)
               for p in geometry.parts)
    points, normals = geometry.sample_surface(512)
    probes = points+np.linalg.norm(geometry.size)*1e-8*normals
    for part in geometry.parts:
        assert not np.any(np.all(probes @ part.planes[:, :3].T+part.planes[:, 3] <= 0., axis=1))
    with pytest.raises(ValueError, match='thickness'):
        ObjectGeometry('l_block', {**d, 'thickness': d['width']}, 16)
