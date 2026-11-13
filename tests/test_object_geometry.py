"""Procedural solids, hollow collision geometry and reproducible size sampling."""

from copy import deepcopy

import mujoco
import numpy as np
import pytest

from environment.cases import sample_case
from environment.config import load_yaml
from environment.objects import ObjectGeometry, geometry_from_case
from environment.scene import Scene


@pytest.mark.parametrize("kind", ["carton", "bottle", "cup", "mug", "ball", "triangular_prism", "l_block"])
def test_geometry_physics_mass_and_sampling(kind):
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = [kind]
    case = sample_case(config, 96001)
    assert case == sample_case(config, 96001)
    scene = Scene(config, case)
    assert scene.model.body("carton").mass[0] == pytest.approx(case["carton_mass"])
    assert scene.observe()["relations"]["floor"]
    before = scene.data.qpos.copy()
    points, normals = scene.geometry.sample_surface(128)
    assert points.shape == normals.shape == (128, 3)
    assert np.isfinite(points).all()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
    assert np.all(points >= scene.geometry.bounds[0] - 1e-10)
    assert np.all(points <= scene.geometry.bounds[1] + 1e-10)
    np.testing.assert_array_equal(scene.data.qpos, before)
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
    for part in geometry.parts:
        planes = ConvexHull(part.vertices).equations
        assert not np.all(planes[:, :3] @ point + planes[:, 3] <= 1e-12)
    if kind == "mug":
        d = geometry.dimensions
        point = np.array([d["radius"] + d["handle_width"] / 2, 0., 0.])
        assert all(not np.all(ConvexHull(p.vertices).equations[:, :3] @ point
                             + ConvexHull(p.vertices).equations[:, 3] <= 1e-12)
                   for p in geometry.parts)
    points, normals = geometry.sample_surface(128)
    probes = points + np.linalg.norm(geometry.size) * 1e-8 * normals
    for part in geometry.parts:
        planes = ConvexHull(part.vertices).equations
        assert not np.any(np.all(probes @ planes[:, :3].T + planes[:, 3] <= 0., axis=1))


def test_prism_volume_and_compiled_centre_of_mass():
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["triangular_prism"]
    case = sample_case(config, 96001)
    scene = Scene(config, case)
    d = case["object_dimensions"]
    assert scene.geometry.parts[0].volume == pytest.approx(d["length"] * d["width"] * d["height"] / 2)
    # A uniform triangular section has its centroid one third above its base.
    np.testing.assert_allclose(scene.model.body("carton").ipos, [0., 0., -d["height"] / 6], atol=1e-8)
    points, normals = scene.geometry.sample_surface(128)
    np.testing.assert_allclose([scene.geometry.normal_at(p, 0) for p in points], normals, atol=1e-12)


def test_l_block_keeps_corner_empty_and_has_correct_mass_distribution():
    config = load_yaml('configs/environment.yaml')
    config['objects']['types'] = ['l_block']
    config['objects']['l_block']['variation_percent'] = 0
    scene = Scene(config, sample_case(config, 96001))
    geometry = scene.geometry
    d = geometry.dimensions
    volumes = np.array([d['length']*d['thickness']*d['height'],
                        d['thickness']*(d['width']-d['thickness'])*d['height']])
    np.testing.assert_allclose([p.volume for p in geometry.parts], volumes)
    centres = np.array([[0., (d['thickness']-d['width'])/2, 0.],
                        [(d['thickness']-d['length'])/2, d['thickness']/2, 0.]])
    np.testing.assert_allclose(scene.model.body('carton').ipos,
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


def test_percentage_zero_and_private_seed_stream():
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["carton"]
    config["objects"]["carton"]["variation_percent"] = 0
    before = np.random.get_state()
    a, b = sample_case(config, 12), sample_case(config, 13)
    assert a["object_dimensions"] == b["object_dimensions"] == config["objects"]["carton"]["dimensions"]
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_carton_seed_draw_order_preserved():
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["carton"]
    config["objects"]["carton"]["variation_percent"] = {"min": -10, "max": 10}
    # Independent reconstruction of the pre-extension first proposal.
    rng = np.random.default_rng(96001)
    expected = {}
    for field in ("carton_xy", "container_xy", "carton_size", "carton_mass", "sliding_friction"):
        bounds = (np.array([[.1152, .1408], [.0801, .0979], [.036, .044]])
                  if field == "carton_size" else np.asarray(config["variation"][field]))
        value = rng.uniform(bounds[..., 0], bounds[..., 1])
        if field.endswith("_xy"):
            value += config["scene"][field]
        expected[field] = value
    case = sample_case(config, 96001)
    assert case["sampling"]["attempts"] == 1
    for key, value in expected.items():
        np.testing.assert_allclose(case[key], value, atol=1e-16, rtol=0)


def test_type_sampling_has_all_enabled_types():
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["carton", "bottle", "cup", "mug", "ball"]
    cases = [sample_case(config, seed) for seed in range(50)]
    assert {case["object_type"] for case in cases} == set(config["objects"]["types"])
    for seed, case in enumerate(cases):
        index = int(np.random.default_rng(seed).integers(len(config["objects"]["types"])))
        assert case["object_type"] == config["objects"]["types"][index]


def test_invalid_hollow_geometry_and_oversized_domain_are_reported():
    config = load_yaml("configs/environment.yaml")
    dimensions = deepcopy(config["objects"]["cup"]["dimensions"])
    dimensions["wall"] = dimensions["radius"]
    with pytest.raises(ValueError, match="interior"):
        ObjectGeometry("cup", dimensions, 16)
    config["objects"]["carton"]["dimensions"].update(length=.5, width=.5)
    config["sampling"]["max_attempts"] = 2
    with pytest.raises(ValueError, match="No valid starting layout"):
        sample_case(config, 42)


def test_ball_uses_analytic_collision_inertia_and_surface():
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["ball"]
    scene = Scene(config, sample_case(config, 42))
    radius = scene.geometry.dimensions["radius"]
    body = scene.model.body("carton")
    geom = scene.model.geom(next(iter(scene.object_geoms)))
    assert geom.type[0] == mujoco.mjtGeom.mjGEOM_SPHERE
    assert geom.size[0] == pytest.approx(radius)
    np.testing.assert_allclose(body.inertia, np.full(3, 2 * body.mass[0] * radius**2 / 5))
    np.testing.assert_allclose(scene.geometry.size, np.full(3, 2 * radius))
    points, normals = scene.geometry.sample_surface(128, seed=123)
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), radius)
    np.testing.assert_allclose(normals, points / radius)
    np.testing.assert_array_equal(points, scene.geometry.sample_surface(128, seed=123)[0])
    np.testing.assert_allclose(scene.geometry.normal_at(points[0], 0), normals[0])


def test_ball_containment_and_placement_are_rotation_invariant():
    from scipy.spatial.transform import Rotation
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["ball"]
    scene = Scene(config)
    address = scene.model.joint("carton_free").qposadr[0]
    radius = scene.geometry.dimensions["radius"]
    scene.data.qpos[address:address + 3] = [*scene.parameters["container_xy"],
        scene.parameters["table_height"] + scene.parameters["wall_thickness"] + radius]
    scene.data.qpos[address + 3:address + 7] = Rotation.from_euler(
        "xyz", [85, 60, 35], degrees=True).as_quat(scalar_first=True)
    scene.data.qvel[:] = 0.
    mujoco.mj_forward(scene.model, scene.data)
    for _ in range(100):
        scene.step(scene.data.ctrl.copy())
    metrics = scene.metrics()
    assert metrics["placed"], metrics
    assert metrics["tilt_degrees"] == 0.
    # Exact spherical extent, including after arbitrary body-frame rotation.
    scene.data.qpos[address] = (scene.parameters["container_xy"][0]
        + scene.parameters["container_size"][0] / 2 - radius + 1e-6)
    mujoco.mj_forward(scene.model, scene.data)
    assert not scene.metrics()["inside"]


def test_multi_part_contact_force_aggregation_and_hollow_support():
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["mug"]
    scene = Scene(config)
    assert len(scene.object_geoms) > 1
    assert scene.observe()["forces"]["table"] > 0.
    assert not scene.unwanted_contact()  # Cup/table support is intended.
    # A tall mug may protrude above the rim; support and x/y containment matter.
    address = scene.model.joint("carton_free").qposadr[0]
    scene.data.qpos[address:address + 2] = scene.parameters["container_xy"]
    scene.data.qpos[address + 2] += scene.parameters["wall_thickness"]
    mujoco.mj_forward(scene.model, scene.data)
    for _ in range(20):
        scene.step(scene.data.ctrl.copy())
    assert scene.metrics()["inside"] and scene.metrics()["supported"]


def test_hand_obstacle_contact_and_physics_duration(monkeypatch):
    config = load_yaml("configs/environment.yaml")
    scene = Scene(config)
    palm = next(g for g in range(scene.model.ngeom)
                if scene.model.geom(g).name.startswith("right_hand_palm")
                and scene.model.geom_contype[g])
    # Test fixture only: recompile a table through the standing hand. Editing
    # static geom positions after compilation would leave MuJoCo's BVH stale.
    config["scene"]["table_xy"] = scene.data.geom_xpos[palm, :2].tolist()
    config["scene"]["table_height"] = float(scene.data.geom_xpos[palm, 2])
    scene = Scene(config)
    assert scene.unwanted_contact()
    # Independently check duration accounting at the configured physics period.
    monkeypatch.setattr(scene, "unwanted_contact", lambda: True)
    scene.step(scene.data.ctrl.copy())
    assert scene.unwanted_contact_seconds == pytest.approx(scene.config["controller_timestep"])
