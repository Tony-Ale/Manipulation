"""Native physics, reproducible scene variation and absence of task-stop guards."""

from copy import deepcopy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from environment.config import ROOT, load_yaml
from environment.model import ARM_NAMES, HAND_NAMES, build_model
from environment.scene import Scene
from environment.cases import sample_case, invalid_layout


@pytest.fixture
def config():
    return load_yaml("configs/environment.yaml")


def test_native_joint_actuator_and_mesh_properties(config):
    native = mujoco.MjModel.from_xml_path(str(ROOT / config["robot"]))
    scene = Scene(config)
    for name in ARM_NAMES + HAND_NAMES:
        a, b = native.joint(name).id, scene.model.joint(name).id
        for field in ("jnt_range", "jnt_limited", "jnt_actfrcrange", "jnt_actfrclimited"):
            np.testing.assert_array_equal(getattr(native, field)[a], getattr(scene.model, field)[b])
        a, b = native.actuator(name).id, scene.model.actuator(name).id
        for field in ("actuator_gainprm", "actuator_ctrlrange", "actuator_ctrllimited", "actuator_forcerange"):
            np.testing.assert_allclose(getattr(native, field)[a], getattr(scene.model, field)[b], atol=1e-8)
        # dampratio=1 is unchanged; MuJoCo derives different damping coefficients
        # when the base and inactive joints are fixed. Check the actual asset inputs.
        np.testing.assert_array_equal(native.actuator_biasprm[a, :2], scene.model.actuator_biasprm[b, :2])
        source_xml = ET.parse(ROOT / config["robot"]).getroot()
        scene_xml = ET.fromstring(scene.xml)
        assert source_xml.find(f"actuator/position[@name='{name}']").attrib == scene_xml.find(f"actuator/position[@name='{name}']").attrib
    assert source_xml.find("default/default/position").attrib == scene_xml.find("default/default/position").attrib
    for body in range(1, native.nbody):
        other = scene.model.body(native.body(body).name).id
        np.testing.assert_array_equal(native.body_mass[body], scene.model.body_mass[other])
        np.testing.assert_array_equal(native.body_inertia[body], scene.model.body_inertia[other])
        original = np.flatnonzero(native.geom_bodyid == body)
        current = np.flatnonzero(scene.model.geom_bodyid == other)
        for field in ("geom_friction", "geom_solref", "geom_solimp", "geom_contype", "geom_conaffinity"):
            np.testing.assert_array_equal(getattr(native, field)[original], getattr(scene.model, field)[current])


def test_size_mass_inertia_and_object_only_friction(config):
    case = sample_case(config, 42)
    case.update(carton_size=[.10, .075, .03], carton_mass=.08, sliding_friction=.7)
    scene = Scene(config, case)
    body, geom = scene.model.body("carton").id, scene.model.geom("carton_geom").id
    np.testing.assert_allclose(scene.model.geom_size[geom], np.array(case["carton_size"]) / 2)
    x, y, z = np.array(case["carton_size"]) ** 2
    np.testing.assert_allclose(scene.model.body_inertia[body], .08 / 12 * np.array([y + z, x + z, x + y]))
    assert scene.model.body_mass[body] == .08
    assert scene.model.geom_friction[geom, 0] == .7


def test_case_sampling_all_five_parameters(config):
    config["variation"]["carton_size"] = [[.10, .15], [.07, .10], [.03, .05]]
    first, repeat, other = sample_case(config, 12), sample_case(config, 12), sample_case(config, 13)
    assert first == repeat
    assert all(first[field] != other[field] for field in config["variation"])
    default = load_yaml("configs/environment.yaml")
    bounds = np.asarray(default["variation"]["carton_size"])
    nominal = np.asarray(default["scene"]["carton_size"])
    np.testing.assert_allclose(bounds[:, 0], nominal * .9)
    np.testing.assert_allclose(bounds[:, 1], nominal * 1.1)
    sampled = sample_case(default, 12)["carton_size"]
    assert np.all(sampled >= bounds[:, 0]) and np.all(sampled <= bounds[:, 1])


def test_scene_steps_despite_object_displacement_and_contacts(config):
    scene = Scene(config)
    address = scene.model.joint("carton_free").qposadr[0]
    scene.data.qpos[address] += .3  # Test fixture, not runtime object manipulation.
    mujoco.mj_forward(scene.model, scene.data)
    before = scene.data.time
    scene.step(scene.data.ctrl.copy())
    assert scene.data.time - before == pytest.approx(config["controller_timestep"])
    assert np.isfinite(scene.data.qpos).all()


def test_controls_obey_only_native_ranges(config):
    scene = Scene(config)
    scene.step(np.full(scene.model.nu, 100.))
    limited = scene.model.actuator_ctrllimited.astype(bool)
    assert np.all(scene.data.ctrl[limited] <= scene.model.actuator_ctrlrange[limited, 1])
    assert np.all(scene.data.ctrl[limited] >= scene.model.actuator_ctrlrange[limited, 0])
    for name in ARM_NAMES + HAND_NAMES:
        joint = scene.model.joint(name).id
        dof = scene.model.jnt_dofadr[joint]
        if scene.model.jnt_actfrclimited[joint]:
            lo, hi = scene.model.jnt_actfrcrange[joint]
            assert lo - 1e-9 <= scene.data.qfrc_actuator[dof] <= hi + 1e-9


@pytest.mark.parametrize("bad", [0, -1, float("nan")])
def test_invalid_scene_data_is_rejected(config, bad):
    config["scene"]["carton_mass"] = bad
    with pytest.raises(ValueError):
        Scene(config)


def test_unknown_settings_are_not_silently_ignored(config):
    config["invented_guard"] = .008
    with pytest.raises(ValueError):
        Scene(config)


@pytest.mark.parametrize("period", [0, -.01, .001, .003, float("nan")])
def test_controller_period_requires_whole_physics_steps(config, period):
    config["controller_timestep"] = period
    with pytest.raises(ValueError, match="controller_timestep"):
        Scene(config)


def test_obsolete_controller_period_name_is_rejected(config):
    config["control_dt"] = config.pop("controller_timestep")
    with pytest.raises(ValueError):
        Scene(config)


def test_sampler_conditions_on_geometry_and_records_rejections(config):
    proposals = [sample_case(config, seed) for seed in range(94001, 94041)]
    assert any(case["sampling"]["rejected"] for case in proposals)
    for case in proposals:
        assert invalid_layout(config["scene"], case) is None
        assert case["sampling"]["attempts"] == len(case["sampling"]["rejected"]) + 1
        for rejected in case["sampling"]["rejected"]:
            assert invalid_layout(config["scene"], rejected["case"]) == rejected["reason"]
    assert proposals[7] == sample_case(config, 94008)


def test_impossible_sampling_domain_is_reported(config):
    config["scene"]["carton_xy"] = config["scene"]["container_xy"].copy()
    config["sampling"]["max_attempts"] = 3
    with pytest.raises(ValueError, match="No valid starting layout in 3 proposals"):
        sample_case(config, 42)


@pytest.mark.parametrize("yaw", [0, 45, 90, 135])
def test_layout_geometry_uses_yaw_and_table_support(config, yaw):
    config["scene"]["carton_yaw_deg"] = yaw
    case = sample_case(config, 42)
    assert invalid_layout(config["scene"], case) is None
    case["carton_xy"] = case["container_xy"].copy()
    assert invalid_layout(config["scene"], case) == "carton_container_footprints_not_separated"
    case["carton_xy"] = [3., 3.]
    assert invalid_layout(config["scene"], case) == "carton_not_fully_supported_by_table"
