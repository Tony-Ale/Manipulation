"""Native robot physics, support contacts and measured placement success."""

from copy import deepcopy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from environment.cases import sample_case
from environment.config import ROOT, load_yaml
from environment.model import ARM_NAMES, HAND_NAMES
from environment.scene import Scene


@pytest.fixture
def config():
    return load_yaml("configs/environment.yaml")


def test_native_joint_actuator_and_mesh_properties(config):
    native = mujoco.MjModel.from_xml_path(str(ROOT / config["robot"]))
    scene = Scene(config)
    source_xml = ET.parse(ROOT / config["robot"]).getroot()
    scene_xml = ET.fromstring(scene.xml)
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


@pytest.mark.parametrize("kind", ["bottle", "cup", "triangular_prism", "l_block"])
def test_dropped_object_has_floor_support_not_underlying_table_contact(config, kind):
    """Physics fixture only: no controller or training reset places objects here."""
    config["objects"]["types"] = [kind]
    scene = Scene(config, sample_case(config, 42))
    data = mujoco.MjData(scene.model)
    for name, angle in scene.home.items():
        data.qpos[scene.model.joint(name).qposadr[0]] = angle
        data.ctrl[scene.model.actuator(name).id] = angle
    address = scene.model.joint("object_free").qposadr[0]
    parameters = scene.parameters
    data.qpos[address:address + 3] = [*parameters["container_xy"],
        parameters["table_height"] + parameters["wall_thickness"] + 1.5 * scene.geometry.size[2]]
    data.qpos[address + 3:address + 7] = [1., 0., 0., 0.]
    for _ in range(round(1. / config["timestep"])):
        mujoco.mj_step(scene.model, data)
    mujoco.mj_forward(scene.model, data)
    scene.data = data
    state = scene.observe()
    diagnostics = scene.observe(contact_details=True)
    assert diagnostics["forces"].get("container_floor", 0.) > 0.
    assert (state["relations"], state["support_force"]) == (diagnostics["relations"], diagnostics["support_force"])
    assert state['support_force'] > 0.
    assert not state["relations"]["floor"]


def placement_pose(scene):
    pose = scene.pose('container')
    pose[2, 3] += scene.parameters['wall_thickness']+scene.geometry.size[2]/2
    return pose


def test_measurement_rejects_overhang_held_motion_and_downward_support(config):
    config["objects"]["types"] = ["bottle"]
    case = sample_case(config, 42)
    scene = Scene(config, case)
    scene.data.qvel[:] = 0.
    mujoco.mj_forward(scene.model, scene.data)
    state = scene.observe()
    state['object'] = placement_pose(scene)
    state['support_force'] = 1.
    state['relations']['grasp'] = False
    assert scene.metrics(state)['placed']
    invalid = deepcopy(state)
    invalid['support_force'] = -1.
    assert not scene.metrics(invalid)['placed']
    invalid = deepcopy(state)
    invalid['relations']['grasp'] = True
    assert not scene.metrics(invalid)['released']
    invalid = deepcopy(state)
    # This edge clears the nominal container wall but overhangs the sampled opening.
    edge = (case['container_size'][0] + config['scene']['container_size'][0]) / 4
    invalid['object'][0, 3] += edge - scene.geometry.bounds[1, 0]
    assert not scene.metrics(invalid)['inside']
    scene.data.qvel[scene.model.joint('object_free').dofadr[0]] = 1.
    mujoco.mj_forward(scene.model, scene.data)
    assert not scene.metrics(state)['placed']
