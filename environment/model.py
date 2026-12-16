"""Compose the upstream G1 and task objects without changing robot dynamics."""

from copy import deepcopy
from functools import lru_cache
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .config import ROOT

ARM_NAMES = tuple(f"right_{name}_joint" for name in (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_roll", "wrist_pitch", "wrist_yaw"))
HAND_NAMES = tuple(f"right_hand_{name}_joint" for name in (
    "thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"))


def native_position_bounds(model, names):
    """Intersection of native joint and actuator input limits, in named order."""
    joints = [model.joint(name) for name in names]
    actuators = [model.actuator(name) for name in names]
    if not all(j.limited[0] and a.ctrllimited[0] for j, a in zip(joints, actuators)):
        raise ValueError("Residual targets require native joint and control ranges")
    lower = np.maximum([j.range[0] for j in joints], [a.ctrlrange[0] for a in actuators])
    upper = np.minimum([j.range[1] for j in joints], [a.ctrlrange[1] for a in actuators])
    if np.any(lower >= upper):
        raise ValueError("Native joint/control ranges have no usable intersection")
    return lower, upper

def numbers(values):
    """Serialize geometry without rounding away small contact dimensions."""
    return " ".join(format(float(value), ".17g") for value in values)


def resolve_scene(config, geometry, case=None):
    """Apply the sampled object and container parameters to the scene."""
    scene = deepcopy(config["scene"])
    scene["object_size"] = geometry.size.tolist()
    scene["object_type"] = geometry.kind
    scene["object_dimensions"] = geometry.dimensions
    if case is not None:
        for field in ("object_xy", "container_xy", "object_mass", "sliding_friction"):
            scene[field] = deepcopy(case[field])
        for field in ("object_yaw_deg", "container_size"):
            if field in case:
                scene[field] = deepcopy(case[field])
    for field, length in (("object_size", 3), ("container_size", 3), ("object_xy", 2),
                          ("container_xy", 2), ("table_size", 3), ("table_xy", 2)):
        value = np.asarray(scene[field], dtype=float)
        if value.shape != (length,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {field}")
        if "size" in field and np.any(value <= 0):
            raise ValueError(f"{field} must be positive")
    for field in ("object_mass", "wall_thickness", "table_height", "sliding_friction"):
        if not np.isfinite(scene[field]) or scene[field] <= 0:
            raise ValueError(f"{field} must be positive and finite")
    if not np.isfinite(scene["object_yaw_deg"]):
        raise ValueError("Object orientation must be finite")
    tail = np.asarray(config["contact_friction_tail"])
    if tail.shape != (2,) or not np.isfinite(tail).all() or np.any(tail < 0):
        raise ValueError("Torsional and rolling friction must be finite and nonnegative")
    return scene


@lru_cache(maxsize=1)
def robot_template(path, keyframe, modified_ns):
    """Prepare the fixed robot XML and home posture once per source revision."""
    upstream = mujoco.MjModel.from_xml_path(str(path))
    key = upstream.key(keyframe).qpos.copy()
    addresses = {upstream.joint(i).name: int(upstream.jnt_qposadr[i])
                 for i in range(upstream.njnt)}
    root = ET.parse(path).getroot()
    root.find("compiler").set("meshdir", str(path.parent / "assets"))
    root.remove(root.find("keyframe"))
    active = set(ARM_NAMES + HAND_NAMES)
    home = {name: float(key[addresses[name]]) for name in active}
    for body in root.findall(".//body"):
        for joint in list(body.findall("joint")) + list(body.findall("freejoint")):
            name = joint.get("name")
            if name in active:
                continue
            if joint.tag == "freejoint":
                body.set("pos", numbers(key[:3]))
                body.set("quat", numbers(key[3:7]))
            else:
                angle = key[addresses[name]]
                rotation = Rotation.from_quat(np.fromstring(body.get("quat", "1 0 0 0"), sep=" "), scalar_first=True)
                axis = np.fromstring(joint.get("axis", "0 0 1"), sep=" ")
                body.set("quat", numbers((rotation * Rotation.from_rotvec(axis * angle)).as_quat(scalar_first=True)))
            body.remove(joint)
    actuators = root.find("actuator")
    for actuator in list(actuators):
        if actuator.get("joint") not in active:
            actuators.remove(actuator)
    for body in root.findall(".//body"):
        for index, geom in enumerate(body.findall("geom")):
            geom.set("name", f"{body.get('name')}_geom_{index}")
            if geom.get("mesh") == "right_hand_palm_link":
                geom.set("name", f"right_hand_palm_geom_{index}")
    # A coordinate frame at the native wrist origin, not a tuned grasp offset.
    ET.SubElement(root.find(".//body[@name='right_wrist_yaw_link']"), "site", name="grasp", pos="0 0 0")
    return ET.tostring(root), home


def build_model(config, scene, geometry):
    """Compile a private scene around the robot prepared at its standing keyframe."""
    path = ROOT / config["robot"]
    xml, home = robot_template(path, config["keyframe"], path.stat().st_mtime_ns)
    root = ET.fromstring(xml)
    timestep, controller_timestep = config["timestep"], config["controller_timestep"]
    if (not np.isfinite([timestep, controller_timestep]).all() or timestep <= 0
            or controller_timestep < timestep or not np.isclose(
                controller_timestep / timestep, round(controller_timestep / timestep), rtol=0., atol=1e-9)):
        raise ValueError("controller_timestep must be a positive integer multiple of timestep")
    root.find("option").set("timestep", str(timestep))
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 0.1", rgba="0.2 0.23 0.25 1")
    table_size = np.asarray(scene["table_size"])
    ET.SubElement(world, "geom", name="table", type="box", size=numbers(table_size / 2),
                  pos=numbers([*scene["table_xy"], scene["table_height"] - table_size[2] / 2]), rgba="0.6 0.5 0.4 1")
    container_body = ET.SubElement(world, "body", name="container", pos=numbers([*scene["container_xy"], scene["table_height"]]))
    x, y, height = np.asarray(scene["container_size"]) / [2, 2, 1]
    t = scene["wall_thickness"]
    # Continue the floor only into already-solid table material. The exposed
    # geometry is unchanged, but a penetrating mesh cannot catch the underside
    # of a thin floor and acquire opposing floor/table contact normals.
    offset = np.abs(np.asarray(scene["container_xy"]) - scene["table_xy"])
    floor_bottom = (-table_size[2] if np.all(
        offset + [x + t, y + t] <= table_size[:2] / 2) else 0.)
    parts = {
        "container_floor": ((0, 0, (t + floor_bottom) / 2),
                            (x + t, y + t, (t - floor_bottom) / 2)),
        "container_x_low": ((-x - t / 2, 0, t + height / 2), (t / 2, y + t, height / 2)),
        "container_x_high": ((x + t / 2, 0, t + height / 2), (t / 2, y + t, height / 2)),
        "container_y_low": ((0, -y - t / 2, t + height / 2), (x, t / 2, height / 2)),
        "container_y_high": ((0, y + t / 2, t + height / 2), (x, t / 2, height / 2)),
    }
    for name, (position, size) in parts.items():
        ET.SubElement(container_body, "geom", name=name, type="box", pos=numbers(position), size=numbers(size), rgba="0.2 0.5 0.6 1")
    dimensions = np.asarray(scene["object_size"])
    object_body = ET.SubElement(world, "body", name="object",
                          pos=numbers([*scene["object_xy"], scene["table_height"] + dimensions[2] / 2]),
                          quat=numbers(Rotation.from_euler("z", scene["object_yaw_deg"], degrees=True).as_quat(scalar_first=True)))
    ET.SubElement(object_body, "freejoint", name="object_free")
    if scene["object_type"] == "carton":
        ET.SubElement(object_body, "geom", name="object_geom", type="box", size=numbers(dimensions / 2),
                      mass=str(scene["object_mass"]), rgba="0.9 0.55 0.15 1")
    elif scene["object_type"] == "ball":
        # Native sphere collisions and uniform-solid inertia are analytic.
        ET.SubElement(object_body, "geom", name="object_geom", type="sphere",
                      size=str(geometry.dimensions["radius"]),
                      mass=str(scene["object_mass"]), rgba="0.9 0.55 0.15 1")
    else:
        volume = sum(part.volume for part in geometry.parts)
        asset = root.find("asset")
        for i, part in enumerate(geometry.parts):
            name = f"object_part_{i}"
            ET.SubElement(asset, "mesh", name=name, vertex=numbers(part.vertices.ravel()),
                          face=" ".join(map(str, part.faces.ravel())))
            ET.SubElement(object_body, "geom", name=name, type="mesh", mesh=name,
                          mass=str(scene["object_mass"] * part.volume / volume), rgba="0.9 0.55 0.15 1")
    # Explicit friction belongs to task objects. Robot contact settings stay native.
    for geom in world.findall("geom") + list(container_body.findall("geom")) + list(object_body.findall("geom")):
        geom.set("friction", numbers([scene["sliding_friction"], *config["contact_friction_tail"]]))
    xml = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml), home.copy(), xml
