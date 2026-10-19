"""The only owner of live physics, shared by controller evaluation and future RL."""

from itertools import product

import mujoco
import numpy as np

from .model import ARM_NAMES, HAND_NAMES, build_model, resolve_scene
from .config import require_keys


class Scene:
    def __init__(self, config, case=None):
        config = {key: value for key, value in config.items() if key != "run"}
        require_keys(config, "robot keyframe timestep controller_timestep contact_friction_tail scene variation evaluation sampling output viewer")
        require_keys(config["scene"], "table_height table_xy table_size carton_xy carton_size carton_mass carton_yaw_deg container_xy container_size wall_thickness sliding_friction")
        require_keys(config["variation"], "carton_xy container_xy carton_mass sliding_friction carton_size")
        require_keys(config["evaluation"], "upright_degrees linear_speed angular_speed settle_seconds stable_seconds")
        if not np.isfinite(list(config["evaluation"].values())).all() or min(config["evaluation"].values()) <= 0:
            raise ValueError("Evaluation settings must be positive and finite")
        self.config = config
        self.parameters = resolve_scene(config, case)
        self.model, self.home, self.xml = build_model(config, self.parameters)
        self.data = mujoco.MjData(self.model)
        self.arm_q = np.array([self.model.joint(n).qposadr[0] for n in ARM_NAMES])
        self.hand_q = np.array([self.model.joint(n).qposadr[0] for n in HAND_NAMES])
        self.arm_u = np.array([self.model.actuator(n).id for n in ARM_NAMES])
        self.hand_u = np.array([self.model.actuator(n).id for n in HAND_NAMES])
        self.reset()

    def reset(self):
        """Set the model's standing pose once; subsequent movement is actuator-only."""
        mujoco.mj_resetData(self.model, self.data)
        for name, angle in self.home.items():
            self.data.qpos[self.model.joint(name).qposadr[0]] = angle
            self.data.ctrl[self.model.actuator(name).id] = angle
        mujoco.mj_forward(self.model, self.data)

        # Resolve initially touching support through physics, not a distance rule.
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def pose(self, name):
        """Return a world-frame body pose, or the wrist's grasp-site pose."""
        pose = np.eye(4)
        if name == "grasp":
            index = self.model.site(name).id
            pose[:3, 3], pose[:3, :3] = self.data.site_xpos[index], self.data.site_xmat[index].reshape(3, 3)
        else:
            index = self.model.body(name).id
            pose[:3, 3], pose[:3, :3] = self.data.xpos[index], self.data.xmat[index].reshape(3, 3)
        return pose

    def step(self, command):
        """Apply joint actuator inputs; do not stop on drift, contact or task progress."""
        command = np.asarray(command, dtype=float)
        if command.shape != (self.model.nu,) or not np.isfinite(command).all():
            raise ValueError("Expected one finite input per actuator")
        limited = self.model.actuator_ctrllimited.astype(bool)
        self.data.ctrl[:] = command
        self.data.ctrl[limited] = np.clip(command[limited], self.model.actuator_ctrlrange[limited, 0], self.model.actuator_ctrlrange[limited, 1])
        for _ in range(round(self.config["controller_timestep"] / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
            if (not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                    or any(self.data.warning[i].number for i in (
                        mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                        mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL))):
                raise FloatingPointError("Invalid physics: this rollout cannot be scored")
        mujoco.mj_forward(self.model, self.data)

    def observe(self):
        """Read actual contacts and state; no invented contact-distance threshold."""
        contacts, forces = [], {}
        for index, contact in enumerate(self.data.contact):
            if contact.efc_address < 0:
                continue
            a, b = self.model.geom(contact.geom1).name, self.model.geom(contact.geom2).name
            contacts.append((a, b))
            if "carton_geom" in (a, b):
                wrench = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                other = b if a == "carton_geom" else a
                forces[other] = forces.get(other, 0.) + max(0., float(wrench[0]))
        touching = {b if a == "carton_geom" else a for a, b in contacts if "carton_geom" in (a, b)}
        return {"carton": self.pose("carton"), "container": self.pose("container"),
                "grasp": self.pose("grasp"), "contacts": contacts, "forces": forces,
                "relations": {"floor": "table" in touching,
                              "container": any(n.startswith("container_") for n in touching),
                              "grasp": any(n.startswith("right_hand_") for n in touching)}}

    def metrics(self):
        """Evaluate placement, separately from execution; thresholds live in YAML."""
        observation = self.observe()
        pose, scene = observation["carton"], self.parameters
        corners = np.array(list(product((-1, 1), repeat=3))) * np.asarray(scene["carton_size"]) / 2
        corners = corners @ pose[:3, :3].T + pose[:3, 3]
        inside = np.all(np.abs(corners[:, :2] - scene["container_xy"]) <= np.asarray(scene["container_size"][:2]) / 2)
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.model.body("carton").id, velocity, 0)
        tilt = float(np.degrees(np.arccos(np.clip(pose[2, 2], -1, 1))))
        result = {"inside": bool(inside), "supported": observation["forces"].get("container_floor", 0.) > 0,
                  "released": not observation["relations"]["grasp"], "tilt_degrees": tilt,
                  "linear_speed": float(np.linalg.norm(velocity[3:])), "angular_speed": float(np.linalg.norm(velocity[:3]))}
        criteria = self.config["evaluation"]
        result["placed"] = bool(result["inside"] and result["supported"] and result["released"]
                                and tilt <= criteria["upright_degrees"]
                                and result["linear_speed"] <= criteria["linear_speed"]
                                and result["angular_speed"] <= criteria["angular_speed"])
        return result
