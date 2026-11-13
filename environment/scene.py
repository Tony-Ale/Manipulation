"""The only owner of live physics, shared by controller evaluation and future RL."""

import mujoco
import numpy as np

from .model import ARM_NAMES, HAND_NAMES, build_model, resolve_scene, native_position_bounds
from .config import require_keys
from .objects import geometry_from_case


def thumb_and_finger_contact(observation):
    """Positive native thumb and index/middle forces; not a force-closure proof."""
    touching = {name for name, force in observation["forces"].items() if force > 0}
    thumb = any(name.startswith("right_hand_thumb_") for name in touching)
    finger = any(name.startswith(("right_hand_index_", "right_hand_middle_")) for name in touching)
    return bool(thumb and finger)


def placement_ready(metrics, criteria):
    """Supported, contained, upright and slow; release itself is checked separately."""
    return bool(metrics['inside'] and metrics['supported']
                and metrics['tilt_degrees'] <= criteria['upright_degrees']
                and metrics['linear_speed'] <= criteria['linear_speed']
                and metrics['angular_speed'] <= criteria['angular_speed'])


class Scene:
    def __init__(self, config, case=None):
        config = {key: value for key, value in config.items() if key != "run"}
        require_keys(config, "robot keyframe timestep controller_timestep contact_friction_tail scene objects variation evaluation sampling output viewer")
        require_keys(config["scene"], "table_height table_xy table_size carton_xy carton_mass carton_yaw_deg container_xy container_size wall_thickness sliding_friction")
        require_keys(config["variation"], "carton_xy container_xy carton_mass sliding_friction")
        require_keys(config["evaluation"], "upright_degrees linear_speed angular_speed settle_seconds stable_seconds")
        if not np.isfinite(list(config["evaluation"].values())).all() or min(config["evaluation"].values()) <= 0:
            raise ValueError("Evaluation settings must be positive and finite")
        self.config = config
        self.geometry = geometry_from_case(config, case)
        self.parameters = resolve_scene(config, self.geometry, case)
        self.model, self.home, self.xml = build_model(config, self.parameters, self.geometry)
        self.data = mujoco.MjData(self.model)
        self.arm_q = np.array([self.model.joint(n).qposadr[0] for n in ARM_NAMES])
        self.hand_q = np.array([self.model.joint(n).qposadr[0] for n in HAND_NAMES])
        self.arm_u = np.array([self.model.actuator(n).id for n in ARM_NAMES])
        self.hand_u = np.array([self.model.actuator(n).id for n in HAND_NAMES])
        self.arm_command_gain = self.model.actuator_gainprm[self.arm_u, 0].copy()
        self.arm_command_bounds = native_position_bounds(self.model, ARM_NAMES)
        self.object_geoms = set(np.flatnonzero(self.model.geom_bodyid == self.model.body("carton").id))
        self.geom_names = tuple(self.model.geom(g).name for g in range(self.model.ngeom))
        self.object_names = {self.geom_names[g] for g in self.object_geoms}
        self.body_ids = {self.model.body(b).name: b for b in range(self.model.nbody)}
        self.grasp_site = self.model.site("grasp").id
        self.joint_q = np.r_[self.arm_q, self.hand_q]
        self.joint_v = np.array([self.model.joint(n).dofadr[0] for n in ARM_NAMES + HAND_NAMES])
        self.hand_geoms = {g for g, name in enumerate(self.geom_names)
                           if name.startswith(("right_hand_", "right_wrist_yaw_link"))}
        self.obstacle_geoms = tuple(g for g, name in enumerate(self.geom_names)
                                   if name == "table" or name.startswith("container_"))
        # Index the small set of relevant pairs before calling contactForce;
        # most native contacts are object/support, not unwanted hand contact.
        self._unwanted_pairs = np.zeros((self.model.ngeom, self.model.ngeom), dtype=bool)
        self._unwanted_pairs[np.ix_(list(self.hand_geoms), self.obstacle_geoms)] = True
        self._unwanted_pairs |= self._unwanted_pairs.T
        self.finger_geoms = {
            part: tuple(g for g, name in enumerate(self.geom_names)
                        if name.startswith("right_hand_" + part)
                        and (self.model.geom_contype[g] or self.model.geom_conaffinity[g]))
            for part in ("palm", "thumb", "index", "middle")}
        self.unwanted_contact_seconds = 0.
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
            index = self.grasp_site
            pose[:3, 3], pose[:3, :3] = self.data.site_xpos[index], self.data.site_xmat[index].reshape(3, 3)
        else:
            index = self.body_ids[name]
            pose[:3, 3], pose[:3, :3] = self.data.xpos[index], self.data.xmat[index].reshape(3, 3)
        return pose

    def _set_control(self, command):
        """Validate and apply native-bounded inputs for either control mode."""
        command = np.asarray(command, dtype=float)
        if command.shape != (self.model.nu,) or not np.isfinite(command).all():
            raise ValueError("Expected one finite input per actuator")
        limited = self.model.actuator_ctrllimited.astype(bool)
        self.data.ctrl[:] = command
        self.data.ctrl[limited] = np.clip(command[limited], self.model.actuator_ctrlrange[limited, 0], self.model.actuator_ctrlrange[limited, 1])

    def step(self, command, *, feedback=None):
        """Advance one controller tick, optionally refreshing inputs at physics rate.

        Feedback returns actuator targets; the same native validation/clipping is
        always applied. With no feedback, ordinary held-target physics is unchanged.
        """
        self._set_control(command)
        self.unwanted_contact_seconds = 0.
        for _ in range(round(self.config["controller_timestep"] / self.model.opt.timestep)):
            if feedback is not None:
                self._set_control(feedback())
            mujoco.mj_step(self.model, self.data)
            # Integrate actual contact time at physics resolution, not PPO rate.
            if self.unwanted_contact():
                self.unwanted_contact_seconds += self.model.opt.timestep
            if (not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                    or any(self.data.warning[i].number for i in (
                        mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                        mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL))):
                raise FloatingPointError("Invalid physics: this rollout cannot be scored")
        if feedback is not None:
            self._set_control(feedback())
        mujoco.mj_forward(self.model, self.data)

    def observe(self):
        """Read actual contacts and state; no invented contact-distance threshold."""
        contacts, forces = [], {}
        support_force = 0.
        up = self.data.xmat[self.body_ids['container']].reshape(3, 3)[:, 2]
        for index, contact in enumerate(self.data.contact):
            if contact.efc_address < 0:
                continue
            a, b = self.geom_names[contact.geom1], self.geom_names[contact.geom2]
            contacts.append((a, b))
            if contact.geom1 in self.object_geoms or contact.geom2 in self.object_geoms:
                wrench = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                other = b if contact.geom1 in self.object_geoms else a
                forces[other] = forces.get(other, 0.) + max(0., float(wrench[0]))
                if other == 'container_floor':
                    # Contact normals point geom1 -> geom2. Only an upward
                    # floor load supports the object; underside/side impacts do not.
                    sign = 1. if contact.geom2 in self.object_geoms else -1.
                    support_force += max(0., float(wrench[0])) * sign * float(contact.frame[:3] @ up)
        object_names = self.object_names
        touching = {b if a in object_names else a for a, b in contacts if a in object_names or b in object_names}
        return {"carton": self.pose("carton"), "container": self.pose("container"),
                "grasp": self.pose("grasp"), "contacts": contacts, "forces": forces,
                "support_force": support_force,
                "relations": {"floor": "table" in touching,
                              "container": any(n.startswith("container_") for n in touching),
                              "grasp": any(n.startswith("right_hand_") for n in touching)}}

    def metrics(self, observation=None):
        """Evaluate placement, separately from execution; thresholds live in YAML."""
        if observation is None:
            observation = self.observe()
        pose, scene = observation["carton"], self.parameters
        corners = self.geometry.vertices
        container = observation['container']
        relative = np.linalg.inv(container) @ pose
        corners = corners @ relative[:3, :3].T + relative[:3, 3]
        inside = np.all(np.abs(corners[:, :2]) <= np.asarray(scene["container_size"][:2]) / 2)
        if self.geometry.kind == "ball":
            # Sphere extents are independent of its arbitrary body orientation.
            inside = np.all(np.abs(relative[:2, 3])
                            + self.geometry.dimensions["radius"] <= np.asarray(scene["container_size"][:2]) / 2)
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.body_ids["carton"], velocity, 0)
        tilt = float(np.degrees(np.arccos(np.clip(relative[2, 2], -1, 1))))
        if self.geometry.kind == "ball":
            tilt = 0.  # A uniform sphere has no upright direction.
        result = {"inside": bool(inside), "supported": observation['support_force'] > 0,
                  "released": not observation["relations"]["grasp"], "tilt_degrees": tilt,
                  "linear_speed": float(np.linalg.norm(velocity[3:])), "angular_speed": float(np.linalg.norm(velocity[:3]))}
        criteria = self.config["evaluation"]
        result["placed"] = bool(result['released'] and placement_ready(result, criteria))
        return result

    def unwanted_contact(self):
        """Positive-force hand/wrist contact with table/container, never object support."""
        contacts = self.data.contact
        pairs = contacts.geom
        indices = np.flatnonzero((contacts.efc_address >= 0)
                                 & self._unwanted_pairs[pairs[:, 0], pairs[:, 1]])
        force = np.empty(6)
        for index in indices:
            mujoco.mj_contactForce(self.model, self.data, int(index), force)
            if force[0] > 0:
                return True
        return False
