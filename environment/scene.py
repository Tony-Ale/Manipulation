"""The only owner of live physics, shared by controller evaluation and future RL."""

import mujoco
import numpy as np

from .model import ARM_NAMES, HAND_NAMES, build_model, resolve_scene, native_position_bounds
from .config import environment_fields, require_keys
from .objects import geometry_from_case


def object_bounds(scene, container, pose):
    """Object extents along the container axes, in metres."""
    rotation = container[:3, :3].T
    centre = rotation @ (pose[:3, 3] - container[:3, 3])
    return scene.geometry.projected_bounds(rotation @ pose[:3, :3], centre)


def placement_ready(metrics, criteria):
    """Supported, contained, upright and slow; release itself is checked separately."""
    return bool(metrics['inside'] and metrics['supported']
                and metrics['tilt_degrees'] <= criteria['upright_degrees']
                and metrics['linear_speed'] <= criteria['linear_speed']
                and metrics['angular_speed'] <= criteria['angular_speed'])


class Scene:
    def __init__(self, config, case=None, *, geometry=None):
        config = {key: value for key, value in environment_fields(config).items() if key != "run"}
        require_keys(config, "robot keyframe timestep controller_timestep contact_friction_tail scene objects variation evaluation sampling output viewer"
                     + (" scene_variation" if "scene_variation" in config else ""))
        require_keys(config["scene"], "table_height table_xy table_size object_xy object_mass object_yaw_deg container_xy container_size wall_thickness sliding_friction")
        require_keys(config["variation"], "object_xy container_xy object_mass sliding_friction")
        require_keys(config["evaluation"], "upright_degrees linear_speed angular_speed stable_seconds")
        if not np.isfinite(list(config["evaluation"].values())).all() or min(config["evaluation"].values()) <= 0:
            raise ValueError("Evaluation settings must be positive and finite")
        self.config = config
        self.geometry = geometry if geometry is not None else geometry_from_case(config, case)
        self.parameters = resolve_scene(config, self.geometry, case)
        self.model, self.home, self.xml = build_model(config, self.parameters, self.geometry)
        self.data = mujoco.MjData(self.model)
        self.arm_q = np.array([self.model.joint(n).qposadr[0] for n in ARM_NAMES])
        self.hand_q = np.array([self.model.joint(n).qposadr[0] for n in HAND_NAMES])
        self.arm_u = np.array([self.model.actuator(n).id for n in ARM_NAMES])
        self.hand_u = np.array([self.model.actuator(n).id for n in HAND_NAMES])
        self.arm_command_gain = self.model.actuator_gainprm[self.arm_u, 0].copy()
        self.arm_command_bounds = native_position_bounds(self.model, ARM_NAMES)
        self.object_geoms = set(np.flatnonzero(self.model.geom_bodyid == self.model.body("object").id))
        self.geom_names = tuple(self.model.geom(g).name for g in range(self.model.ngeom))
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
        """Apply the supplied command first, then refresh feedback after each physics step."""
        self._set_control(command)
        self.unwanted_contact_seconds = 0.
        for _ in range(round(self.config["controller_timestep"] / self.model.opt.timestep)):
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

    def observe(self, *, contact_details=False):
        """Read contact relations and floor support; raw contacts are optional diagnostics."""
        if contact_details:
            contacts, forces = [], {}
        floor = container = grasp = False
        support_force = 0.
        up = self.data.xmat[self.body_ids['container']].reshape(3, 3)[:, 2]
        wrench = np.empty(6)
        for index, contact in enumerate(self.data.contact):
            if contact.efc_address < 0:
                continue
            a, b = contact.geom1, contact.geom2
            if contact_details:
                contacts.append((self.geom_names[a], self.geom_names[b]))
            if a in self.object_geoms:
                other = self.geom_names[b]
            elif b in self.object_geoms:
                other = self.geom_names[a]
            else:
                continue
            floor = floor or other == "table"
            container = container or other.startswith("container_")
            grasp = grasp or other.startswith("right_hand_")
            if other != "container_floor" and not contact_details:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            normal_force = max(0., float(wrench[0]))
            if contact_details:
                forces[other] = forces.get(other, 0.) + normal_force
            if other == "container_floor":
                # Contact normals point geom1 -> geom2. Count only upward floor load.
                sign = 1. if b in self.object_geoms else -1.
                support_force += normal_force * sign * float(contact.frame[:3] @ up)
        state = {"object": self.pose("object"), "container": self.pose("container"),
                 "grasp": self.pose("grasp"), "support_force": support_force,
                 "relations": {"floor": floor, "container": container, "grasp": grasp}}
        if contact_details:
            state.update(contacts=contacts, forces=forces)
        return state

    def metrics(self, observation=None):
        """Evaluate placement, separately from execution; thresholds live in YAML."""
        if observation is None:
            observation = self.observe()
        return self.measure(observation)[0]

    def measure(self, observation):
        """Read placement metrics, container-frame bounds and world velocity at one state."""
        pose, container = observation["object"], observation["container"]
        bounds = object_bounds(self, container, pose)
        half = np.asarray(self.parameters["container_size"][:2]) / 2
        inside = np.all(bounds[0][:2] >= -half) and np.all(bounds[1][:2] <= half)
        velocity = self.object_velocity()
        relative = container[:3, :3].T @ pose[:3, :3]
        tilt = float(np.degrees(np.arccos(np.clip(relative[2, 2], -1, 1))))
        if self.geometry.kind == "ball":
            tilt = 0.  # A uniform sphere has no upright direction.
        result = {"inside": bool(inside), "supported": observation['support_force'] > 0,
                  "released": not observation["relations"]["grasp"], "tilt_degrees": tilt,
                  "linear_speed": float(np.linalg.norm(velocity[3:])), "angular_speed": float(np.linalg.norm(velocity[:3]))}
        criteria = self.config["evaluation"]
        result["placed"] = bool(result['released'] and placement_ready(result, criteria))
        return result, bounds, velocity

    def object_velocity(self):
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.body_ids["object"], velocity, 0)
        return velocity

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
