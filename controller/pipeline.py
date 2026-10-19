"""ORION Algorithm 2 (RGB), written in the order in which data flows."""

from dataclasses import dataclass

import numpy as np

from .demonstration.pipeline import prepare_demonstration
from .grasp import plan_grasp
from .warp import interpolate, warp
from .ik import InverseKinematics
from .reaching import plan_reaching
from environment.config import require_keys


def observe_scene(scene):
    """Read rollout poses. ORION localizes visually; this simulator exposes state."""
    return scene.observe()


def generate_live_graph(observation):
    """ORION Algorithm 2, line 3; simulator contacts replace visual contact inference."""
    return {"poses": {name: observation[name] for name in ("carton", "container", "grasp")},
            "relations": observation["relations"]}


def graph_matches(graph, live):
    """Match known contact edges; unknown demonstration relations remain unknown."""
    for edge in graph["edges"]:
        if edge["type"] == "contact" and "carton" in (edge["source"], edge["target"]):
            other = edge["target"] if edge["source"] == "carton" else edge["source"]
            if edge["contact"] is not None and live["relations"][other] != edge["contact"]:
                return False
    return True


def retrieve_graph_pair(demonstration, live):
    """ORION retrieves matching contact relations; this RGB plan has two keyframes.
    A missing match is reported as a planning mismatch, not a fabricated match.
    """
    source, goal = demonstration.graphs
    if not graph_matches(source, live):
        raise ValueError("Initial observation does not match the demonstration's starting graph")
    return source, goal


def establish_correspondence(pair, live):
    """ORION RGB uses poses and VLM object labels; our known identities replace VLM."""
    motion = next(node for node in pair[0]["nodes"] if node["type"] == "point")
    target = motion["object"]
    references = [node["id"] for node in pair[1]["nodes"] if node.get("id") == "container"]
    if target != "carton" or references != ["container"]:
        raise ValueError("Expected the supplied carton-into-container demonstration")
    return live["poses"][target], live["poses"][references[0]]


def find_rollout_boundaries(demonstration, objects, scene):
    """ORION RGB relative-pose correspondence, using bottom-centre object frames.
    Bottom-frame correspondence supports known size changes without replacing the
    demonstrated placement with a container centre or a floor-snapped destination.
    """
    carton, container = objects
    centre_from_bottom = np.eye(4)
    centre_from_bottom[2, 3] = -scene.parameters["carton_size"][2] / 2
    world_from_reference = container.copy()
    local_corner = np.array([-demonstration.container_size[0] / 2,
                             -demonstration.container_size[1] / 2, scene.parameters["wall_thickness"]])
    world_from_reference[:3, 3] += container[:3, :3] @ local_corner
    return carton @ centre_from_bottom, world_from_reference @ demonstration.poses[-1], centre_from_bottom


def predict_object_motion(demonstration, boundaries):
    """ORION Algorithms 3 and 4: endpoint-conditioned translation and rotation warp."""
    start, goal, centre_from_bottom = boundaries
    bottom_poses, report = warp(demonstration.poses, demonstration.times, start, goal)
    return bottom_poses @ np.linalg.inv(centre_from_bottom), report


def compute_hand_trajectory(object_poses, grasp):
    """ORION RGB Appendix A.2: one geometry-derived grasp transform; no Eq. 1 fit."""
    return object_poses @ grasp["object_to_hand"]


@dataclass
class Plan:
    demonstration: object
    object_poses: np.ndarray
    hand_poses: np.ndarray
    grasp: dict
    initial_hand: np.ndarray
    warp_report: dict
    reaching: object
    acquisition_pose: np.ndarray
    pregrasp_pose: np.ndarray


def prepare_controller(scene, config):
    """Preparation -> observation -> OOG pair -> correspondence -> warp -> grasp -> hand poses."""
    require_keys(config, "demonstration ik grasp reaching")
    require_keys(config["ik"], "solver position_cost orientation_cost posture_cost damping iterations position_tolerance orientation_tolerance joint_waypoint_step_rad")
    require_keys(config["grasp"], "closure_samples roll_samples")
    require_keys(config["reaching"], "seed iterations extension_rad collision_resolution_rad")
    reach = config["reaching"]
    if type(reach["seed"]) is not int or reach["seed"] < 0 or type(reach["iterations"]) is not int or reach["iterations"] < 1:
        raise ValueError("Reaching seed/iterations must be nonnegative/positive integers")
    if any(isinstance(reach[k], bool) or not isinstance(reach[k], (int, float)) or not np.isfinite(reach[k]) or reach[k] <= 0
           for k in ("extension_rad", "collision_resolution_rad")):
        raise ValueError("Reaching numerical resolutions must be positive and finite")
    for key, value in {**config["ik"], **config["grasp"]}.items():
        if key != "solver" and (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0):
            raise ValueError(f"Invalid numerical setting: {key}")
    for values, key in ((config["ik"], "iterations"), (config["grasp"], "closure_samples"), (config["grasp"], "roll_samples")):
        if type(values[key]) is not int or values[key] < 2:
            raise ValueError(f"{key} must be an integer >=2")
    demonstration = prepare_demonstration(config)
    observation = observe_scene(scene)
    live_graph = generate_live_graph(observation)
    graph_pair = retrieve_graph_pair(demonstration, live_graph)
    objects = establish_correspondence(graph_pair, live_graph)
    boundaries = find_rollout_boundaries(demonstration, objects, scene)
    object_motion, warp_report = predict_object_motion(demonstration, boundaries)
    grasp = plan_grasp(scene, config)
    hand_motion = compute_hand_trajectory(object_motion, grasp)
    acquisition = sample_pose(demonstration.times, hand_motion, demonstration.events["grasp"]["end_seconds"])
    # End reaching at the same time-indexed transform that carrying starts from.
    pregrasp = acquisition @ np.linalg.inv(grasp["pose"]) @ grasp["pregrasp"]
    reaching = plan_reaching(scene, pregrasp, grasp["opening"], config)
    _, pregrasp = reaching.sample(1.)  # Use achieved IK pose for a continuous join.
    return Plan(demonstration, object_motion, hand_motion, grasp, observation["grasp"], warp_report,
                reaching, acquisition, pregrasp)


def grip_status(time, events):
    """ORION adds grip information. Reviewed event windows replace hand inference."""
    grasp, release = events["grasp"], events["release"]
    closing = np.clip((time - grasp["start_seconds"]) / (grasp["end_seconds"] - grasp["start_seconds"]), 0, 1)
    opening = np.clip((time - release["start_seconds"]) / (release["end_seconds"] - release["start_seconds"]), 0, 1)
    return float(closing * (1 - opening))


def sample_hand_target(plan, time):
    """Sample transferred motion; Appendix B reaching/reset uses demo event times.
    Reaching follows a collision-checked joint path. Acquisition joins the exact
    transferred pose at grasp completion; no object-carry waypoint is inserted.
    """
    times, events = plan.demonstration.times, plan.demonstration.events
    grasp, release = events["grasp"], events["release"]
    if time < grasp["start_seconds"]:
        fraction = np.clip((time - times[0]) / (grasp["start_seconds"] - times[0]), 0, 1)
        return plan.reaching.sample(fraction)[1]
    if time < grasp["end_seconds"]:
        return interpolate(plan.pregrasp_pose, plan.acquisition_pose, grip_status(time, events))
    if time >= release["end_seconds"]:
        release_pose = sample_pose(times, plan.hand_poses, release["end_seconds"])
        fraction = np.clip((time - release["end_seconds"]) / (times[-1] - release["end_seconds"]), 0, 1)
        return interpolate(release_pose, plan.initial_hand, fraction)
    return sample_pose(times, plan.hand_poses, time)


def sample_pose(times, poses, time):
    """Interpolate adjacent measured-time poses, without temporal phase guards."""
    right = int(np.clip(np.searchsorted(times, time, side="right"), 1, len(times) - 1))
    fraction = float(np.clip((time - times[right - 1]) / (times[right] - times[right - 1]), 0, 1))
    return interpolate(poses[right - 1], poses[right], fraction)


def add_grip_information(scene, q, grasp, closure):
    """Algorithm 2, line 11: add grip commands through native joint actuators."""
    command = scene.data.ctrl.copy()
    command[scene.arm_u] = q[scene.arm_q]
    command[scene.hand_u] = grasp["opening"] + closure * (grasp["closing"] - grasp["opening"])
    return command


class Controller:
    """Small state holder; each tick visibly follows the paper's command pipeline."""

    def __init__(self, scene, config):
        self.scene = scene
        self.plan = prepare_controller(scene, config)
        self.ik = InverseKinematics(scene, config["ik"])

    def command(self, time):
        """Hand target -> IK -> grip information -> actuator command."""
        target = sample_hand_target(self.plan, time)
        start = self.plan.demonstration.times[0]
        grasp_start = self.plan.demonstration.events["grasp"]["start_seconds"]
        if time < grasp_start:
            joints, target = self.plan.reaching.sample((time - start) / (grasp_start - start))
            self.ik.configuration.update(joints)
        else:
            joints = self.ik.step(target)
        closure = grip_status(time, self.plan.demonstration.events)
        command = add_grip_information(self.scene, joints, self.plan.grasp, closure)
        return command, target
