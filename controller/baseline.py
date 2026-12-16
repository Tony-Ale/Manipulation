"""ORION Algorithm 2 (RGB), written in the order in which data flows."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .demonstration.reference import prepare_demonstration
from .grasp_search import SupportedSearch
from .finger_pads import refinement_multiplier
from .warp import warp, PoseTrajectory
from .ik import arm_solver
from .reaching import ApproachRejected, approach_key, plan_reaching
from .release import ReleaseSequence
from .acquisition import GraspAcquisition
from environment.config import require_keys


def observe_scene(scene):
    """Read rollout poses. ORION localizes visually; this simulator exposes state."""
    return scene.observe()


def generate_live_graph(observation):
    """ORION Algorithm 2, line 3; simulator contacts replace visual contact inference."""
    return {"poses": {name: observation[name] for name in ("object", "container", "grasp")},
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
    # The recorded carton corresponds to whichever object was sampled in this scene.
    return live["poses"]["object"], live["poses"][references[0]]


def object_path_endpoints(demonstration, objects, scene):
    """ORION RGB relative-pose correspondence, using bottom-centre object frames.
    Bottom-frame correspondence supports known size changes without replacing the
    demonstrated placement with a container centre or a floor-snapped destination.
    """
    object_pose, container = objects
    centre_from_bottom = np.eye(4)
    centre_from_bottom[2, 3] = -scene.parameters["object_size"][2] / 2
    world_from_reference = container.copy()
    local_corner = np.array([-demonstration.container_size[0] / 2,
                             -demonstration.container_size[1] / 2, scene.parameters["wall_thickness"]])
    world_from_reference[:3, 3] += container[:3, :3] @ local_corner
    return object_pose @ centre_from_bottom, world_from_reference @ demonstration.poses[-1], centre_from_bottom


def adapt_object_path(demonstration, boundaries):
    """ORION Algorithms 3 and 4: endpoint-conditioned translation and rotation warp."""
    start, goal, centre_from_bottom = boundaries
    bottom_poses, report = warp(demonstration.poses, demonstration.times, start, goal)
    return bottom_poses @ np.linalg.inv(centre_from_bottom), report


def compute_hand_trajectory(object_poses, grasp):
    """ORION RGB Appendix A.2: one geometry-derived grasp transform; no Eq. 1 fit."""
    return object_poses @ grasp["object_to_hand"]


def transfer_carrying_motion(demonstration, object_motion, initial_pose):
    """Apply ORION's warp to the carrying segment after demonstrated closure.

    G1 acquisition is separate: close at the observed object before carrying it.
    Preserve the demonstrated endpoint and event times, not pre-contact pose drift.
    """
    end = demonstration.events["lift_off"]["start_seconds"]
    source = demonstration.times
    if not np.isfinite(end) or end >= source[-1]:
        raise ValueError("Carrying motion requires a lift-off before the final pose")
    object_motion = np.asarray(object_motion)
    first = np.searchsorted(source, end, side="left")
    times = np.r_[end, source[source > end]]
    poses = object_motion[first:].copy()
    # At a measured knot the original SLERP starts the next segment at zero.
    # Retain that quaternion normalization and the final segment's endpoint.
    if len(poses) > 1:
        rotations = Rotation.from_matrix(poses[:-1, :3, :3])
        poses[:-1, :3, :3] = (rotations * Rotation.identity()).as_matrix()
    poses[-1] = PoseTrajectory(source[-2:], object_motion[-2:]).sample(source[-1])
    if end != source[first]:
        left = max(0, first-1)
        boundary = PoseTrajectory(source[left:left+2], object_motion[left:left+2]).sample(end)
        poses = np.concatenate(([boundary], poses))
    poses, report = warp(poses, times, initial_pose, poses[-1])
    return times, poses, report


@dataclass
class BaselinePlan:
    demonstration: object
    motion_times: np.ndarray
    object_poses: np.ndarray
    hand_poses: np.ndarray
    grasp: dict
    warp_report: dict
    reaching: object
    acquisition_pose: np.ndarray
    approach_pose: np.ndarray

    def __post_init__(self):
        self.object_trajectory = PoseTrajectory(self.motion_times, self.object_poses)
        self.hand_trajectory = PoseTrajectory(self.motion_times, self.hand_poses)
        self.acquisition_trajectory = PoseTrajectory([0., 1.], [self.approach_pose, self.acquisition_pose])


def plan_baseline(scene, config):
    """Observation -> OOG correspondence -> warp -> grasp -> carrying -> hand -> approach."""
    require_keys(config, "demonstration ik grasp acquisition reaching release" +
                 (" unloaded_finger_correction" if "unloaded_finger_correction" in config else "") +
                 (" planning_checks" if "planning_checks" in config else "") +
                 (" analytical_placement_search" if "analytical_placement_search" in config else ""))
    if type(config.get('unloaded_finger_correction', False)) is not bool:
        raise ValueError('unloaded_finger_correction must be boolean')
    if type(config.get('planning_checks', True)) is not bool:
        raise ValueError('planning_checks must be a boolean')
    if type(config.get('analytical_placement_search', True)) is not bool:
        raise ValueError('analytical_placement_search must be a boolean')
    acquisition = config['acquisition']
    require_keys(acquisition, 'solver solver_tolerance')
    if acquisition['solver'] not in ('highs', 'highs-ds', 'highs-ipm'):
        raise ValueError('Unknown acquisition LP solver')
    tolerance = acquisition['solver_tolerance']
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Invalid acquisition setting: solver_tolerance')
    require_keys(config["ik"], "solver solver_recovery position_cost orientation_cost posture_cost damping iterations position_tolerance orientation_tolerance joint_waypoint_step_rad")
    recovery = config['ik']['solver_recovery']
    require_keys(recovery, 'ftol maxiter')
    if (isinstance(recovery['ftol'], bool) or not isinstance(recovery['ftol'], (int, float))
            or not np.isfinite(recovery['ftol']) or recovery['ftol'] <= 0
            or type(recovery['maxiter']) is not int or recovery['maxiter'] < 1):
        raise ValueError('IK recovery ftol/maxiter must be positive numerical settings')
    require_keys(config["grasp"], "method surface_points candidate_count closure_samples roll_samples thumb_samples contact_fraction_tolerance wrist_samples" +
                 (" refinement_level" if "refinement_level" in config['grasp'] else ""))
    refinement_multiplier(config['grasp'].get('refinement_level', 4))
    if type(config['grasp']['wrist_samples']) is not int or config['grasp']['wrist_samples'] < 1:
        raise ValueError('wrist_samples must be an integer >=1')
    if config["grasp"]["method"] not in ("cuboid", "surface"):
        raise ValueError("grasp.method must be cuboid or surface")
    if config["grasp"]["method"] == "cuboid" and scene.geometry.kind != "carton":
        raise ValueError("grasp.method=cuboid only supports cartons; select surface for other shapes")
    require_keys(config["reaching"], "seed iterations extension_rad collision_resolution_rad")
    require_keys(config["release"], "opening_resolution_rad sequence_samples")
    if type(config['release']['sequence_samples']) is not int or config['release']['sequence_samples'] < 1:
        raise ValueError('release.sequence_samples must be an integer >=1')
    reach = config["reaching"]
    if type(reach["seed"]) is not int or reach["seed"] < 0 or type(reach["iterations"]) is not int or reach["iterations"] < 1:
        raise ValueError("Reaching seed/iterations must be nonnegative/positive integers")
    if any(isinstance(reach[k], bool) or not isinstance(reach[k], (int, float)) or not np.isfinite(reach[k]) or reach[k] <= 0
           for k in ("extension_rad", "collision_resolution_rad")):
        raise ValueError("Reaching numerical resolutions must be positive and finite")
    for key, value in {**config["ik"], **config["grasp"], **config["release"]}.items():
        if key not in ("solver", "solver_recovery", "method") and (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0):
            raise ValueError(f"Invalid numerical setting: {key}")
    for values, key in ((config["ik"], "iterations"), (config["grasp"], "closure_samples"),
                        (config["grasp"], "roll_samples"), (config["grasp"], "thumb_samples"),
                        (config["grasp"], "surface_points"), (config["grasp"], "candidate_count")):
        if type(values[key]) is not int or values[key] < 2:
            raise ValueError(f"{key} must be an integer >=2")
    demonstration = prepare_demonstration(config)
    if demonstration.times[-1] <= demonstration.events["release"]["end_seconds"]:
        raise ValueError("Demonstration must include a post-release interval for withdrawal")
    observation = observe_scene(scene)
    live_graph = generate_live_graph(observation)
    graph_pair = retrieve_graph_pair(demonstration, live_graph)
    objects = establish_correspondence(graph_pair, live_graph)
    boundaries = object_path_endpoints(demonstration, objects, scene)
    object_motion, warp_report = adapt_object_path(demonstration, boundaries)
    motion_times, object_motion, carrying_report = transfer_carrying_motion(
        demonstration, object_motion, scene.pose("object"))
    warp_report = {"scene_transfer": warp_report, "carrying_transfer": carrying_report}
    failed_approaches = {}

    def approach(grasp):
        # A deterministic rejection rules out only that exact reaching request.
        if failed_approaches:
            previous = failed_approaches.get(approach_key(scene, grasp))
            if previous is not None:
                raise ApproachRejected(previous)
        try:
            return plan_approach(scene, config, object_motion, grasp)
        except ApproachRejected as error:
            failed_approaches[approach_key(scene, grasp)] = str(error)
            raise

    grasp, solution = SupportedSearch(scene, config).select(approach)
    hand_motion, reaching, acquisition, approach_pose = solution
    return BaselinePlan(demonstration, motion_times, object_motion, hand_motion,
                        grasp, warp_report, reaching, acquisition, approach_pose)


def plan_approach(scene, config, object_motion, grasp):
    """Fit reaching and the same demonstrated carrying motion to one candidate grasp."""
    hand_motion = compute_hand_trajectory(object_motion, grasp)
    reaching = plan_reaching(scene, grasp['pregrasp'], grasp['opening'], config, goal=grasp['joints'])
    _, approach = reaching.sample(1.)
    return hand_motion, reaching, hand_motion[0], approach


def grip_status(time, events):
    """ORION adds grip information. Reviewed event windows replace hand inference."""
    grasp, release = events["grasp"], events["release"]
    closing = np.clip((time - grasp["start_seconds"]) / (grasp["end_seconds"] - grasp["start_seconds"]), 0, 1)
    opening = np.clip((time - release["start_seconds"]) / (release["end_seconds"] - release["start_seconds"]), 0, 1)
    return float(closing * (1 - opening))


def joint_command(scene, q, *, fingers=None):
    """Native position targets plus model-derived arm bias-force compensation.

    MuJoCo's qfrc_bias contains gravity/Coriolis forces. Converting that torque
    through native Kp preserves the model's damping and force/joint limits.
    """
    command = scene.data.ctrl.copy()
    command[scene.arm_u] = np.clip(q[scene.arm_q]+scene.data.qfrc_bias[scene.joint_v[:7]]/scene.arm_command_gain,
                                  *scene.arm_command_bounds)
    command[scene.hand_u] = q[scene.hand_q] if fingers is None else fingers
    return command


class BaselineController:
    """Execute the adapted demonstration and supply the nominal commands for PPO."""

    def __init__(self, scene, config, *, learned_force=False):
        self.scene = scene
        self.plan = plan_baseline(scene, config)
        if config.get('planning_checks', True):
            from .grasp_posture import choose_withdrawal_delay
            self.plan = choose_withdrawal_delay(scene, self.plan, config)
        if config.get('analytical_placement_search', True):
            from .placement import placement_search
            self.plan = placement_search(scene, self.plan, config)
        self.ik, self.arm_constraints = arm_solver(scene, config["ik"])
        self.release = None
        self.release_resolution = config["release"]["opening_resolution_rad"]
        self.acquisition = GraspAcquisition(scene, self.plan, config, learned_force=learned_force)
        self.source_time = float(self.plan.demonstration.times[0])
        self.target_object = scene.pose('object')

    def command(self, time):
        """Approach -> closure -> carrying/placement -> coordinated opening/retreat.

        ORION supplies placement; G1 contact-aware withdrawal is an adaptation.
        """
        lift = self.plan.demonstration.events['lift_off']['start_seconds']
        time = float(min(time, self.plan.demonstration.times[-1]))
        self.source_time = time
        self.target_object = (self.acquisition.initial_pose if time <= lift
                              else self.plan.object_trajectory.sample(time))
        release = self.plan.demonstration.events["release"]
        if time >= release['start_seconds']:
            if self.release is None:
                self.release = ReleaseSequence(self.scene, self.plan.grasp, self.ik.settings,
                    self.release_resolution, release['end_seconds']-release['start_seconds'],
                    self.plan.grasp['withdrawal_delay_fraction'], time-release['start_seconds'])
            joints, target = self.release.step()
            return joint_command(self.scene, joints), target
        start = self.plan.demonstration.times[0]
        grasp_start = self.plan.demonstration.events["grasp"]["start_seconds"]
        if time < grasp_start:
            joints, target = self.plan.reaching.sample((time - start) / (grasp_start - start))
            return joint_command(self.scene, joints), target
        if time < self.plan.demonstration.events['grasp']['end_seconds']:
            target = self.plan.acquisition_trajectory.sample(grip_status(time, self.plan.demonstration.events))
        elif time <= lift:
            target = self.plan.acquisition_pose
        else:
            target = self.plan.hand_trajectory.sample(time)
        # Solve from the measured robot, including the current finger geometry.
        self.ik.configuration.update(self.scene.data.qpos.copy())
        joints = self.ik.step(target, constraints=self.arm_constraints)
        return joint_command(self.scene, joints, fingers=self.acquisition.step(time)), target

    def feedback(self, command):
        """Refresh finger force feedback at physics rate; keep the nominal arm target."""
        events = self.plan.demonstration.events
        if events['grasp']['start_seconds'] <= self.source_time < events['release']['start_seconds']:
            command = command.copy()
            command[self.scene.hand_u] = self.acquisition.step(self.source_time)
        return command

    def feedback_required(self):
        """Only contact acquisition changes targets within a controller tick."""
        events = self.plan.demonstration.events
        return ((self.acquisition.learned_force or not self.acquisition.ready) and
                events['grasp']['start_seconds'] <= self.source_time < events['release']['start_seconds'])
