"""Algorithm 1's RGB preparation stages, using the frozen reviewed observations."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from environment.config import ROOT
from controller.warp import check_transform


@dataclass
class Demonstration:
    times: np.ndarray
    poses: np.ndarray
    graphs: list
    events: dict
    carton_size: np.ndarray
    container_size: np.ndarray
    source_hash: str


def load_observations(path):
    """Load reviewed RGB poses. ORION uses FoundationPose; our frozen PnP/LK
    estimates and labelled PCHIP/SLERP gaps avoid rerunning heavy vision models.
    """
    path = ROOT / path
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference["status"] != "frozen_simulation_reference" or reference["metric_valid"] is not False:
        raise ValueError("Expected the reviewed, explicitly provisional demonstration")
    return reference, hashlib.sha256(path.read_bytes()).hexdigest()


def extract_object_trajectory(reference):
    """Express poses at the cuboid's bottom-face centre for size correspondence.
    ORION RGB uses object poses; known cuboids replace estimated meshes here.
    This coordinate choice preserves observed floor clearance, never snaps it.
    """
    size = np.asarray(reference["carton_dimensions_m"])
    top_from_bottom = np.eye(4)
    top_from_bottom[:3, :3] = np.diag([1., -1., -1.])
    top_from_bottom[:3, 3] = [size[0] / 2, size[1] / 2, size[2]]
    times = np.array([frame["timestamp_seconds"] for frame in reference["frames"]])
    poses = np.array([check_transform(frame["T_reference_carton"]) @ top_from_bottom for frame in reference["frames"]])
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Demonstration timestamps must increase")
    return times, poses


def select_keyframes(reference):
    """Use first/last frames, the RGB simplification described in ORION Section 4.2."""
    return [0, len(reference["frames"]) - 1]


def build_object_graphs(reference, keyframes):
    """Reuse annotated object/contact nodes; ORION derives these with vision.
    Retain unknown relations and one 6-DoF motion node, rather than invent clouds.
    """
    by_frame = {graph["frame"]: graph for graph in reference["graphs"]}
    graphs = [deepcopy(by_frame[frame]) for frame in keyframes]
    for node in graphs[0]["nodes"]:
        if node["type"] == "point":
            node["frame_interval_inclusive"] = keyframes.copy()
            node["trajectory_source"] = "demonstration.poses"
    return graphs


def prepare_demonstration(config):
    """Algorithm 1, explicitly ordered; preparation does not alter accepted data."""
    observations, digest = load_observations(config["demonstration"])
    times, poses = extract_object_trajectory(observations)
    keyframes = select_keyframes(observations)
    graphs = build_object_graphs(observations, keyframes)
    return Demonstration(times, poses, graphs, {e["name"]: e for e in observations["events"]},
                         np.asarray(observations["carton_dimensions_m"]),
                         np.asarray(observations["container_dimensions_m"]), digest)
