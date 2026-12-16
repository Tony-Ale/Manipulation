"""Algorithm 1's RGB preparation stages, using the frozen reviewed observations."""

from copy import deepcopy
from functools import lru_cache
from dataclasses import dataclass
from itertools import groupby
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
    container_size: np.ndarray


def read_reference(path):
    """Load reviewed RGB poses. ORION uses FoundationPose; our frozen PnP/LK
    estimates and labelled PCHIP/SLERP gaps avoid rerunning heavy vision models.
    """
    reference = json.loads((ROOT / path).read_bytes())
    if reference["status"] != "frozen_simulation_reference" or reference["metric_valid"] is not False:
        raise ValueError("Expected the reviewed, explicitly provisional demonstration")
    return reference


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
    """Attach dense, bottom-centred motion to the selected contact keyframes."""
    by_frame = {graph["frame"]: graph for graph in reference["graphs"]}
    source_segments = {}
    for graph in reference["graphs"]:
        motion = next(node for node in graph["nodes"] if node["id"] == "motion")
        for run in motion["runs"]:
            for frame in range(run["start_frame"], run["end_frame"] + 1):
                source_segments[frame] = run["source_segment"]

    def provenance(frame):
        return frame["origin"], source_segments[frame["frame"]]

    graphs = [deepcopy(by_frame[frame]) for frame in keyframes]
    for index, graph in enumerate(graphs):
        start = graph["frame"]
        terminal = index == len(graphs) - 1
        end = start if terminal else keyframes[index + 1]
        frames = reference["frames"][start:end + 1]
        runs = []
        for (origin, segment), group in groupby(frames, key=provenance):
            samples = list(group)
            runs.append({"start_frame": samples[0]["frame"], "end_frame": samples[-1]["frame"],
                         "pose_available": True, "origin": origin, "source_segment": segment})
        motion = next(node for node in graph["nodes"] if node["id"] == "motion")
        motion.update(trajectory_source="demonstration.poses", reference_frame="approximate_container",
                      object_frame="carton_bottom_face_centre", frame_interval_inclusive=[start, end],
                      runs=runs, terminal=terminal, interpolation=(
                          "PCHIP translation and SLERP rotation across missing observations"
                          if any(run["origin"] == "pchip_slerp_inference" for run in runs) else "none"))
    return graphs


def prepare_demonstration(config):
    """Algorithm 1, explicitly ordered; preparation does not alter accepted data."""
    path = ROOT / config["demonstration"]
    stat = path.stat()
    return deepcopy(_prepared(path, stat.st_mtime_ns, stat.st_size))


@lru_cache(maxsize=1)
def _prepared(path, modified_ns, size):
    reference = read_reference(path)
    times, poses = extract_object_trajectory(reference)
    keyframes = select_keyframes(reference)
    graphs = build_object_graphs(reference, keyframes)
    return Demonstration(times, poses, graphs, {e["name"]: e for e in reference["events"]},
                         np.asarray(reference["container_dimensions_m"]))
