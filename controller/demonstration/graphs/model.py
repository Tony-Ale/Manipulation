"""Small, explicit geometry and timeline helpers; no learned graph machinery."""

from itertools import combinations

import cv2
import numpy as np

from controller.demonstration.reconstruction.pose import pose_segments, serial_pose


STATES = ("floor_rest", "grasped_on_floor", "held", "placed_held", "released")
TRANSITIONS = ("grasp", "lift_off", "placement", "release")
CONTACT_NODES = ("carton", "container", "floor", "grasp")


def contact_edges(state):
    """Return all six undirected pairs. None means unknown, never 'no contact'."""
    floor, container, hand = {
        "floor_rest": (True, False, False),
        "grasp": (True, False, None),
        "grasped_on_floor": (True, False, True),
        "lift_off": (None, False, True),
        "held": (False, False, True),
        "placement": (False, None, True),
        "placed_held": (False, True, True),
        "release": (False, True, None),
        "released": (False, True, False),
    }[state]
    values = {frozenset(pair): value for pair, value in (
        (("carton", "floor"), floor), (("carton", "container"), container),
        (("carton", "grasp"), hand), (("container", "floor"), True))}
    edges = []
    for first, second in combinations(CONTACT_NODES, 2):
        value = values.get(frozenset((first, second)))
        # RGB suggests these relationships but does not measure contact force.
        edges.append({"source": first, "target": second, "type": "contact",
                      "contact": value,
                      "evidence_kind": ("static_scene_assumption" if {first, second} == {"container", "floor"}
                                        else "unknown" if value is None else "visual_inference")})
    return edges


def timeline(events, rows):
    """Partition every source frame into stable states and uncertain transitions."""
    names = [event["name"] for event in events]
    if len(set(names)) != len(names) or set(names) != set(TRANSITIONS) | {"transport"}:
        raise ValueError("Expected unique grasp, lift_off, transport, placement and release events")
    by_name = {event["name"]: event for event in events}
    for event in events:
        start, end = event["start_frame"], event["end_frame"]
        if (type(start) is not int or type(end) is not int
                or not 0 <= start <= end < len(rows) or not event["evidence"]):
            raise ValueError("Invalid event interval")
        for bound in ("start", "end"):
            if abs(rows[event[f"{bound}_frame"]]["timestamp_seconds"] - event[f"{bound}_seconds"]) > .001:
                raise ValueError("Event timestamp differs from source frame")
    if not (by_name["lift_off"]["start_frame"] <= by_name["transport"]["start_frame"]
            <= by_name["transport"]["end_frame"] < by_name["placement"]["start_frame"]):
        raise ValueError("Transport must lie between lift onset and placement")
    phases, cursor = [], 0
    for index, name in enumerate(TRANSITIONS):
        event = by_name[name]
        if event["start_frame"] <= cursor:
            raise ValueError("Transitions must be separated by a nonempty stable state")
        phases.append({"state": STATES[index], "start_frame": cursor,
                       "end_frame": event["start_frame"] - 1, "transition": False})
        phases.append({"state": name, "start_frame": event["start_frame"],
                       "end_frame": event["end_frame"], "transition": True})
        cursor = event["end_frame"] + 1
    if cursor >= len(rows):
        raise ValueError("Need an observed final released state")
    phases.append({"state": STATES[-1], "start_frame": cursor,
                   "end_frame": len(rows)-1, "transition": False})
    for phase in phases:
        phase["start_seconds"] = rows[phase["start_frame"]]["timestamp_seconds"]
        phase["end_seconds"] = rows[phase["end_frame"]]["timestamp_seconds"]
        phase["contacts"] = contact_edges(phase["state"])
    return phases


def surface_point(uv, matrix, camera, dimensions, axis, side):
    """Intersect an image ray with one hypothesised cuboid face, in carton metres.

    Never clamp an out-of-face hit or move it to another face: that would conceal
    an inconsistent label, pose or camera. The caller reports unavailable cues.
    """
    uv, matrix, dimensions = map(lambda x: np.asarray(x, dtype=float), (uv, matrix, dimensions))
    if (uv.shape != (2,) or matrix.shape != (4, 4) or dimensions.shape != (3,)
            or not all(np.isfinite(x).all() for x in (uv, matrix, dimensions))
            or np.any(dimensions <= 0) or type(axis) is not int or axis not in (0, 1, 2)
            or side not in ("minimum", "maximum")):
        raise ValueError("Invalid surface-cue geometry")
    normalized = cv2.undistortPoints(uv.reshape(1, 1, 2),
                                   np.asarray(camera["camera_matrix"], float),
                                   np.asarray(camera["distortion_coefficients"], float))[0, 0]
    rotation, translation = matrix[:3, :3], matrix[:3, 3]
    origin = -rotation.T @ translation
    direction = rotation.T @ np.r_[normalized, 1.]
    if abs(direction[axis]) < 1e-10:
        raise ValueError("Image ray is parallel to the selected face")
    distance = ((dimensions[axis] if side == "maximum" else 0.) - origin[axis]) / direction[axis]
    point = origin + distance * direction
    if distance <= 0 or np.any(point < -1e-9) or np.any(point > dimensions + 1e-9):
        raise ValueError("Image ray does not hit the selected face in front of the camera")
    return point


def motion_runs(segments, start, end):
    """Group consecutive poses and gaps, keeping segment IDs across keyframes."""
    runs = []
    for frame in range(start, end + 1):
        segment = segments[frame]
        if not runs or segment != runs[-1]["source_segment"]:
            runs.append({"start_frame": frame, "end_frame": frame,
                         "pose_available": segment is not None, "source_segment": segment})
        else:
            runs[-1]["end_frame"] = frame
    return runs


def validate_plan(plan):
    """Check graph connectivity, temporal coverage and explicit geometry gaps."""
    rows, graphs = plan["trajectory"], plan["graphs"]
    segments = pose_segments(rows)
    if plan.get("contact_evidence_version") != 2:
        raise ValueError("Unsupported contact evidence version")
    if plan["ready_for_robot_execution"] is not False:
        raise ValueError("This representation is not an execution certification")
    coverage = [frame for phase in plan["timeline"]
                for frame in range(phase["start_frame"], phase["end_frame"]+1)]
    if coverage != list(range(len(rows))):
        raise ValueError("Timeline must cover every frame exactly once")
    if [graph["state"] for graph in graphs] != list(STATES):
        raise ValueError("Unexpected graph state sequence")
    if (graphs[0]["frame"] != 0 or graphs[-1]["frame"] != len(rows)-1
            or any(a["frame"] >= b["frame"] for a, b in zip(graphs, graphs[1:]))):
        raise ValueError("Keyframes must be ordered and cover the demonstration")
    for phase in plan["timeline"]:
        if phase["contacts"] != contact_edges(phase["state"]):
            raise ValueError("Timeline contacts do not preserve state uncertainty")
    expected_pairs = {frozenset(pair) for pair in combinations(CONTACT_NODES, 2)}
    for index, graph in enumerate(graphs):
        nodes = {node["id"]: node for node in graph["nodes"]}
        if len(nodes) != len(graph["nodes"]) or set(nodes) != set(CONTACT_NODES) | {"motion"}:
            raise ValueError("Graph node identities are incomplete or duplicated")
        edges = [edge for edge in graph["edges"] if edge["type"] == "contact"]
        if len(edges) != 6 or {frozenset((e["source"], e["target"])) for e in edges} != expected_pairs:
            raise ValueError("Object and grasp contact graph must be fully connected")
        if any(e["contact"] is not None and type(e["contact"]) is not bool for e in edges):
            raise ValueError("Contacts must be true, false or null")
        if edges != contact_edges(graph["state"]):
            raise ValueError("Contacts do not match the documented state inference")
        belonging = [edge for edge in graph["edges"] if edge["type"] == "belongs_to"]
        if belonging != [{"source": "motion", "target": "carton", "type": "belongs_to"}]:
            raise ValueError("Motion must belong to the carton")
        row = rows[graph["frame"]]
        if nodes["carton"]["T_camera_object"] != serial_pose(row["T_camera_carton"]):
            raise ValueError("Keyframe pose must remain the source pose, including null")
        motion = nodes["motion"]
        end = graphs[index+1]["frame"] if index+1 < len(graphs) else graph["frame"]
        if motion["frame_interval_inclusive"] != [graph["frame"], end]:
            raise ValueError("Motion interval does not join consecutive keyframes")
        if motion["runs"] != motion_runs(segments, graph["frame"], end):
            raise ValueError("Motion run partition differs from source availability")
