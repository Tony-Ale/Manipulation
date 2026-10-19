"""Stage 5 contracts: unknown contacts, source timing, geometry and missing poses."""

from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from controller.demonstration.graphs.model import contact_edges, motion_runs, surface_point, timeline, validate_plan
from controller.demonstration.graphs.run import build_plan, grasp_cue, run, validate_trajectory
from controller.demonstration.graphs.visualize import render_plan


@pytest.fixture
def inputs():
    """A small demonstration with irregular timestamps and an occluded placement."""
    rows = []
    for index in range(15):
        matrix = np.eye(4)
        matrix[2, 3] = 2
        valid = index != 10
        rows.append({"frame": index, "timestamp_seconds": index*.1+index*index*.0001,
                     "pose_valid_for_diagnostics": valid, "metric_valid": False,
                     "segment": (0 if index < 10 else 1) if valid else None,
                     "T_camera_carton": {"matrix": matrix.tolist()} if valid else None,
                     "T_container_carton_approximate": None, "camera_sensitivity": None})
    trajectory = {"frames": rows, "transform_convention": "T_destination_source",
                  "carton_axes": "XYZ", "camera_axes": "X right Y down Z forward"}
    camera = {"camera_matrix": [[100, 0, 100], [0, 100, 100], [0, 0, 1]],
              "distortion_coefficients": [0]*5, "image_size": [200, 200], "carton_dimensions_m": [1, 1, 1]}
    frozen = {"camera": camera, "container_reference": {"inside_dimensions_m": [2, 2, 1],
              "wall_floor_thickness_m": .01, "axis_convention": "XYZ"}}
    events = []
    for name, start, end in [("grasp", 2, 2), ("lift_off", 5, 5), ("transport", 5, 7),
                             ("placement", 9, 9), ("release", 12, 12)]:
        events.append({"name": name, "start_frame": start, "end_frame": end,
                       "start_seconds": rows[start]["timestamp_seconds"],
                       "end_seconds": rows[end]["timestamp_seconds"], "evidence": "Synthetic review"})
    annotations = {"schema_version": 1, "scene_assumptions": [],
                   "keyframes": [{"state": state, "frame": frame} for state, frame in
                                 zip(("floor_rest", "grasped_on_floor", "held", "placed_held", "released"),
                                     (0, 3, 7, 10, 14))],
                   "grasp_cue": {"frame": 3, "source_seconds": rows[3]["timestamp_seconds"],
                                 "uv_px": [125, 125], "face_axis": 2, "face_side": "minimum",
                                 "pixel_perturbation_radius_px": 2, "evidence": "Synthetic label"}}
    return trajectory, frozen, {"events": events}, annotations, {}


def test_graph_contract_and_missing_pose(inputs):
    plan = build_plan(*inputs)
    assert len(plan["graphs"]) == 5
    assert len(plan["timeline"]) == 9
    assert plan["graphs"][3]["nodes"][0]["T_camera_object"] is None
    assert plan["ready_for_robot_execution"] is False
    assert len(plan["trajectory"]) == 15
    assert sum(r["pose_valid_for_diagnostics"] for r in plan["trajectory"]) == 14
    assert plan["graphs"][-1]["nodes"][-1]["terminal"] is True
    assert plan["grasp_cues"]["carton_surface_cue"]["T_carton_gripper"] is None


@pytest.mark.parametrize("state,pair", [("grasp", {"carton", "grasp"}),
                                      ("lift_off", {"carton", "floor"}),
                                      ("placement", {"carton", "container"}),
                                      ("release", {"carton", "grasp"})])
def test_transition_contact_is_unknown(state, pair):
    edge = next(e for e in contact_edges(state) if {e["source"], e["target"]} == pair)
    assert edge["contact"] is None
    assert edge["evidence_kind"] == "unknown"


def test_unlabelled_hand_contact_never_becomes_false():
    for state in ("floor_rest", "held", "released"):
        edges = contact_edges(state)
        assert len(edges) == 6
        assert all(e["contact"] is None for e in edges
                   if "grasp" in (e["source"], e["target"]) and "carton" not in (e["source"], e["target"]))


def test_gaps_and_segment_boundaries_split_motion(inputs):
    rows = inputs[0]["frames"]
    assert [(r["start_frame"], r["end_frame"], r["pose_available"]) for r in motion_runs(rows)] == [
        (0, 9, True), (10, 10, False), (11, 14, True)]
    rows[5]["segment"] = 5
    assert len(motion_runs(rows)) == 5


def test_surface_intersection_in_object_coordinates(inputs):
    matrix = inputs[0]["frames"][3]["T_camera_carton"]["matrix"]
    point = surface_point([125, 125], matrix, inputs[1]["camera"], [1, 1, 1], 2, "minimum")
    np.testing.assert_allclose(point, [.5, .5, 0])


@pytest.mark.parametrize("pixel,axis,side", [([190, 190], 2, "minimum"),
                                            ([100, 100], 0, "maximum")])
def test_surface_misses_are_not_clamped(inputs, pixel, axis, side):
    with pytest.raises(ValueError):
        surface_point(pixel, inputs[0]["frames"][3]["T_camera_carton"]["matrix"],
                      inputs[1]["camera"], [1, 1, 1], axis, side)


def test_surface_behind_camera_rejected(inputs):
    matrix = np.eye(4)
    matrix[2, 3] = -2
    with pytest.raises(ValueError):
        surface_point([125, 125], matrix, inputs[1]["camera"], [1, 1, 1], 2, "minimum")


def test_missing_grasp_pose_is_explicit(inputs):
    label = inputs[3]["grasp_cue"]
    label.update(frame=10, source_seconds=inputs[0]["frames"][10]["timestamp_seconds"])
    result = grasp_cue(label, inputs[0]["frames"], inputs[1]["camera"], [1, 1, 1])
    assert result["status"] == "unavailable"
    assert result["position_m"] is None


def test_timestamps_not_frame_rate(inputs):
    phases = timeline(inputs[2]["events"], inputs[0]["frames"])
    assert phases[-1]["end_seconds"] == inputs[0]["frames"][-1]["timestamp_seconds"]
    inputs[2]["events"][0]["start_seconds"] += .02
    with pytest.raises(ValueError, match="timestamp"):
        timeline(inputs[2]["events"], inputs[0]["frames"])


def test_bad_keyframe_rejected(inputs):
    inputs[3]["keyframes"][2]["frame"] = 10
    with pytest.raises(ValueError, match="stable state"):
        build_plan(*inputs)


@pytest.mark.parametrize("fault", ["contact", "edge", "pose", "motion", "coverage"])
def test_corrupted_plan_rejected(inputs, fault):
    plan = build_plan(*inputs)
    if fault == "contact":
        plan["graphs"][0]["edges"][0]["contact"] = 1
    elif fault == "edge":
        plan["graphs"][0]["edges"].pop(0)
    elif fault == "pose":
        plan["graphs"][3]["nodes"][0]["T_camera_object"] = {"matrix": np.eye(4).tolist()}
    elif fault == "motion":
        plan["graphs"][2]["nodes"][-1]["runs"] = []
    else:
        plan["timeline"][0]["end_frame"] += 1
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_invalid_trajectory_rejected(inputs):
    rows = inputs[0]["frames"]
    rows[1]["T_camera_carton"]["matrix"][0][0] = 2
    with pytest.raises(ValueError, match="rigid transform"):
        validate_trajectory(rows)


@pytest.mark.parametrize("version", [None, 1, 3])
def test_only_current_contact_evidence_format_is_supported(inputs, version):
    plan = build_plan(*inputs)
    validate_plan(plan)
    if version is None:
        del plan["contact_evidence_version"]
    else:
        plan["contact_evidence_version"] = version
    with pytest.raises(ValueError, match="evidence version"):
        validate_plan(plan)


def test_output_overwrite_prevented(tmp_path):
    with pytest.raises(FileExistsError):
        run(tmp_path, tmp_path, tmp_path / "missing.json", tmp_path)


def test_video_render_round_trip(inputs, tmp_path):
    # Real codec round-trip on a tiny generated source, not mocked frame counts.
    video = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (200, 200))
    assert writer.isOpened()
    for index in range(15):
        writer.write(np.full((200, 200, 3), 20+index*5, np.uint8))
    writer.release()
    for row in inputs[0]["frames"]:
        row["timestamp_seconds"] = row["frame"] / 10
    for event in inputs[2]["events"]:
        for bound in ("start", "end"):
            event[f"{bound}_seconds"] = event[f"{bound}_frame"] / 10
    inputs[3]["grasp_cue"]["source_seconds"] = .3
    plan = build_plan(*inputs)
    result = render_plan(plan, video, [0, 0, 200, 200], tmp_path)
    assert result["decoded_frames"] == 15
    assert cv2.imread(str(tmp_path / "grasp_annotation.png")) is not None
    assert len(list(tmp_path.glob("keyframe_*.jpg"))) == 6


def test_saved_pilot_build_is_deterministic(tmp_path):
    root = Path(__file__).resolve().parents[1]
    paths = [root / path for path in ("data/demonstration/reconstruction/trajectory.json",
             "data/demonstration/reconstruction/inputs.json", "data/demonstration/tracking/events.json",
             "data/stage5/annotations.json")]
    if not all(path.exists() for path in paths):
        pytest.skip("Local pilot artifacts are not distributed with every checkout")
    arguments = [json.loads(path.read_text(encoding="utf-8")) for path in paths] + [{}]
    first = build_plan(*arguments)
    assert first == build_plan(*deepcopy(arguments))
    assert len(first["trajectory"]) == 451
    assert sum(row["pose_valid_for_diagnostics"] for row in first["trajectory"]) == 324
    assert first["grasp_cues"]["carton_surface_cue"]["status"] == "provisional_surface_cue"
    result = run(paths[2].parent, paths[0].parent, paths[3], tmp_path / "run", render=False,
                 source_annotations=root / "data/stage3/annotations.json")
    assert result["status"] == "complete"
    assert result["missing_pose_frames"] == 127
    saved = json.loads((tmp_path / "run/plan.json").read_text(encoding="utf-8"))
    assert saved["graphs"] == first["graphs"]


def test_transition_order_rejected(inputs):
    event = inputs[2]["events"][1]
    event.update(start_frame=2, start_seconds=inputs[0]["frames"][2]["timestamp_seconds"])
    with pytest.raises(ValueError, match="separated"):
        build_plan(*inputs)


def test_unknown_cannot_silently_become_absent(inputs):
    plan = build_plan(*inputs)
    unknown = next(edge for edge in plan["timeline"][1]["contacts"] if edge["contact"] is None)
    unknown["contact"] = False
    with pytest.raises(ValueError, match="uncertainty"):
        validate_plan(plan)
