"""Build a provenance-checked OOG plan from reviewed tracking and reconstruction."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from controller.demonstration.calibration.extract import sha256
from controller.demonstration.tracking.data import load_annotations, save_json
from .model import STATES, contact_edges, motion_runs, surface_point, timeline, validate_plan


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_trajectory(rows):
    """Reject malformed poses instead of treating rejected PnP candidates as data."""
    previous_time = -1.
    if len(rows) < 2:
        raise ValueError("Need at least two source frames")
    for index, row in enumerate(rows):
        timestamp = row["timestamp_seconds"]
        if row["frame"] != index or not np.isfinite(timestamp) or timestamp <= previous_time:
            raise ValueError("Source frame indices and timestamps must strictly increase")
        previous_time = timestamp
        valid, pose = row["pose_valid_for_diagnostics"], row["T_camera_carton"]
        if type(valid) is not bool or valid != (pose is not None):
            raise ValueError("Pose availability disagrees with diagnostic validity")
        if valid:
            matrix = np.asarray(pose["matrix"], float)
            if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[3], [0, 0, 0, 1])
                    or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
                    or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)
                    or type(row["segment"]) is not int):
                raise ValueError("Invalid rigid transform or missing segment")
        elif row["segment"] is not None or row["T_container_carton_approximate"] is not None:
            raise ValueError("Missing poses must not retain fabricated geometry")


def grasp_cue(label, rows, camera, dimensions):
    """Derive one provisional object-relative cue, not a robot grasp transform."""
    frame = label["frame"]
    if type(frame) is not int or not 0 <= frame < len(rows):
        raise ValueError("Grasp annotation references an unavailable frame")
    row = rows[frame]
    if abs(row["timestamp_seconds"] - label["source_seconds"]) > .001:
        raise ValueError("Grasp annotation timestamp mismatch")
    uv = np.asarray(label["uv_px"], float)
    radius = label["pixel_perturbation_radius_px"]
    if (uv.shape != (2,) or not np.isfinite(uv).all() or np.any(uv < 0)
            or np.any(uv >= camera["image_size"]) or not np.isfinite(radius) or radius <= 0):
        raise ValueError("Invalid grasp image point or perturbation radius")
    result = {"annotation": deepcopy(label), "coordinate_frame": "carton",
              "position_m": None, "opposing_contact_m": None, "T_carton_gripper": None,
              "metric_valid": False, "status": "unavailable", "pixel_sensitivity": None,
              "interpretation": "Single hypothesised surface cue; not a force-closure or robot-ready grasp."}
    if not row["pose_valid_for_diagnostics"]:
        result["reason"] = "No diagnostic pose at the annotated frame"
        return result
    args = (row["T_camera_carton"]["matrix"], camera, dimensions, label["face_axis"], label["face_side"])
    try:
        point = surface_point(uv, *args)
    except ValueError as error:
        result["reason"] = str(error)
        return result
    result.update(position_m=point.tolist(), status="provisional_surface_cue")
    samples, failed = [], 0
    for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
        try:
            samples.append(surface_point(uv + radius*np.array([np.cos(angle), np.sin(angle)]), *args))
        except ValueError:
            failed += 1
    result["pixel_sensitivity"] = {
        "valid_perturbations": len(samples), "invalid_perturbations": failed,
        "maximum_displacement_m": max((float(np.linalg.norm(p-point)) for p in samples), default=None),
        "interpretation": "Eight image-point perturbations only; excludes camera/pose/face uncertainty. Not an error bound."}
    return result


def build_plan(trajectory, inputs, events, annotations, provenance):
    """Keep shared trajectory samples once; motion nodes reference inclusive ranges."""
    rows = trajectory["frames"]
    validate_trajectory(rows)
    phases = timeline(events["events"], rows)
    if annotations.get("schema_version") != 1:
        raise ValueError("Unsupported keyframe annotation schema")
    keys = annotations["keyframes"]
    if [key["state"] for key in keys] != list(STATES):
        raise ValueError("Keyframes must follow the five demonstrated stable states")
    for key, phase in zip(keys, (p for p in phases if not p["transition"])):
        if type(key["frame"]) is not int or not phase["start_frame"] <= key["frame"] <= phase["end_frame"]:
            raise ValueError("Keyframe does not belong to its annotated stable state")
    if keys[0]["frame"] != 0 or keys[-1]["frame"] != len(rows)-1:
        raise ValueError("First and last keyframes must cover the full demonstration")
    camera, reference = inputs["camera"], inputs["container_reference"]
    cue = grasp_cue(annotations["grasp_cue"], rows, camera, camera["carton_dimensions_m"])
    cue_frame = annotations["grasp_cue"]["frame"]
    cue_phase = next(p for p in phases if p["start_frame"] <= cue_frame <= p["end_frame"])
    if cue_phase["state"] not in ("grasped_on_floor", "held", "placed_held"):
        raise ValueError("Surface cue must be annotated during a stable grasp")
    # Copy only accepted diagnostic poses. Rejected candidate matrices are excluded.
    fields = ("frame", "timestamp_seconds", "pose_valid_for_diagnostics", "metric_valid", "segment",
              "T_camera_carton", "T_container_carton_approximate", "camera_sensitivity")
    samples = [{field: deepcopy(row[field]) for field in fields} for row in rows]
    graphs = []
    for index, key in enumerate(keys):
        frame, state = key["frame"], key["state"]
        end = keys[index+1]["frame"] if index+1 < len(keys) else frame
        engaged = state in ("grasped_on_floor", "held", "placed_held")
        nodes = [
            {"id": "carton", "type": "object", "geometry": "measured_cuboid",
             "dimensions_m": camera["carton_dimensions_m"], "mass_kg": None,
             "T_camera_object": samples[frame]["T_camera_carton"], "metric_valid": False},
            {"id": "container", "type": "object", "geometry": "open_box_hypothesis",
             "inside_dimensions_m": reference["inside_dimensions_m"],
             "wall_floor_thickness_m": reference["wall_floor_thickness_m"],
             "axis_convention": reference["axis_convention"], "metric_valid": False},
            {"id": "floor", "type": "object", "geometry": "unsurveyed_support_plane",
             "T_camera_object": None, "metric_valid": False},
            {"id": "grasp", "type": "grasp", "engaged": engaged,
             "grip_status": "grasping" if engaged else "not_grasping",
             "surface_cue_id": "carton_surface_cue" if engaged else None,
             "T_carton_gripper": None},
            {"id": "motion", "type": "point", "object": "carton",
             "feature": "6DoF_carton_trajectory", "trajectory_source": "plan.trajectory",
             "frame_interval_inclusive": [frame, end], "terminal": index == len(keys)-1,
             "runs": motion_runs(samples[frame:end+1]), "interpolation": "none"},
        ]
        graphs.append({"id": f"g{index}", "state": state, "frame": frame,
                       "timestamp_seconds": rows[frame]["timestamp_seconds"], "nodes": nodes,
                       "edges": contact_edges(state) + [
                           {"source": "motion", "target": "carton", "type": "belongs_to"}],
                       "carton_inside_container": {"value": state in ("placed_held", "released"),
                                                   "evidence_kind": "visual_inference"}})
    plan = {
        "schema_version": 1, "contact_evidence_version": 2,
        "status": "complete_semantic_representation_provisional_geometry",
        "ready_for_robot_execution": False, "provenance": provenance,
        "representation": "ORION-inspired RGB OOG with measured primitives and tri-state contacts",
        "transform_convention": trajectory["transform_convention"],
        "carton_axes": trajectory["carton_axes"], "camera_axes": trajectory["camera_axes"],
        "contact_policy": "Undirected true/false/null. All non-null contacts are visual inferences, not force measurements.",
        "motion_policy": "Inclusive source-frame ranges share endpoints. Terminal node has one sample and no outgoing motion. Never interpolate gaps.",
        "scene_assumptions": annotations["scene_assumptions"],
        "execution_blockers": ["Metric calibration remains unaccepted", "Missing 6DoF trajectory samples",
                               "Container/support geometry is approximate", "Gripper pose and opposing contact unknown",
                               "No robot-frame transform, retargeting or collision validation"],
        "events": deepcopy(events["events"]), "timeline": phases,
        "grasp_cues": {"carton_surface_cue": cue}, "graphs": graphs, "trajectory": samples,
    }
    validate_plan(plan)
    return plan


def run(tracking, reconstruction, labels, output, render=True, source_annotations=Path("data/annotations/tracking.json")):
    """Validate all inputs before making a new output directory; never overwrite a run."""
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    paths = {"trajectory": reconstruction / "trajectory.json", "inputs": reconstruction / "inputs.json",
             "events": tracking / "events.json", "annotations": labels,
             "source_annotations": source_annotations, "observations": tracking / "observations.json"}
    documents = {key: read_json(path) for key, path in paths.items() if key != "source_annotations"}
    source, video = load_annotations(paths["source_annotations"], verify_video=render)
    trajectory, inputs = documents["trajectory"], documents["inputs"]
    fingerprint = source["video_sha256"]
    hashes = {key + "_sha256": sha256(path) for key, path in paths.items()}
    if (trajectory.get("schema_version") != 1 or trajectory["provenance"] != inputs["provenance"]
            or trajectory["provenance"]["video_sha256"] != fingerprint
            or documents["annotations"]["video_sha256"] != fingerprint
            or trajectory["provenance"]["observations_sha256"] != hashes["observations_sha256"]
            or trajectory["provenance"]["annotations_sha256"] != hashes["source_annotations_sha256"]):
        raise ValueError("Tracking labels, observations and reconstructed poses must share the same source")
    if (inputs["camera"]["image_size"] != source["image_size"]
            or inputs["camera"]["carton_dimensions_m"] != source["carton_dimensions_m"]
            or inputs["container_reference"]["video_sha256"] != fingerprint):
        raise ValueError("Frozen geometry does not match the source annotations")
    observed = documents["observations"]["frames"]
    if (len(observed) != len(trajectory["frames"])
            or any(a["frame"] != b["frame"] or a["timestamp_seconds"] != b["timestamp_seconds"]
                   for a, b in zip(observed, trajectory["frames"]))):
        raise ValueError("Reconstructed poses and tracked points have different timestamps")
    # Event files add timestamps, but must retain the original reviewed labels.
    reviewed = [{key: event[key] for key in ("name", "start_frame", "end_frame", "evidence")}
                for event in documents["events"]["events"]]
    if reviewed != source["events"]:
        raise ValueError("Event file differs from reviewed source annotations")
    plan = build_plan(trajectory, inputs, documents["events"], documents["annotations"],
                      {**hashes, "video_sha256": fingerprint,
                       "source_paths": {key: str(path.resolve()) for key, path in paths.items()},
                       "reconstruction": trajectory["provenance"]})
    output.mkdir(parents=True)
    save_json(output / "plan.json", plan)
    save_json(output / "annotations.json", documents["annotations"])
    summary = {"status": "incomplete", "frames": len(plan["trajectory"]),
               "graphs": len(plan["graphs"]), "timeline_phases": len(plan["timeline"]),
               "valid_pose_frames": sum(row["pose_valid_for_diagnostics"] for row in plan["trajectory"]),
               "missing_pose_frames": sum(not row["pose_valid_for_diagnostics"] for row in plan["trajectory"]),
               "source_valid_runs": sum(run["pose_available"] for run in motion_runs(plan["trajectory"])),
               "grasp_cue_status": plan["grasp_cues"]["carton_surface_cue"]["status"],
               "ready_for_robot_execution": False}
    save_json(output / "summary.json", summary)
    if render:
        from .visualize import render_plan
        summary["visualization"] = render_plan(plan, video, source["roi_xyxy"], output)
    report = ("# Demonstration task graphs\n\n"
              f"Built {summary['graphs']} graphs and {summary['timeline_phases']} timeline phases over "
              f"{summary['frames']} source frames. {summary['valid_pose_frames']} diagnostic poses and "
              f"{summary['missing_pose_frames']} missing poses are preserved across "
              f"{summary['source_valid_runs']} disconnected valid runs.\n\n"
              "Sequence: floor rest -> grasped on floor -> held -> placed while held -> released.\n\n"
              "The task graphs are complete, but it is **not ready for robot execution**. "
              "Contact transitions remain intervals, hidden support is inferred, and absent poses stay null. "
              "The placed-while-held keyframe has no pose; it is not borrowed from a later frame.\n\n"
              f"Object-relative grasp cue: `{summary['grasp_cue_status']}`. A manually selected thumb-area "
              "pixel is intersected with a hypothesised carton face. This is not a measured contact, "
              "opposing finger location, gripper orientation or executable grasp.\n\n"
              "See plan.json for source hashes, timestamps, motion intervals, evidence and execution blockers. "
              "Graph contacts are true/false/null; null means unknown, not absent. This adapts ORION's "
              "RGB representation with measured primitives, not reconstructed point clouds.\n")
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    summary["status"] = "complete"
    save_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking", type=Path, default=Path("data/demonstration/tracking"))
    parser.add_argument("--reconstruction", type=Path, default=Path("data/demonstration/reconstruction"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations/keyframes.json"))
    parser.add_argument("--source-annotations", type=Path, default=Path("data/annotations/tracking.json"),
                        help="Source tracking annotations, whose video path is relative to their location")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-render", action="store_true", help="Build JSON/report only; skip images/video")
    args = parser.parse_args()
    print(json.dumps(run(args.tracking, args.reconstruction, args.annotations, args.output,
                         not args.no_render, args.source_annotations), indent=2))


if __name__ == "__main__":
    main()
