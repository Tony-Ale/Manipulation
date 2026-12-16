"""Recover and audit provisional carton poses without changing calibration and tracking inputs."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from controller.demonstration.calibration.extract import sha256
from controller.demonstration.tracking.data import load_annotations, save_json
from .pose import Gates, apply, cuboid, inverse, project, rotation_distance, screen_motion, smooth, solve


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_camera(matrix, distortion):
    matrix, distortion = np.asarray(matrix, dtype=float), np.asarray(distortion, dtype=float)
    if (matrix.shape != (3,3) or not np.isfinite(matrix).all()
            or matrix[0,0] <= 0 or matrix[1,1] <= 0
            or not np.allclose(matrix[2], [0,0,1])
            or matrix[0,1] != 0 or matrix[1,0] != 0
            or distortion.ndim != 1 or len(distortion) not in (4,5,8,12,14)
            or not np.isfinite(distortion).all()):
        raise ValueError("Invalid OpenCV camera parameters")
    return matrix, distortion


def load_inputs(observations, camera_path, annotations, reference_path, *, verify_video=True):
    annotation, video = load_annotations(annotations, verify_video=verify_video)
    tracks, camera, reference = map(read_json, (observations, camera_path, reference_path))
    fingerprint = annotation["video_sha256"]
    if (tracks.get("schema_version") != 1 or tracks["coordinate_space"] != "original_image_pixels"
            or tracks["video_sha256"] != fingerprint or reference["video_sha256"] != fingerprint
            or camera["provenance"]["pilot_sha256"] != fingerprint):
        raise ValueError("Inputs must use the same original pilot and coordinate space")
    if tracks["annotation_sha256"] != sha256(annotations) or tracks["points"] != annotation["points"]:
        raise ValueError("Tracked points do not match the supplied annotations")
    if (camera["image_size"] != annotation["image_size"] or reference["image_size"] != annotation["image_size"]
            or not np.allclose(camera["carton_dimensions_m"], annotation["carton_dimensions_m"])):
        raise ValueError("Image sizes or measured carton dimensions disagree")
    calibrated = validate_camera(camera["camera_matrix"], camera["distortion_coefficients"])
    definitions = {p["id"]: p for p in tracks["points"]}
    times, xyz_rows, uv_rows, id_rows = [], [], [], []
    for index, row in enumerate(tracks["frames"]):
        time = row["timestamp_seconds"]
        if row["frame"] != index or not np.isfinite(time) or time < 0 or (times and time <= times[-1]):
            raise ValueError("Frame indices and source timestamps must increase in sequence")
        ids = [point["id"] for point in row["points"]]
        if len(ids) != len(set(ids)) or set(ids) != set(definitions):
            raise ValueError("Missing or duplicate point identities")
        xyz, uv, selected = [], [], []
        for point in row["points"]:
            if type(point["valid"]) is not bool:
                raise ValueError("Validity must be boolean")
            if not point["valid"]:
                if point["uv_px"] is not None:
                    raise ValueError("Rejected observations must have null coordinates")
                continue
            pixel = np.asarray(point["uv_px"], dtype=float)
            if (pixel.shape != (2,) or not np.isfinite(pixel).all() or np.any(pixel < 0)
                    or np.any(pixel >= annotation["image_size"])):
                raise ValueError("Invalid image point")
            definition = definitions[point["id"]]
            if definition["object"] == "carton":
                selected.append(point["id"])
                xyz.append(definition["xyz_m"])
                uv.append(pixel)
        times.append(time)
        xyz_rows.append(np.asarray(xyz, dtype=float).reshape(-1,3))
        uv_rows.append(np.asarray(uv, dtype=float).reshape(-1,2))
        id_rows.append(selected)
    if len(times) < 2:
        raise ValueError("Need at least two source frames")
    for check in annotation["checks"]:
        if check["frame"] >= len(times):
            raise ValueError("Check label references a missing source frame")
        if "source_seconds" in check and abs(times[check["frame"]]-check["source_seconds"]) > .001:
            raise ValueError("Check label timestamp does not match source frame")
    if (type(reference["frame"]) is not int or not 0 <= reference["frame"] < len(times)
            or abs(times[reference["frame"]]-reference["source_seconds"]) > .001):
        raise ValueError("Container reference timestamp mismatch")
    reference_xyz = np.asarray([point["xyz_m"] for point in reference["points"]], dtype=float)
    reference_uv = np.asarray([point["uv_px"] for point in reference["points"]], dtype=float)
    dimensions = np.asarray(reference["inside_dimensions_m"], dtype=float)
    if (reference_xyz.shape != (4,3) or reference_uv.shape != (4,2)
            or dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0)
            or not np.isfinite(reference_xyz).all() or not np.isfinite(reference_uv).all()
            or np.any(reference_uv < 0) or np.any(reference_uv >= annotation["image_size"])
            or not np.allclose(reference_xyz[:,2], dimensions[2])
            or not np.all(np.isclose(reference_xyz[:,:2], 0) | np.isclose(reference_xyz[:,:2], dimensions[:2]))
            or len(np.unique(reference_xyz, axis=0)) != 4):
        raise ValueError("Invalid rectangular opening hypothesis")
    for check in reference.get("support_checks", []):
        if (type(check["start_frame"]) is not int or type(check["end_frame"]) is not int
                or not 0 <= check["start_frame"] <= check["end_frame"] < len(times)
                or not np.isfinite(check["expected_lowest_z_m"]) or not check["evidence"]):
            raise ValueError("Invalid support-check interval")
    return (annotation, video, tracks, camera, calibrated, reference,
            np.array(times), xyz_rows, uv_rows, id_rows)


def camera_variants(document):
    """Use the existing leave-one-training-view-out cameras; never refit on pilot."""
    sensitivity = document.get("sensitivity", {})
    parameters = sensitivity.get("parameters_fx_fy_cx_cy", [])
    distortions = sensitivity.get("distortion_coefficients", [])
    if len(parameters) != len(distortions):
        raise ValueError("Incomplete camera sensitivity ensemble")
    result = []
    for values, distortion in zip(parameters, distortions):
        fx, fy, cx, cy = values
        result.append(validate_camera([[fx,0,cx],[0,fy,cy],[0,0,1]], distortion))
    return result


def serial_pose(matrix):
    if matrix is None:
        return None
    return {"matrix": matrix.tolist(), "translation_m": matrix[:3,3].tolist(),
            "quaternion_xyzw": Rotation.from_matrix(matrix[:3,:3]).as_quat().tolist()}


def sensitivity_rows(results, xyz_rows, uv_rows, centre, cameras, reference, inverse_reference, gates):
    ref_xyz = np.array([point["xyz_m"] for point in reference["points"]])
    ref_uv = np.array([point["uv_px"] for point in reference["points"]])
    # The container stays fixed across frames for each camera fit.
    inverse_variants = []
    for camera in cameras:
        pose = solve(ref_xyz, ref_uv, camera, gates, robust=False)
        inverse_variants.append(inverse(pose["matrix"]) if pose["valid"] else None)
    output = []
    for index, nominal in enumerate(results):
        if not nominal["valid"]:
            output.append(None)
            continue
        centres = [apply(nominal["matrix"], centre)]
        angles, relative_centres = [0.], []
        if inverse_reference is not None:
            relative_centres.append(apply(inverse_reference @ nominal["matrix"], centre))
        failed = 0
        for camera, inverse_variant in zip(cameras, inverse_variants):
            # Hold the nominal inlier identities fixed across camera variants.
            ids = nominal["inliers"]
            fit = solve(xyz_rows[index][ids], uv_rows[index][ids], camera, gates, robust=False)
            if not fit["valid"]:
                failed += 1
                continue
            centres.append(apply(fit["matrix"], centre))
            angles.append(rotation_distance(nominal["matrix"], fit["matrix"]))
            if inverse_variant is not None:
                relative_centres.append(apply(inverse_variant @ fit["matrix"], centre))
        values = np.array(centres)
        distances = np.linalg.norm(values[:,None]-values[None,:], axis=2)
        relative_span = None
        if len(relative_centres) > 1:
            relative = np.array(relative_centres)
            relative_span = float(np.linalg.norm(relative[:,None]-relative[None,:], axis=2).max())
        output.append({"successful_cameras_including_nominal": len(centres), "failed_variants": failed,
                       "maximum_pairwise_centre_separation_m": float(distances.max()) if len(values)>1 else None,
                       "maximum_rotation_change_deg": float(max(angles)) if len(values)>1 else None,
                       "approximate_container_centre_separation_m": relative_span})
    return output


def run(observations, camera_path, annotations, reference_path, output, render=True):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    (annotation, video, tracks, camera_document, camera, reference,
     times, xyz_rows, uv_rows, id_rows) = load_inputs(
         observations, camera_path, annotations, reference_path, verify_video=render)
    gates = Gates()
    cv2.setNumThreads(1)
    centre = np.array(annotation["carton_dimensions_m"])/2
    output.mkdir(parents=True)
    # Freeze provenance before any expensive work. A directory without summary
    # and report is incomplete, and is never silently reused on a subsequent run.
    provenance = {"observations_sha256": sha256(observations), "camera_sha256": sha256(camera_path),
                  "annotations_sha256": sha256(annotations), "reference_sha256": sha256(reference_path),
                  "video_sha256": annotation["video_sha256"], "opencv_version": cv2.__version__}
    save_json(output / "inputs.json", {"provenance": provenance, "gates": gates.as_dict(),
              "camera": camera_document, "container_reference": reference})
    results = [solve(xyz, uv, camera, gates) for xyz, uv in zip(xyz_rows, uv_rows)]
    screen_motion(results, times, centre, gates)
    smoothed = smooth(results, xyz_rows, uv_rows, camera, gates)
    reference_pose = solve([p["xyz_m"] for p in reference["points"]],
                           [p["uv_px"] for p in reference["points"]], camera, gates)
    print(f"Nominal poses: {sum(row['valid'] for row in results)}/{len(results)} pass diagnostic gates", flush=True)
    variants = camera_variants(camera_document)
    inverse_reference = inverse(reference_pose["matrix"]) if reference_pose["valid"] else None
    sensitivity = sensitivity_rows(results, xyz_rows, uv_rows, centre, variants, reference, inverse_reference, gates)
    rows = []
    segment = -1
    previous_valid = False
    for index, (result, smoothed_pose) in enumerate(zip(results, smoothed)):
        valid = result["valid"]
        if valid and not previous_valid:
            segment += 1
        previous_valid = valid
        diagnostic = {key:value for key,value in result.items() if key != "matrix"}
        relative = inverse_reference @ result["matrix"] if valid and inverse_reference is not None else None
        rows.append({"frame": index, "timestamp_seconds": float(times[index]),
                     "pose_valid_for_diagnostics": valid, "metric_valid": False,
                     "segment": segment if valid else None, "observed_point_ids": id_rows[index],
                     "inlier_point_ids": [id_rows[index][p] for p in result["inliers"]],
                     "T_camera_carton": serial_pose(result["matrix"]) if valid else None,
                     "T_camera_carton_smoothed": serial_pose(smoothed_pose),
                     "T_container_carton_approximate": serial_pose(relative),
                     "candidate_T_camera_carton": serial_pose(result["matrix"]) if not valid else None,
                     "centre_camera_m": apply(result["matrix"], centre).tolist() if valid else None,
                     "diagnostics": diagnostic, "camera_sensitivity": sensitivity[index]})
    support_checks = []
    for check in reference.get("support_checks", []):
        heights = []
        for row in rows[check["start_frame"]:check["end_frame"]+1]:
            relative = row["T_container_carton_approximate"]
            if relative is not None:
                corners = apply(np.array(relative["matrix"]), cuboid(annotation["carton_dimensions_m"]))
                heights.append(float(corners[:,2].min()))
        support_checks.append({**check, "usable_frames": len(heights),
            "median_lowest_corner_z_m": float(np.median(heights)) if heights else None,
            "median_offset_from_inferred_support_m": float(np.median(heights)-check["expected_lowest_z_m"]) if heights else None,
            "interpretation": "Diagnostic consistency only: neither the reference plane nor hidden contact is ground truth. No support constraint was used to fit poses."})
    # Manual check labels never participate in fitting or candidate selection.
    geometry = {p["id"]: p["xyz_m"] for p in tracks["points"] if p["object"] == "carton"}
    checks = []
    for check in annotation["checks"]:
        if check["point"] not in geometry:
            continue
        result = results[check["frame"]]
        error = None
        if result["valid"]:
            pixel = project(result["matrix"], [geometry[check["point"]]], camera)[0]
            error = float(np.linalg.norm(pixel-np.array(check["uv_px"])))
        checks.append({**check, "pose_projection_error_px": error})
    values = [check["pose_projection_error_px"] for check in checks if check["pose_projection_error_px"] is not None]
    ref_result = {key:value for key,value in reference_pose.items() if key != "matrix"}
    ref_result.update(T_camera_container=serial_pose(reference_pose["matrix"]),
                      metric_reference_accepted=False, hypothesis=reference)
    save_json(output / "container_reference.json", ref_result)
    save_json(output / "trajectory.json", {"schema_version": 1, "provenance": provenance,
              "status": "provisional_not_metric_validated", "ready_for_robot_execution": False,
              "transform_convention": "T_destination_source maps source column vectors into destination. Metres; rotations right handed; quaternion XYZW.",
              "camera_axes": "X right, Y down, Z forward",
              "carton_axes": annotation["coordinate_convention"],
              "container_axes": reference["axis_convention"],
              "support_plane": "Approximate container floor z=0; external floor z=-0.0015 m. Not calibrated ground truth.",
              "robot_transform": None, "gap_policy": "No interpolation. Smoothing only within consecutive valid segments.",
              "frames": rows})
    save_json(output / "pose_checks.json", {"checks": checks,
              "policy": "Reserved manual development labels, not independent 3D ground truth; never used for fitting."})
    save_json(output / "support_checks.json", {"checks": support_checks})
    good = [row for row in results if row["valid"]]
    spans = [value["maximum_pairwise_centre_separation_m"] for value in sensitivity
             if value is not None and value["maximum_pairwise_centre_separation_m"] is not None]
    summary = {"frames": len(rows), "diagnostic_valid_frames": len(good),
               "rejection_reasons": dict(Counter(row["reason"] for row in results if not row["valid"])),
               "segments": segment+1, "camera_variants": len(variants)+1,
               "median_fit_rms_px": float(np.median([row["rms_px"] for row in good])) if good else None,
               "reserved_checks": len(checks), "usable_reserved_checks": len(values),
               "reserved_projection_rms_px": float(np.sqrt(np.mean(np.square(values)))) if values else None,
               "reserved_projection_max_px": max(values) if values else None,
               "maximum_camera_centre_sensitivity_m": max(spans) if spans else None,
               "metric_calibration_accepted": bool(camera_document["ready_for_metric_reconstruction"]),
               "metric_trajectory_accepted": False, "container_reference_accepted": False,
               "ready_for_robot_execution": False, "gates": gates.as_dict()}
    summary["support_checks"] = support_checks
    if render:
        from .visualize import render_outputs
        summary["visualization"] = render_outputs(video, output, annotation, camera, rows, reference_pose, reference)
    else:
        summary["visualization"] = {"status": "not_requested"}
    save_json(output / "summary.json", summary)
    report = f"""# Provisional 3D pose recovery

The implementation has processed all {len(rows)} source frames. This is a diagnostic
reconstruction, **not an accepted metric or robot-ready trajectory**.

- Poses passing image/ambiguity/motion gates: {len(good)}/{len(rows)}, in {segment+1} separate segments.
- Rejected frames: {summary['rejection_reasons']}.
- Median inlier reprojection RMS: {summary['median_fit_rms_px']} px.
- Reserved manual checks usable: {len(values)}/{len(checks)}; projection RMS {summary['reserved_projection_rms_px']} px,
  maximum {summary['reserved_projection_max_px']} px. These are not independent physical ground truth.
- Camera variants: {len(variants)+1}, from existing leave-one-training-view-out calibration.
- Largest camera-frame centre sensitivity span: {summary['maximum_camera_centre_sensitivity_m']} m.
  This span is not a confidence interval or a measured physical error.

## Interpretation

Camera calibration remains provisional. Low image residual does not establish accurate depth.
The nominal camera is the previously retained audited geometric camera; it was not selected
using this demonstration. Camera sensitivity failures are counted rather than hidden.

The container reference is an explicitly approximate rectangular-opening hypothesis using
measured interior dimensions and visually identified rim junctions. Its planar fit RMS is
{reference_pose['rms_px']} px. Folded cardboard and uncertain corner positions are not an
accurately surveyed world frame. No robot transform, trustworthy floor-contact estimate,
or accepted metric container-relative motion is produced.

Support consistency checks, where explicitly annotated, are in `support_checks.json`.
They compare predicted lowest carton corners with visually inferred support and do
not force contact into the solution. A nonzero offset can reflect errors in the
carton pose, camera, reference geometry, or support assumption; it does not isolate
the cause. Offsets in metres: {[item['median_offset_from_inferred_support_m'] for item in support_checks]}.

Invalid frames have null accepted poses. Diagnostic rejected candidates remain separately
labelled. There is no interpolation across gaps. Raw and segment-smoothed poses are both
retained; the reprojection movie shows raw accepted diagnostic poses so smoothing cannot
hide fitting errors. Thin projected box edges behind the hand are model predictions,
not newly observed corners. Synthetic tests validate algorithms, not this recording's accuracy.

## Files

- `trajectory.json`: raw/smoothed poses, XYZW quaternions, inlier IDs, validity, segments and sensitivity.
- `container_reference.json`: approximate reference fit and the full geometric assumption.
- `pose_checks.json`: reserved-label projection errors, including unavailable checks.
- `reprojection.mp4`, `contact_sheet.jpg`, `trajectory_3d.png`: visual review outputs when rendering is enabled.
- `inputs.json`: frozen camera, reference, source hashes and fixed diagnostic gates.

Pose candidate generation follows the [OpenCV PnP documentation](https://docs.opencv.org/4.12.0/d5/d1f/calib3d_solvePnP.html).
Four-point planar and nonplanar ambiguity is checked explicitly; geometric gating is not
equivalent to metric validation. Earlier calibration and tracking inputs and outputs are unchanged.
"""
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=Path("data/demonstration/tracking/observations.json"))
    parser.add_argument("--camera", type=Path, default=Path("data/demonstration/calibration/camera.json"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations/tracking.json"))
    parser.add_argument("--reference", type=Path, default=Path("data/annotations/container.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-render", action="store_true", help="Numerical diagnostics only; no video/plot")
    args = parser.parse_args()
    print(json.dumps(run(args.observations, args.camera, args.annotations, args.reference,
                         args.output, render=not args.no_render), indent=2))


if __name__ == "__main__":
    main()
