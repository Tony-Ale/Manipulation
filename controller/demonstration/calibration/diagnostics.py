"""Compare camera models on training data and quantify pilot pose sensitivity.

Neither comparison nor pilot diagnostics changes the saved camera calibration.
Pixel errors and sensitivity spans are not ground-truth metric accuracy claims.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from .calibration import Camera, radial_is_monotonic
from .extract import sha256
from .geometry import View, rectangle
from .multiface import evaluate_multiface, fit_joint, load_multiface, matrix_from, solve_pose
from .run import save_overlay


def compare_training(path: Path) -> dict:
    document, views = load_multiface(path)
    training = [view for view in views if view.split == "train"]
    size = tuple(document["image_size"])
    results = {}
    for model in ("pinhole", "radial1"):
        camera, fit = fit_joint(training, size, model=model)
        values, errors, failures = [], [], []
        for index, held in enumerate(training):
            try:
                reduced, details = fit_joint(training[:index] + training[index+1:], size, model=model)
                if details["bound_hit"] or not radial_is_monotonic(reduced, size):
                    raise ValueError("Bound hit or non-monotonic radial mapping")
                values.append([reduced.matrix[0, 0], reduced.matrix[1, 1]])
                errors.append(evaluate_multiface(held, reduced)["fit_rms_px"])
            except (ValueError, cv2.error) as error:
                failures.append({"view": held.name, "error": str(error)})
        results[model] = {
            "matrix": camera.matrix.tolist(), "distortion": camera.distortion.tolist(),
            "training_rms_px": camera.training_rms, "bound_hit": fit["bound_hit"],
            "leave_one_out_rms_px": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            "focal_relative_span": (np.ptp(values, axis=0) / [camera.matrix[0, 0], camera.matrix[1, 1]]).tolist()
            if values else None, "failures": failures}
    return {"annotations": str(path.resolve()), "sha256": sha256(path), "models": results}


def pilot_sensitivity(camera_result: dict, observations: Path, output: Path) -> dict:
    document = json.loads(observations.read_text(encoding="utf-8"))
    source = (observations.parent / document["source_video"]).resolve()
    if sha256(source) != camera_result["provenance"]["pilot_sha256"]:
        raise ValueError("Pilot observations and calibration refer to different videos.")
    if document["image_size"] != camera_result["image_size"]:
        raise ValueError("Pilot annotation resolution differs from calibration.")
    width, height, depth = document["carton_dimensions_m"]
    center = np.array([width, height, depth]) / 2
    nominal = Camera(np.array(camera_result["camera_matrix"]),
                     np.array(camera_result["distortion_coefficients"]), 0., camera_result["model"])
    cameras = [nominal]
    sensitivity = camera_result["sensitivity"]
    for index, parameters in enumerate(sensitivity["parameters_fx_fy_cx_cy"]):
        distortion = sensitivity.get("distortion_coefficients", [nominal.distortion.tolist()] *
                                     len(sensitivity["parameters_fx_fy_cx_cy"]))[index]
        cameras.append(Camera(matrix_from(np.array(parameters)), np.array(distortion), 0., nominal.model))
    results, center_sequences = [], []
    for item in document["views"]:
        extras, checks = item["fit_extra"], item["check_points"]
        xyz = np.vstack([rectangle(width, height), np.array([p["xyz_m"] for p in extras], dtype=float).reshape(-1, 3)])
        pixels = np.vstack([np.array(item["corners_px"], dtype=float),
                            np.array([p["uv_px"] for p in extras], dtype=float).reshape(-1, 2)])
        if (not np.all(np.isfinite(pixels)) or np.any(pixels < 0)
                or np.any(pixels >= document["image_size"])):
            raise ValueError("Invalid pilot image coordinates.")
        view = View(item["id"], "diagnostic", (observations.parent / item["image"]).resolve(), xyz, pixels,
                    np.array([p["xyz_m"] for p in checks], dtype=float).reshape(-1, 3),
                    np.array([p["uv_px"] for p in checks], dtype=float).reshape(-1, 2))
        centers, rotations = [], []
        for camera in cameras:
            rotation, translation = solve_pose(view, camera)
            matrix = cv2.Rodrigues(rotation)[0]
            centers.append(matrix @ center + translation)
            rotations.append(matrix)
        centers = np.array(centers)
        center_sequences.append(centers)
        distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        angles = [np.degrees(np.arccos(np.clip((np.trace(matrix @ rotations[0].T) - 1) / 2, -1, 1)))
                  for matrix in rotations]
        evaluation = evaluate_multiface(view, nominal)
        results.append({**evaluation, "nominal_center_camera_m": centers[0].tolist(),
                        "center_span_xyz_mm": (np.ptp(centers, axis=0) * 1000).tolist(),
                        "max_pairwise_center_distance_mm": float(distances.max() * 1000),
                        "max_rotation_change_from_nominal_deg": float(max(angles))})
        save_overlay(view, {"projected_face_px": evaluation["projected_fit_px"],
                            "projected_checks_px": evaluation["projected_checks_px"]}, output)
    result = {"views": results, "annotation_sha256": sha256(observations),
              "camera_variants": len(cameras), "interpretation": document["policy"]}
    if len(center_sequences) >= 2:
        displacement = center_sequences[-1] - center_sequences[0]
        result["first_to_last_displacement_length_range_mm"] = (
            np.array([np.linalg.norm(displacement, axis=1).min(),
                      np.linalg.norm(displacement, axis=1).max()]) * 1000).tolist()
    return result


def write_report(report: dict, path: Path) -> None:
    """Render saved numerical diagnostics without rerunning or changing the fit."""
    lines = ["# Calibration model and pilot checks", "", report["selection_policy"], "",
             "## Training-only comparisons", "",
             "| Annotation set | Model | Training RMS (px) | Leave-one-out RMS (px) | Focal span fx/fy |",
             "|---|---|---:|---:|---|"]
    for comparison in report["comparisons"]:
        for model, value in comparison["models"].items():
            span = value["focal_relative_span"]
            span_text = "unavailable" if span is None else "/".join(f"{p:.2%}" for p in span)
            cv_error = value["leave_one_out_rms_px"]
            cv_text = "unavailable" if cv_error is None else f"{cv_error:.2f}"
            lines.append(f"| {Path(comparison['annotations']).name} | {model} | "
                         f"{value['training_rms_px']:.2f} | {cv_text} | {span_text} |")
    pilot = report["pilot"]
    lines += ["", "## Pilot sensitivity", "", pilot["interpretation"], "",
              "| Frame | Fit RMS (px) | Reserved errors (px) | Maximum camera-frame position separation (mm) |",
              "|---|---:|---|---:|"]
    for view in pilot["views"]:
        checks = ", ".join(f"{e:.2f}" for e in view["check_errors_px"]) or "none"
        lines.append(f"| {view['id']} | {view['fit_rms_px']:.2f} | {checks} | "
                     f"{view['max_pairwise_center_distance_mm']:.2f} |")
    if "first_to_last_displacement_length_range_mm" in pilot:
        low, high = pilot["first_to_last_displacement_length_range_mm"]
        lines += ["", f"First-to-last displacement length across camera variants: {low:.2f}–{high:.2f} mm."]
    lines += ["", "These are sensitivity ranges, not measured physical errors or confidence intervals. "
              "The final pilot frame has no independent corner check. No pilot points entered camera fitting. "
              "Good reprojection does not establish near-zero metric error.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def diagnose(annotations: list[Path], camera_path: Path, pilot_observations: Path, output: Path) -> dict:
    """Compare training fits and inspect pilot sensitivity without changing labels."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {output}")
    comparisons = []
    for path in annotations:
        print(f"Training-only comparison: {path}", flush=True)
        comparisons.append(compare_training(path))
    output.mkdir(parents=True, exist_ok=True)
    camera = json.loads(camera_path.read_text(encoding="utf-8"))
    pilot = pilot_sensitivity(camera, pilot_observations, output)
    report = {"comparisons": comparisons, "pilot": pilot,
              "camera_result_sha256": sha256(camera_path),
              "selection_policy": "Keep pinhole unless radial1 improves training leave-one-out RMS by at least 10% without invalid fits. Never select a model using held-out corners."}
    (output / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    write_report(report, output / "REPORT.md")
    print(json.dumps(pilot, indent=2), flush=True)


    return report
