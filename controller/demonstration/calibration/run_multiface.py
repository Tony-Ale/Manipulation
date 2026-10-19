"""Run audited multi-face calibration without overwriting earlier experiments."""

import json
from pathlib import Path

import cv2
import numpy as np

from .extract import sha256
from .calibration import Camera, radial_is_monotonic
from .multiface import evaluate_multiface, fit_joint, load_multiface
from .run import quality_checks, save_overlay


def parameters(camera: Camera) -> list[float]:
    return [float(camera.matrix[0, 0]), float(camera.matrix[1, 1]),
            float(camera.matrix[0, 2]), float(camera.matrix[1, 2])]


def run(annotations: Path, pilot: Path, output: Path, model: str = "pinhole",
        aspect: str = "free") -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {output}")
    document, views = load_multiface(annotations)
    size = tuple(document["image_size"])
    source = (annotations.parent / document["source_video"]).resolve()
    if sha256(source) != document["source_sha256"]:
        raise ValueError("Source video changed; annotations must be rechecked.")
    additional_sources = []
    for entry in document.get("additional_sources", []):
        path = (annotations.parent / entry["source_video"]).resolve()
        digest = sha256(path)
        if digest != entry["source_sha256"]:
            raise ValueError(f"Additional source video changed: {path}")
        additional_sources.append({"path": str(path), "sha256": digest})
    image_hashes = {}
    for view in views:
        frame = cv2.imread(str(view.image))
        if frame is None or frame.shape[1::-1] != size:
            raise ValueError(f"Missing or incorrectly sized frame: {view.image}")
        image_hashes[view.name] = sha256(view.image)
    capture = cv2.VideoCapture(str(pilot))
    try:
        success, frame = capture.read()
        if not success or frame.shape[1::-1] != size:
            raise ValueError("Pilot video must have the same decoded image size.")
    finally:
        capture.release()

    training = [view for view in views if view.split == "train"]
    starts = []
    for focal in (.5 * size[0], .8 * size[0], 1.1 * size[0]):
        print(f"Joint fit, initial focal length {focal:.0f}px...", flush=True)
        camera, details = fit_joint(training, size, focal, model, aspect)
        starts.append((camera, details))
    camera, fit_details = min(starts, key=lambda entry: entry[1]["robust_cost"])
    start_values = np.array([parameters(entry[0]) for entry in starts])
    sensitivity = {"parameters_fx_fy_cx_cy": [], "distortion_coefficients": [],
                   "omitted_views": [], "failures": []}
    for index, held in enumerate(training):
        print(f"Sensitivity check: omit {held.name}...", flush=True)
        try:
            reduced, info = fit_joint(training[:index] + training[index+1:], size,
                                      camera.matrix[0, 0], model, aspect)
            if info["bound_hit"]:
                raise ValueError("Parameter bound hit")
            if not radial_is_monotonic(reduced, size):
                raise ValueError("Non-monotonic radial mapping")
            sensitivity["parameters_fx_fy_cx_cy"].append(parameters(reduced))
            sensitivity["distortion_coefficients"].append(reduced.distortion.tolist())
            sensitivity["omitted_views"].append(held.name)
        except (ValueError, cv2.error) as error:
            sensitivity["failures"].append({"id": held.name, "error": str(error)})
    values = np.asarray(sensitivity["parameters_fx_fy_cx_cy"])
    sensitivity["parameter_min"] = values.min(axis=0).tolist() if len(values) else None
    sensitivity["parameter_max"] = values.max(axis=0).tolist() if len(values) else None
    evaluations = [evaluate_multiface(view, camera) for view in views]
    # Reuse the original thresholds, not relaxed thresholds chosen after seeing data.
    compatible = [{**item, "face_rms_px": item["fit_rms_px"],
                   "independent_errors_px": item["check_errors_px"]} for item in evaluations]
    quality = quality_checks(camera, size, compatible, sensitivity)
    quality["gates"]["no_parameter_bound_hit"] = not any(info["bound_hit"] for _, info in starts)
    start_span = np.ptp(start_values[:, :2], axis=0) / np.asarray(parameters(camera)[:2])
    quality["gates"]["initialisation_focal_span_at_most_1percent"] = bool(max(start_span) <= .01)
    quality["passed"] = all(quality["gates"].values())
    confirmed = document["camera"].get("same_lens_zoom_manual_focus_for_pilot") == "Confirmed by user"
    ready = quality["passed"] and confirmed
    result = {
        "schema_version": 2, "status": "screening_passed" if ready else "provisional_failed_screening",
        "ready_for_metric_reconstruction": ready, "image_size": list(size),
        "camera_matrix": camera.matrix.tolist(), "distortion_coefficients": camera.distortion.tolist(),
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        "model": camera.model, "carton_dimensions_m": document["carton_dimensions_m"],
        "camera_settings": document["camera"], "quality": quality,
        "fit": fit_details, "initialisations": [
            {"parameters_fx_fy_cx_cy": parameters(c), **info} for c, info in starts],
        "sensitivity": sensitivity, "views": evaluations,
        "coordinates": "Original landscape pixels. Camera X right, Y down, Z forward. Per-view local cuboid axes in metres; not a common trajectory frame.",
        "validation_policy": document["policy"],
        "provenance": {"annotations": str(annotations.resolve()), "annotation_sha256": sha256(annotations),
                       "calibration_video": str(source), "calibration_sha256": sha256(source),
                       "pilot_video": str(pilot.resolve()), "pilot_sha256": sha256(pilot),
                       "image_sha256": image_hashes, "additional_sources": additional_sources,
                       "opencv_version": cv2.__version__,
                       "numpy_version": np.__version__},
        "limitations": [
            "Manual corner annotations and carton rigidity are approximate; the dimensions are fixed, not estimated.",
            "Held-out frames may be near training times in the same recording; check the annotation policy for the split history.",
            "Single-face training views supplement the multi-face geometry; held-out observations never enter intrinsic fitting.",
            "Some held-out poses may use only four fitted corners; reserved corners provide limited validation.",
            "The chosen low-order lens model is an assumption, not proof of full-field lens accuracy.",
            "A good corner prediction does not establish metric depth accuracy. Leave-one-view-out spans are sensitivity diagnostics, not confidence intervals.",
            "Old single-face check points reused for training are no longer independent; old error numbers are not directly comparable.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    overlays = output / "overlays"
    overlays.mkdir()
    for view, evaluation in zip(views, evaluations):
        save_overlay(view, {"projected_face_px": evaluation["projected_fit_px"],
                            "projected_checks_px": evaluation["projected_checks_px"]}, overlays)
    (output / "camera.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Multi-face calibration", "", f"Status: **{result['status']}**.", "",
             f"Ready for metric reconstruction: **{ready}**.", "",
             f"Dimensions held fixed at {document['carton_dimensions_m']} metres. No videos modified.", "",
             f"Joint training RMS: {camera.training_rms:.2f} px (robust loss, 5 px scale).", "",
             "## Screening", ""]
    lines += [f"- {name}: {'PASS' if passed else 'FAIL'}" for name, passed in quality["gates"].items()]
    lines += ["", f"Leave-one-view-out focal spans: {quality['leave_one_out_focal_relative_span']}.", "",
              "## Per-view results", "", "| Frame | Split | Fitted-point RMS (px) | Reserved-corner errors (px) |",
              "|---|---|---:|---|"]
    for item in evaluations:
        checks = ", ".join(f"{value:.2f}" for value in item["check_errors_px"]) or "none"
        lines.append(f"| {item['id']} | {item['split']} | {item['fit_rms_px']:.2f} | {checks} |")
    lines += ["", "Green: fitted labels; yellow: fitted projections. Magenta: reserved labels; red: reserved predictions.",
              "", "## Interpretation", "", document["policy"], ""]
    lines += [f"- {item}" for item in result["limitations"]]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{result['status']}: {output / 'REPORT.md'}", flush=True)
    return result


