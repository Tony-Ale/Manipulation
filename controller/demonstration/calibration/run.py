"""Run marker-free calibration and save an auditable, quality-gated result.

Internal single-face fitting and shared quality checks; the supported CLI uses
the multi-face workflow through controller.demonstration.calibration.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from .calibration import Camera, MODELS, evaluate, fit, leave_one_out, radial_is_monotonic
from .extract import sha256
from .geometry import View, load_observations


def quality_checks(camera: Camera, size: tuple[int, int], evaluations: list[dict],
                   sensitivity: dict) -> dict:
    """Engineering screening gates, not statistical confidence intervals.

    A small face residual cannot validate depth from a planar quadrilateral.
    Independent non-coplanar corners and leave-one-view-out stability are therefore
    required too. Passing these checks still needs downstream trajectory validation.
    """
    held = [v for v in evaluations if v["split"] == "validation"]
    checks = [e for v in held for e in v["independent_errors_px"]]
    face_rms = float(np.sqrt(np.mean([v["face_rms_px"] ** 2 for v in held])))
    nominal = np.array([camera.matrix[0, 0], camera.matrix[1, 1]])
    low, high = sensitivity["parameter_min"], sensitivity["parameter_max"]
    span = None if low is None else ((np.array(high[:2]) - low[:2]) / nominal).tolist()
    gates = {
        "monotonic_radial_mapping": radial_is_monotonic(camera, size),
        "held_out_face_rms_at_most_10px": face_rms <= 10,
        "at_least_three_held_out_depth_checks": len(checks) >= 3,
        "all_held_out_depth_checks_at_most_20px": bool(checks) and max(checks) <= 20,
        "no_leave_one_out_failures": not sensitivity["failures"],
        "focal_span_at_most_10percent": span is not None and max(span) <= .10,
    }
    return {"passed": all(gates.values()), "gates": gates,
            "held_out_face_rms_px": face_rms,
            "held_out_independent_errors_px": checks,
            "leave_one_out_focal_relative_span": span,
            "interpretation": "Exploratory engineering checks; thresholds are not a pre-registered benchmark."}


def save_overlay(view: View, evaluation: dict, output: Path) -> None:
    """Show measured points and predictions without hiding independent failures."""
    frame = cv2.imread(str(view.image))
    labels = [chr(ord("A") + index) for index in range(len(view.image_points))]
    for label, xy, predicted in zip(labels, view.image_points, evaluation["projected_face_px"]):
        point = tuple(np.rint(xy).astype(int))
        cv2.circle(frame, point, 9, (0, 220, 0), 3)
        cv2.putText(frame, label, (point[0] + 10, point[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 220, 0), 2)
        cv2.drawMarker(frame, tuple(np.rint(predicted).astype(int)), (0, 220, 220),
                       cv2.MARKER_CROSS, 15, 2)
    for xy, predicted in zip(view.check_image_points, evaluation["projected_checks_px"]):
        point, projected = tuple(np.rint(xy).astype(int)), tuple(np.rint(predicted).astype(int))
        cv2.circle(frame, point, 9, (220, 0, 220), 3)
        cv2.line(frame, point, projected, (0, 0, 220), 2)
        cv2.drawMarker(frame, projected, (0, 0, 220), cv2.MARKER_CROSS, 20, 3)
    # Crops improve readability; all saved numerical coordinates remain full-resolution.
    points = np.vstack([view.image_points, view.check_image_points,
                        np.asarray(evaluation["projected_checks_px"]).reshape(-1, 2)])
    x0, y0 = np.maximum(np.floor(points.min(axis=0) - 80).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(points.max(axis=0) + 80).astype(int), frame.shape[1::-1])
    crop = frame[y0:y1, x0:x1]
    if not cv2.imwrite(str(output / f"{view.name}.png"), crop):
        raise OSError(f"Could not write overlay for {view.name}")


def run(annotations: Path, pilot: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {output}")
    document, views = load_observations(annotations)
    size = tuple(document["image_size"])
    source = (annotations.parent / document["source_video"]).resolve()
    if sha256(source) != document["source_sha256"]:
        raise ValueError("Calibration video has changed; re-extract and re-annotate its frames.")
    image_hashes = {}
    for view in views:
        frame = cv2.imread(str(view.image))
        if frame is None or frame.shape[1::-1] != size:
            raise ValueError(f"Missing or wrong-sized annotation image: {view.image}")
        image_hashes[view.name] = sha256(view.image)
    capture = cv2.VideoCapture(str(pilot))
    try:
        ok, frame = capture.read()
        if not ok or frame.shape[1::-1] != size:
            raise ValueError("Pilot must decode at the same image size as calibration.")
    finally:
        capture.release()

    training = [v for v in views if v.split == "train"]
    comparisons = {}
    cameras = {}
    for model in MODELS:
        print(f"Fitting {model} and checking leave-one-view-out stability...", flush=True)
        camera = fit(training, size, model)
        cameras[model] = camera
        comparisons[model] = {
            "matrix": camera.matrix.tolist(), "distortion": camera.distortion.tolist(),
            "training_rms_px": camera.training_rms,
            "radial_monotonic": radial_is_monotonic(camera, size),
            "leave_one_out": leave_one_out(training, size, model)}

    # Do not select a flexible lens model on the held-out data. The conservative
    # baseline stays explicit; comparisons expose whether distortion is supported.
    camera = cameras["pinhole"]
    evaluations = [evaluate(view, camera) for view in views]
    quality = quality_checks(camera, size, evaluations, comparisons["pinhole"]["leave_one_out"])
    settings_confirmed = document["camera"].get("same_lens_zoom_manual_focus_for_pilot") == "Confirmed by user"
    ready = quality["passed"] and settings_confirmed
    result = {
        "schema_version": 1,
        "status": "screening_passed" if ready else "provisional_failed_screening",
        "ready_for_metric_reconstruction": ready,
        "image_size": list(size), "camera_matrix": camera.matrix.tolist(),
        "distortion_coefficients": camera.distortion.tolist(),
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        "selected_model": "pinhole",
        "selection_reason": "Conservative fixed baseline; radial models are diagnostic comparisons, not validation-set-selected replacements.",
        "coordinates": "Original landscape pixels; x right, y down. OpenCV camera frame: X right, Y down, Z forward. Geometry is in metres.",
        "camera_settings": document["camera"], "quality": quality,
        "provenance": {"annotations": str(annotations.resolve()), "annotation_sha256": sha256(annotations),
                       "calibration_video": str(source), "calibration_sha256": sha256(source),
                       "pilot_video": str(pilot.resolve()), "pilot_sha256": sha256(pilot),
                       "image_sha256": image_hashes, "opencv_version": cv2.__version__,
                       "numpy_version": np.__version__},
        "models": comparisons, "views": evaluations,
        "limitations": [
            "Manual corner labels are approximate; five-pixel uncertainty is an assumption, not measured accuracy.",
            "The carton is treated as a rigid cuboid despite visibly imperfect edges and closure flaps.",
            "Four coplanar corners may fit well while producing an inaccurate depth or tilt.",
            "Annotations cover mainly the centre/right of the image, not the full lens field.",
            "Zero distortion is a baseline assumption, not proof that this phone video is distortion-free.",
            "Held-out points never enter fitting, but were visually inspected during diagnosis; validation is exploratory.",
            "Per-view face poses are diagnostics, not a consistent object trajectory or camera-to-floor transform.",
            "Same capture settings were confirmed by the user; video stabilisation/cropping effects are not independently measured.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    overlay_dir = output / "overlays"
    overlay_dir.mkdir()
    for view, evaluation in zip(views, evaluations):
        save_overlay(view, evaluation, overlay_dir)
    (output / "camera.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Camera calibration result", "", f"Status: **{result['status']}**.", "",
             f"Ready for metric reconstruction: **{ready}**.", "",
             f"Training face RMS: {camera.training_rms:.2f} px. Held-out face RMS: {quality['held_out_face_rms_px']:.2f} px.", "",
             "A low face-fitting error does not establish correct 3D geometry.", "",
             "## Screening gates", ""]
    lines += [f"- {name}: {'PASS' if passed else 'FAIL'}" for name, passed in quality["gates"].items()]
    lines += ["", "## Per-view errors", "", "| View | Split | Face RMS (px) | Independent corner errors (px) |",
              "|---|---|---:|---|"]
    for item in evaluations:
        errors = ", ".join(f"{value:.1f}" for value in item["independent_errors_px"]) or "none"
        lines.append(f"| {item['id']} | {item['split']} | {item['face_rms_px']:.2f} | {errors} |")
    lines += ["", "## Reading the overlays", "",
              "Green circles: labelled face corners. Yellow crosses: fitted face projections. "
              "Magenta circles: independent labels. Red crosses/lines: independent predictions/errors.",
              "", "## Limitations", ""]
    lines += [f"- {limitation}" for limitation in result["limitations"]]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{result['status']}: {output / 'camera.json'}", flush=True)
    return result


