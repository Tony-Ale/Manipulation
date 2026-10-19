"""Compare frozen cameras fairly and stress-test their training annotations.

Internal diagnostics for reviewed annotations and free/square candidate fits. This
study does not change labels, dimensions, saved cameras, or acceptance thresholds.
The two new candidates are selected using training-only corner prediction; all
historical and confirmation observations remain evaluation-only.
"""

import copy
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .calibration import Camera, radial_is_monotonic
from .diagnostics import pilot_sensitivity
from .extract import sha256
from .multiface import evaluate_multiface, fit_joint, load_multiface, matrix_from
from .run import quality_checks, save_overlay
from .run_multiface import parameters


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def camera_from_result(result: dict) -> Camera:
    return Camera(np.asarray(result["camera_matrix"], dtype=float),
                  np.asarray(result["distortion_coefficients"], dtype=float), 0., result["model"])


def video_metadata(paths: list[Path]) -> list[dict]:
    """Record decoded dimensions and sample aspect, including unspecified SAR."""
    metadata = []
    for path in paths:
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot inspect video: {path}")
            metadata.append({"path": str(path.resolve()), "sha256": sha256(path),
                             "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                             "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                             "sample_aspect_numerator": capture.get(cv2.CAP_PROP_SAR_NUM),
                             "sample_aspect_denominator": capture.get(cv2.CAP_PROP_SAR_DEN)})
        finally:
            capture.release()
    return metadata


def check_exclusion(training, held_out) -> None:
    """Catch reused frames even if renamed or copied to another path."""
    training_hashes = {sha256(view.image) for view in training}
    held_hashes = [sha256(view.image) for view in held_out]
    if len(set(held_hashes)) != len(held_hashes):
        raise ValueError("Duplicate benchmark image")
    if training_hashes.intersection(held_hashes):
        raise ValueError("Benchmark image entered camera training")


def benchmark_camera(result: dict, views, output: Path) -> dict:
    camera = camera_from_result(result)
    evaluations = [evaluate_multiface(view, camera) for view in views]
    groups = {}
    for name, confirmation in (("historical", False), ("confirmation", True)):
        subset = [v for v in evaluations if v["id"].startswith("confirmation_") == confirmation]
        errors = [error for v in subset for error in v["check_errors_px"]]
        groups[name] = {"count": len(errors), "rms_px": float(np.sqrt(np.mean(np.square(errors)))),
                        "max_px": float(max(errors)), "errors_px": errors}
    compatible = [{**v, "face_rms_px": v["fit_rms_px"],
                   "independent_errors_px": v["check_errors_px"]} for v in evaluations]
    quality = quality_checks(camera, tuple(result["image_size"]), compatible, result["sensitivity"])
    output.mkdir(parents=True)
    for view, evaluation in zip(views, evaluations):
        save_overlay(view, {"projected_face_px": evaluation["projected_fit_px"],
                            "projected_checks_px": evaluation["projected_checks_px"]}, output)
    return {"groups": groups, "quality": quality, "views": evaluations}


def training_corner_prediction(result: dict, training) -> dict:
    """Nested prediction: omit a whole view from camera fitting, then a corner
    from that view's pose fit. Only views with >=6 corners are scored so each
    predicted point has >=5 pose constraints. Reserved labels are never read.
    """
    sensitivity = result["sensitivity"]
    if len(sensitivity["omitted_views"]) != len(training) or sensitivity["failures"]:
        raise ValueError("A complete leave-one-view-out run is required for selection")
    by_name = {view.name: view for view in training}
    errors, details = [], []
    for index, name in enumerate(sensitivity["omitted_views"]):
        view = by_name[name]
        if len(view.object_points) < 6:
            continue
        camera = Camera(matrix_from(np.asarray(sensitivity["parameters_fx_fy_cx_cy"][index])),
                        np.asarray(sensitivity["distortion_coefficients"][index]), 0., result["model"])
        for corner in range(len(view.object_points)):
            keep = np.arange(len(view.object_points)) != corner
            xyz = view.object_points[keep]
            if np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 3:
                continue
            held = replace(view, object_points=xyz, image_points=view.image_points[keep],
                           check_object_points=view.object_points[corner:corner+1],
                           check_image_points=view.image_points[corner:corner+1])
            error = evaluate_multiface(held, camera)["check_errors_px"][0]
            errors.append(error)
            details.append({"view": name, "corner": corner, "error_px": error})
    if not errors:
        raise ValueError("No eligible non-coplanar training corner predictions")
    return {"count": len(errors), "rms_px": float(np.sqrt(np.mean(np.square(errors)))),
            "max_px": float(max(errors)), "predictions": details}


def perturb_training(training, sigma: float, rng):
    """Copy only training fit labels; preserve original observations and checks."""
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("Pixel noise sigma must be positive and finite")
    if any(view.split != "train" for view in training):
        raise ValueError("Perturbation fitting accepts training views only")
    return [replace(view, image_points=view.image_points + rng.normal(0, sigma, view.image_points.shape))
            for view in training]


def annotation_sensitivity(result: dict, training, sigma: float, trials: int) -> dict:
    """Deterministic noise scenarios, not estimated confidence intervals.

    Both camera models receive the same random offsets. Noise levels are stated
    assumptions, not fitted from reserved errors. Systematic deformation and
    uncertainty in the pilot labels are not captured by this experiment.
    """
    if trials < 2:
        raise ValueError("At least two perturbation trials are required")
    rng = np.random.default_rng(20261013)
    sensitivity = {"parameters_fx_fy_cx_cy": [], "distortion_coefficients": [], "failures": []}
    for trial in range(trials):
        print(f"  {result['fit']['aspect']}: sigma={sigma:g}px trial {trial+1}/{trials}", flush=True)
        noisy = perturb_training(training, sigma, rng)
        try:
            camera, details = fit_joint(noisy, tuple(result["image_size"]),
                                        result["camera_matrix"][0][0], "pinhole", result["fit"]["aspect"])
            if details["bound_hit"] or not radial_is_monotonic(camera, tuple(result["image_size"])):
                raise ValueError("Invalid perturbed calibration")
            sensitivity["parameters_fx_fy_cx_cy"].append(parameters(camera))
            sensitivity["distortion_coefficients"].append(camera.distortion.tolist())
        except (ValueError, cv2.error) as error:
            sensitivity["failures"].append({"trial": trial, "error": str(error)})
    return {"sigma_per_coordinate_px": sigma, "trials": trials, "seed": 20261013,
            "sensitivity": sensitivity,
            "interpretation": "Independent Gaussian training-label perturbations only; scenario sensitivity, not ground-truth error or a confidence interval."}


def choose_candidate(predictions: dict, results: dict) -> str:
    """Retain free intrinsics unless square improves prediction >=10% and is stable.

    This deliberately receives no benchmark or pilot results. A preference is
    not calibration acceptance: independent screening must still pass.
    """
    square = results["square"]
    stable = (not square["sensitivity"]["failures"] and not square["fit"]["bound_hit"]
              and square["quality"]["gates"]["focal_span_at_most_10percent"]
              and square["quality"]["gates"]["initialisation_focal_span_at_most_1percent"])
    better = predictions["square"]["rms_px"] <= .9 * predictions["free"]["rms_px"]
    return "square" if stable and better else "free"


def write_report(report: dict, path: Path) -> None:
    lines = ["# Controlled calibration refinement", "", report["policy"], "",
             "## Same-frame comparison", "",
             "All cameras use identical frozen pixel labels, pose solver, and reserved corners.", "",
             "| Camera | Six historical checks RMS / max (px) | Two new checks RMS / max (px) | Focal span fx / fy | Pilot movement-length span (mm) |",
             "|---|---:|---:|---:|---:|"]
    for name, value in report["cameras"].items():
        groups = value["benchmark"]["groups"]
        historical, confirmation = groups["historical"], groups["confirmation"]
        span = value["benchmark"]["quality"]["leave_one_out_focal_relative_span"]
        low, high = value["pilot"]["first_to_last_displacement_length_range_mm"]
        lines.append(f"| {name} | {historical['rms_px']:.2f} / {historical['max_px']:.2f} | "
                     f"{confirmation['rms_px']:.2f} / {confirmation['max_px']:.2f} | "
                     f"{span[0]:.2%} / {span[1]:.2%} | {high-low:.2f} ({low:.2f}-{high:.2f}) |")
    lines += ["", "## Training-only selection", "",
              "Omit each scored view from calibration, then predict each corner using at least five other noncoplanar pose points. "
              "Use no historical, confirmation, or pilot labels for selection. Prefer square only for >=10% lower prediction RMS "
              "with passing focal stability and initialisation checks.", ""]
    for name, value in report["training_predictions"].items():
        lines.append(f"- {name}: {value['rms_px']:.2f} px RMS across {value['count']} training-only corner predictions.")
    lines += ["", f"Preferred new candidate: **{report['preferred_candidate']}** (not automatic acceptance).", "",
              "## Annotation perturbation scenarios", "",
              "Independent Gaussian offsets per training-label coordinate, fixed random seed. "
              "These are hypothetical noise scenarios, not measured annotation uncertainty or confidence intervals.", "",
              "| Candidate | Sigma (px) | Successful / requested trials | Pilot movement-length span (mm) |",
              "|---|---:|---:|---:|"]
    for name, cases in report["perturbations"].items():
        for case in cases:
            successes = len(case["sensitivity"]["parameters_fx_fy_cx_cy"])
            span = "unavailable"
            if case["pilot"] is not None:
                low, high = case["pilot"]["first_to_last_displacement_length_range_mm"]
                span = f"{high-low:.2f}"
            lines.append(f"| {name} | {case['sigma_per_coordinate_px']:g} | {successes}/{case['trials']} | {span} |")
    preferred = report["cameras"][report["preferred_candidate"]]["benchmark"]["quality"]
    lines += ["", "## Acceptance and limitations", "",
              f"Preferred candidate passes common-benchmark engineering screening: **{preferred['passed']}**.", ""]
    lines += [f"- {key}: {'PASS' if value else 'FAIL'}" for key, value in preferred["gates"].items()]
    lines += ["", "- No near-zero metric accuracy claim is supported. Camera position and motion ranges measure sensitivity, not physical error.",
              "- New confirmation frames are temporally near training poses; this is not a new recording/session test.",
              "- The 71.5-second confirmation view has only four fitted corners; its pose is weakly constrained.",
              "- Historical checks have already been inspected in prior work and are development evidence, not blind tests.",
              "- Shared image-edge evidence can correlate training labels. Noise trials do not model systematic carton deformation or pilot-label errors.",
              "- Video metadata leaves sample aspect unspecified (OpenCV SAR 0/1). Equal focal lengths remain a tested hypothesis, not verified phone intrinsics.",
              "- The AP3P fallback fixes a minimal-point initialisation failure; check labels never select the pose.",
              "- Original recordings, measurements, annotations and earlier result directories remain intact.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_study(audited: Path, benchmark: Path, candidates: dict[str, Path],
              historical: dict[str, Path], pilot: Path, output: Path, trials: int = 12) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {output}")
    if trials < 2:
        raise ValueError("At least two perturbation trials are required")
    document, training_views = load_multiface(audited)
    training = [view for view in training_views if view.split == "train"]
    benchmark_document, benchmark_views = load_multiface(benchmark)
    held = [view for view in benchmark_views if view.split == "validation"]
    output.mkdir(parents=True, exist_ok=True)
    results = {name: read_json(path) for name, path in candidates.items()}
    for name, result in results.items():
        if result["provenance"]["annotation_sha256"] != sha256(audited):
            raise ValueError("New camera annotations do not match audited inputs")
        if result["fit"]["aspect"] != name:
            raise ValueError("Candidate name and fitted aspect constraint differ")
    predictions = {name: training_corner_prediction(result, training) for name, result in results.items()}
    preferred = choose_candidate(predictions, results)
    # Record the choice before evaluating any reserved data.
    save_json(output / "training_selection.json", {"preferred_candidate": preferred, "predictions": predictions})
    report = {"policy": "Dimensions fixed at 128 x 89 x 40 mm. No benchmark points enter camera fitting or model selection. "
              "No thresholds relaxed. No source recordings modified.",
              "preferred_candidate": preferred, "training_predictions": predictions,
              "benchmark_sha256": sha256(benchmark), "audited_sha256": sha256(audited),
              "cameras": {}, "perturbations": {}}
    sources = [audited.parent / document["source_video"]]
    sources.extend(audited.parent / entry["source_video"] for entry in document.get("additional_sources", []))
    sources.append(pilot.parent / read_json(pilot)["source_video"])
    report["video_metadata"] = video_metadata(sources)
    expected_hashes = [document["source_sha256"]]
    expected_hashes.extend(entry["source_sha256"] for entry in document.get("additional_sources", []))
    expected_hashes.append(results["free"]["provenance"]["pilot_sha256"])
    if any(meta["sha256"] != expected for meta, expected in zip(report["video_metadata"], expected_hashes)):
        raise ValueError("A source recording changed since annotation/calibration")
    for name, path in {**historical, **candidates}.items():
        print(f"Common benchmark and pilot: {name}", flush=True)
        result = read_json(path)
        if (result["image_size"] != benchmark_document["image_size"]
                or result["carton_dimensions_m"] != benchmark_document["carton_dimensions_m"]):
            raise ValueError("Camera and common benchmark geometry/resolution differ")
        source_annotations = Path(result["provenance"]["annotations"])
        if sha256(source_annotations) != result["provenance"]["annotation_sha256"]:
            raise ValueError(f"Historical annotations changed: {source_annotations}")
        _, source_views = load_multiface(source_annotations)
        check_exclusion([v for v in source_views if v.split == "train"], held)
        directory = output / name
        directory.mkdir()
        evaluation = benchmark_camera(result, held, directory / "overlays")
        pilot_report = pilot_sensitivity(result, pilot, directory)
        entry = {"camera_path": str(path.resolve()), "camera_sha256": sha256(path),
                 "benchmark": evaluation, "pilot": pilot_report}
        report["cameras"][name] = entry
        save_json(directory / "comparison.json", entry)
    for name, result in results.items():
        report["perturbations"][name] = []
        for sigma in (2., 5.):
            case = annotation_sensitivity(result, training, sigma, trials)
            variant = copy.deepcopy(result)
            variant["sensitivity"] = case["sensitivity"]
            directory = output / name / f"noise_{sigma:g}px"
            directory.mkdir()
            # An empty ensemble must never masquerade as zero uncertainty.
            case["pilot"] = None
            if case["sensitivity"]["parameters_fx_fy_cx_cy"]:
                case["pilot"] = pilot_sensitivity(variant, pilot, directory)
                case["pilot"]["interpretation"] = case["interpretation"]
            report["perturbations"][name].append(case)
            save_json(directory / "sensitivity.json", case)
    save_json(output / "study.json", report)
    write_report(report, output / "REPORT.md")
    print(f"Complete: {output / 'REPORT.md'}", flush=True)
    return report


