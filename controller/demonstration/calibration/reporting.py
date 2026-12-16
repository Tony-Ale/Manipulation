"""Quality checks and overlays for the multi-face camera fit."""

from pathlib import Path

import cv2
import numpy as np

from .calibration import Camera, radial_is_monotonic
from .geometry import View


def quality_checks(camera: Camera, size: tuple[int, int], evaluations: list[dict],
                   sensitivity: dict) -> dict:
    """Engineering screening gates, not statistical confidence intervals.

    A small face residual cannot validate depth from a planar quadrilateral.
    Independent non-coplanar corners and leave-one-view-out stability are therefore
    required too. Passing these checks still needs downstream trajectory validation.
    """
    held = [v for v in evaluations if v["split"] == "validation"]
    checks = [e for v in held for e in v["check_errors_px"]]
    face_rms = float(np.sqrt(np.mean([v["fit_rms_px"] ** 2 for v in held])))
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
    for label, xy, predicted in zip(labels, view.image_points, evaluation["projected_fit_px"]):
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
