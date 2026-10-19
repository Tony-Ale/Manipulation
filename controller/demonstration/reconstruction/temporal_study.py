"""Reproducible validation of fixed-camera temporal gap reconstruction.

Development and audit blocks are excluded together from fitting. A weight is
chosen on development pixels before audit scores are computed. The recording
and earlier audit have already been inspected: this is within-video comparative
validation, not a fresh recording or independent metric ground truth.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
import scipy
from scipy.spatial.transform import Rotation
import yaml

from controller.demonstration.calibration.extract import sha256
from controller.demonstration.tracking.data import save_json
from controller.demonstration.reconstruction.gap_study import METHODS, folds, predict, runs, score
from controller.demonstration.reconstruction.temporal_pose import fit_gap
from environment.config import ROOT, UniqueLoader


def load_config(path):
    config = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    fields = {"schema_version", "trajectory", "observations", "inputs", "output", "solver", "validation"}
    if not isinstance(config, dict) or set(config) != fields or type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Unexpected temporal-study configuration fields/version")
    for name in ("trajectory", "observations", "inputs", "output"):
        if not isinstance(config[name], str) or not config[name].strip():
            raise ValueError(f"{name} must be a nonempty path")
    solver = config["solver"]
    if not isinstance(solver, dict) or set(solver) != {"max_nfev", "ftol", "xtol", "gtol", "robust_scale_px"}:
        raise ValueError("Unexpected solver settings")
    if type(solver["max_nfev"]) is not int or solver["max_nfev"] < 1:
        raise ValueError("max_nfev must be a positive integer")
    for name in ("ftol", "xtol", "gtol", "robust_scale_px"):
        value = solver[name]
        if type(value) not in (int, float) or not np.isfinite(value) or value <= np.finfo(float).eps:
            raise ValueError(f"{name} must be positive and above machine precision")
    validation = config["validation"]
    if not isinstance(validation, dict) or set(validation) != {"weights_s3", "holdout_block_frames", "initializations", "robust_scale_factors"}:
        raise ValueError("Unexpected validation settings")
    for name in ("weights_s3", "robust_scale_factors"):
        values = validation[name]
        if (not isinstance(values, list) or not values
                or any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{name} must contain distinct positive finite numbers")
    if type(validation["holdout_block_frames"]) is not int or validation["holdout_block_frames"] < 1:
        raise ValueError("holdout_block_frames must be a positive integer")
    initializations = validation["initializations"]
    if (not isinstance(initializations, list) or not initializations
            or any(i not in METHODS for i in initializations)
            or len(set(initializations)) != len(initializations)):
        raise ValueError("Unknown or duplicate initialization")
    return config


def partition(start, stop, block_frames):
    """Disjoint whole-frame blocks; unused audit pixels cannot affect tuning."""
    return {name: [i for i in range(start, stop) if ((i - start) // block_frames) % 3 == group]
            for group, name in enumerate(("development", "audit", "fit"))}


def evaluate(poses, start, indices, obs, points, camera):
    return score(poses[np.asarray(indices, dtype=int) - start], indices, obs, points, camera)


def choose_weight(records, weights):
    """Macro-average development gap RMS; disqualify nonconverged scored fits."""
    ranking = []
    for weight in weights:
        scored = [r for r in records if r["weight_s3"] == weight
                  and r["development"]["corners"] > 0]
        eligible = bool(scored) and all(r["solver"]["usable_solver_result"] for r in scored)
        ranking.append({"weight_s3": weight, "eligible": eligible,
                        "mean_development_gap_rms_px": float(np.mean(
                            [r["development"]["rms_px"] for r in scored])) if scored else None})
    candidates = [r for r in ranking if r["eligible"]]
    selected = min(candidates, key=lambda r: r["mean_development_gap_rms_px"])["weight_s3"] if candidates else None
    return selected, ranking


def run(config_path):
    config = load_config(config_path)
    output = ROOT / config["output"]
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    paths = {name: ROOT / config[name] for name in ("trajectory", "observations", "inputs")}
    hashes = {name: sha256(path) for name, path in paths.items()}
    trajectory, observations, inputs = [json.loads(path.read_text()) for path in paths.values()]
    if (trajectory["provenance"] != inputs["provenance"]
            or hashes["observations"] != trajectory["provenance"]["observations_sha256"]
            or observations["video_sha256"] != trajectory["provenance"]["video_sha256"]):
        raise ValueError("Source provenance mismatch")
    rows, obs = trajectory["frames"], observations["frames"]
    if len(rows) != len(obs) or not rows or any(
            r["frame"] != i or o["frame"] != i or r["timestamp_seconds"] != o["timestamp_seconds"]
            for i, (r, o) in enumerate(zip(rows, obs))):
        raise ValueError("Frame identities/timestamps do not align")
    times = np.array([r["timestamp_seconds"] for r in rows])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid source timestamps")
    valid = [r["pose_valid_for_diagnostics"] and r["T_camera_carton"] is not None for r in rows]
    gaps = [(int(a), int(b)) for a, b in runs(np.logical_not(valid))]
    if not gaps:
        raise ValueError("Source has no missing intervals to study")
    for start, stop in gaps:
        if not all(0 <= i < len(rows) and valid[i] for i in (start - 2, start - 1, stop, stop + 1)):
            raise ValueError("Unbracketed gap: cannot reconstruct without extrapolation")
    camera_doc = inputs["camera"]
    camera = (np.asarray(camera_doc["camera_matrix"], dtype=float),
              np.asarray(camera_doc["distortion_coefficients"], dtype=float))
    dimensions = camera_doc["carton_dimensions_m"]
    points = {p["id"]: p["xyz_m"] for p in observations["points"] if p["object"] == "carton"}
    if not points or camera[0].shape != (3, 3) or not all(np.isfinite(x).all() for x in camera):
        raise ValueError("Invalid camera or object geometry")
    settings, validation = config["solver"], config["validation"]
    initialization = validation["initializations"][0]
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "snapshot"
    snapshot.mkdir()
    for name, path in paths.items():
        shutil.copy2(path, snapshot / (name + ".json"))
    for relative in ("controller/demonstration/reconstruction/temporal_pose.py",
                     "controller/demonstration/reconstruction/temporal_study.py",
                     "controller/demonstration/reconstruction/gap_study.py",
                     "controller/demonstration/reconstruction/pose.py", "environment/config.py",
                     "controller/demonstration/calibration/extract.py",
                     "controller/demonstration/tracking/data.py", "tests/test_temporal_pose.py"):
        source = ROOT / relative
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    shutil.copy2(config_path, output / "config.yaml")
    report = {
        "status": "running", "ready_for_robot_execution": False,
        "source_sha256": hashes, "configuration": config,
        "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__},
        "development": [], "audit": [], "blocked_checks": [], "reconstruction": [],
        "limitations": [
            "Same recording and correlated tracking; not independent 3D ground truth.",
            "Previously exposed audit windows are reused comparative checks, not a fresh test set.",
            "Outside raw poses and camera stay fixed; anchor and calibration uncertainty remain.",
            "Smoothness is a prior, not evidence of the actual hidden motion.",
            "No observed endpoint is changed; the final support discrepancy remains.",
            "No floor, desired goal, grasp or success constraint is included.",
            "Sensitivity spreads are not calibrated confidence intervals.",
        ],
    }

    def checkpoint():
        save_json(output / "study.json", report)

    def fit(start, stop, frames, weight, initial=initialization, solver=settings):
        print(f"Fit {start}:{stop} weight={weight} init={initial} scale={solver['robust_scale_px']}", flush=True)
        return fit_gap(rows, obs, points, dimensions, camera, start, stop, frames, weight, solver, initial)

    checkpoint()
    heldout_predictions = {}
    for weight in validation["weights_s3"]:
        for start, stop in gaps:
            split = partition(start, stop, validation["holdout_block_frames"])
            poses, diagnostics = fit(start, stop, split["fit"], weight)
            heldout_predictions[(weight, start)] = poses
            report["development"].append({"start": start, "stop": stop, "weight_s3": weight,
                "split": split, "solver": diagnostics,
                "development": evaluate(poses, start, split["development"], obs, points, camera)})
            checkpoint()
    selected, ranking = choose_weight(report["development"], validation["weights_s3"])
    report["selected_weight_s3"] = selected
    report["development_ranking"] = ranking
    report["selection_at_grid_boundary"] = selected in (
        min(validation["weights_s3"]), max(validation["weights_s3"])) if selected is not None else False
    # Selection is now frozen. Audit observations were excluded from all fits,
    # were never used to initialize poses, and were not scored above.
    checkpoint()
    if selected is not None:
        for start, stop in gaps:
            split = partition(start, stop, validation["holdout_block_frames"])
            anchors = [start - 2, start - 1, stop, stop + 1]
            baseline = predict(rows, anchors, list(range(start, stop)), initialization)
            report["audit"].append({"start": start, "stop": stop,
                "temporal": evaluate(heldout_predictions[(selected, start)], start, split["audit"], obs, points, camera),
                "interpolation": evaluate(baseline, start, split["audit"], obs, points, camera)})
        checkpoint()
        # Completely withheld blocks reproduce the earlier interpolation study.
        # In particular, a long near-static block cannot establish placement accuracy.
        for fold in folds(valid, sorted({b - a for a, b in gaps})):
            start, stop = fold["start"], fold["stop"]
            poses, diagnostics = fit(start, stop, [], selected)
            indices = list(range(start, stop))
            baseline = predict(rows, fold["anchors"], indices, initialization)
            report["blocked_checks"].append({**fold, "solver": diagnostics,
                "temporal": evaluate(poses, start, indices, obs, points, camera),
                "interpolation": evaluate(baseline, start, indices, obs, points, camera)})
            checkpoint()
        # Refit all available gap pixels only AFTER evaluation. This residual is
        # fitting quality, never reported as held-out accuracy.
        for start, stop in gaps:
            poses, diagnostics = fit(start, stop, range(start, stop), selected)
            indices = list(range(start, stop))
            item = {"start": start, "stop": stop, "solver": diagnostics,
                    "fit_residual": evaluate(poses, start, indices, obs, points, camera),
                    "sensitivity": [], "frames": []}
            for index, pose in zip(indices, poses):
                count = sum(p["valid"] and p["id"] in points for p in obs[index]["points"])
                item["frames"].append({"frame": index, "timestamp_seconds": rows[index]["timestamp_seconds"],
                    "T_camera_carton_inferred": pose.tolist(), "visible_corner_count": count,
                    "evidence": "image_constrained_inference" if count else "smoothness_prior_only",
                    "solver_usable": diagnostics["usable_solver_result"],
                    "metric_valid": False, "ready_for_robot_execution": False})
            variants = [(w, initialization, settings) for w in validation["weights_s3"] if w != selected]
            variants += [(selected, initial, settings) for initial in validation["initializations"][1:]]
            variants += [(selected, initialization, {**settings, "robust_scale_px": settings["robust_scale_px"] * factor})
                         for factor in validation["robust_scale_factors"] if factor != 1]
            for weight, initial, solver in variants:
                alternative, diagnostic = fit(start, stop, indices, weight, initial, solver)
                angle = Rotation.from_matrix(alternative[:, :3, :3] @ poses[:, :3, :3].transpose(0, 2, 1)).magnitude()
                item["sensitivity"].append({"solver": diagnostic, "robust_scale_px": solver["robust_scale_px"],
                    "max_origin_translation_difference_m": float(np.linalg.norm(alternative[:, :3, 3] - poses[:, :3, 3], axis=1).max()),
                    "max_rotation_difference_deg": float(np.rad2deg(angle).max())})
            report["reconstruction"].append(item)
            checkpoint()
    if any(sha256(path) != hashes[name] for name, path in paths.items()):
        raise RuntimeError("Source changed while the study was running")
    report["status"] = "diagnostic_complete" if selected is not None else "no_converged_development_candidate"
    solver_records = ([r["solver"] for r in report["development"]]
                      + [r["solver"] for r in report["blocked_checks"]]
                      + [r["solver"] for r in report["reconstruction"]]
                      + [s["solver"] for r in report["reconstruction"] for s in r["sensitivity"]])
    report["solver_summary"] = {"fits": len(solver_records),
                                "unusable_fits": sum(not s["usable_solver_result"] for s in solver_records)}
    report["snapshot_sha256"] = {str(p.relative_to(snapshot)): sha256(p) for p in snapshot.rglob("*") if p.is_file()}
    checkpoint()
    write_report(output, report)
    return report


def write_report(output, report):
    def number(value):
        return "no observations" if value is None else f"{value:.3f}"
    lines = ["# Temporal reconstruction study", "", f"Status: `{report['status']}`. Robot execution remains disabled.",
             "", f"Development-selected weight: {report.get('selected_weight_s3')} s³.", "",
             "## Held-out actual-gap pixels", "", "Both development and audit blocks were excluded from fitting and initialization.", "",
             "| Missing frames (inclusive) | Audit corners | Interpolation RMS px | Temporal RMS px |",
             "|---|---:|---:|---:|"]
    for row in report["audit"]:
        lines.append(f"| {row['start']}–{row['stop'] - 1} | {row['temporal']['corners']} | "
                     f"{number(row['interpolation']['rms_px'])} | {number(row['temporal']['rms_px'])} |")
    lines += ["", "## Full-gap fit (not validation)", ""]
    for row in report["reconstruction"]:
        lines.append(f"- {row['start']}–{row['stop'] - 1}: {number(row['fit_residual']['rms_px'])} px; "
                     f"solver converged: {row['solver']['converged']}.")
    lines += ["", "## Sensitivity (not confidence bounds)", "",
              "Maximum differences from the selected full-data fit across tested weights, initializations and robust scales.",
              "Translation refers to the carton-coordinate origin, not its centre.", "",
              "| Gap | Max translation difference mm | Max rotation difference degrees | Unusable alternatives |",
              "|---|---:|---:|---:|"]
    for row in report["reconstruction"]:
        variants = row["sensitivity"]
        translation = max((s["max_origin_translation_difference_m"] for s in variants), default=0) * 1000
        rotation = max((s["max_rotation_difference_deg"] for s in variants), default=0)
        failed = sum(not s["solver"]["usable_solver_result"] for s in variants)
        lines.append(f"| {row['start']}–{row['stop'] - 1} | {translation:.2f} | {rotation:.2f} | {failed} |")
    lines += ["", f"Solver summary: {report.get('solver_summary', 'see JSON')}",
              f"Selected weight at tested grid boundary: {report.get('selection_at_grid_boundary', 'not recorded')}. "
              "This is not evidence of a globally optimal regularization weight.", "",
              "## Completely hidden blocks", "",
              "Reused interpolation-study windows; mean block RMS in pixels. These checks were not used to select the weight.", "",
              "| Split | Frames hidden | Blocks | Interpolation | Temporal |",
              "|---|---:|---:|---:|---:|"]
    checks = report["blocked_checks"]
    for split in ("development", "audit"):
        for length in sorted({r["length"] for r in checks}):
            group = [r for r in checks if r["split"] == split and r["length"] == length]
            if group:
                lines.append(f"| {split} | {length} | {len(group)} | "
                             f"{np.mean([r['interpolation']['rms_px'] for r in group]):.3f} | "
                             f"{np.mean([r['temporal']['rms_px'] for r in group]):.3f} |")
    lines += ["", "## Limitations", ""] + ["- " + x for x in report["limitations"]]
    lines += ["", "The JSON records solver failures, all blocked checks, per-frame provenance and sensitivity;",
              "no source poses, calibration, controller or RL files were changed."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/stage4/temporal_study.yaml")
    result = run(parser.parse_args().config)
    print(json.dumps({k: result[k] for k in ("status", "selected_weight_s3", "ready_for_robot_execution")}))
