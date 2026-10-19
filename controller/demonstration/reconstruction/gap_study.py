"""Blocked image-space validation of pose interpolation; never repairs task goals.

Raw per-frame poses are anchors. Smoothed poses and hidden-block poses are never
inputs to prediction. Scores measure agreement with tracked pixels, not 3D truth.
"""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline, Slerp
import yaml

from controller.demonstration.calibration.extract import sha256
from controller.demonstration.tracking.data import save_json
from controller.demonstration.reconstruction.pose import project
from environment.config import ROOT, UniqueLoader

METHODS = ("linear_slerp", "pchip_slerp", "pchip_rotation_spline")


def interpolate(times, matrices, query, method):
    """Interpolate SE(3) components without extrapolating or imposing support."""
    times, matrices, query = map(lambda x: np.asarray(x, dtype=float),
                                (times, matrices, query))
    if (method not in METHODS or times.ndim != 1 or len(times) < 2
            or matrices.shape != (len(times), 4, 4) or query.ndim != 1
            or not all(np.isfinite(x).all() for x in (times, matrices, query))
            or np.any(np.diff(times) <= 0) or np.any(query < times[0])
            or np.any(query > times[-1])):
        raise ValueError("Invalid interpolation inputs or extrapolation requested")
    rotations = matrices[:, :3, :3]
    if (not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3))
            or not np.allclose(np.linalg.det(rotations), 1)
            or not np.allclose(matrices[:, 3], [0, 0, 0, 1])):
        raise ValueError("Anchors must be rigid transforms")
    if method == "linear_slerp":
        positions = np.column_stack([np.interp(query, times, matrices[:, j, 3])
                                     for j in range(3)])
    else:
        positions = PchipInterpolator(times, matrices[:, :3, 3], axis=0,
                                      extrapolate=False)(query)
    rotation_method = RotationSpline if method.endswith("rotation_spline") else Slerp
    result = np.tile(np.eye(4), (len(query), 1, 1))
    result[:, :3, :3] = rotation_method(times, Rotation.from_matrix(rotations))(query).as_matrix()
    result[:, :3, 3] = positions
    return result


def runs(valid):
    """Return half-open contiguous runs of true values."""
    edges = np.diff(np.r_[False, valid, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def folds(valid, lengths):
    """Split each run before masking, keeping development/audit anchors disjoint.

    Each prediction has two adjacent anchors on either side. Windows of a given
    length do not overlap; lengths share data and are not independent trials.
    """
    result = []
    for start, stop in runs(valid):
        middle = (start + stop) // 2
        for split, lo, hi in (("development", start, middle), ("audit", middle, stop)):
            for length in lengths:
                for first in range(lo + 2, hi - length - 1, length + 4):
                    last = first + length
                    result.append(dict(split=split, length=int(length),
                                       start=int(first), stop=int(last),
                                       anchors=[first - 2, first - 1, last, last + 1]))
    return result


def predict(rows, anchors, indices, method):
    return interpolate([rows[i]["timestamp_seconds"] for i in anchors],
                       [rows[i]["T_camera_carton"]["matrix"] for i in anchors],
                       [rows[i]["timestamp_seconds"] for i in indices], method)


def score(predictions, indices, observations, points, camera):
    residuals = []
    for matrix, index in zip(predictions, indices):
        visible = [p for p in observations[index]["points"]
                   if p["valid"] and p["id"] in points]
        if not visible:
            continue
        xyz = np.asarray([points[p["id"]] for p in visible])
        if np.any((xyz @ matrix[:3, :3].T + matrix[:3, 3])[:, 2] <= 0):
            raise ValueError("Prediction projects behind camera")
        uv = np.asarray([p["uv_px"] for p in visible])
        residuals.extend(np.linalg.norm(project(matrix, xyz, camera) - uv, axis=1))
    return {"corners": len(residuals), "rms_px":
            float(np.sqrt(np.mean(np.square(residuals)))) if residuals else None}


def run(config_path):
    config_path = Path(config_path)
    config = yaml.load(config_path.read_text(), Loader=UniqueLoader)
    keys = {"schema_version", "trajectory", "observations", "inputs", "output"}
    if not isinstance(config, dict) or set(config) != keys or type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Unexpected gap-study configuration fields/version")
    if any(not isinstance(config[k], str) or not config[k] for k in keys - {"schema_version"}):
        raise ValueError("Paths must be nonempty strings")
    paths = {k: ROOT / config[k] for k in ("trajectory", "observations", "inputs")}
    trajectory, observations, inputs = [json.loads(paths[k].read_text()) for k in paths]
    if (trajectory["provenance"] != inputs["provenance"]
            or sha256(paths["observations"]) != trajectory["provenance"]["observations_sha256"]):
        raise ValueError("Source provenance mismatch")
    rows, obs = trajectory["frames"], observations["frames"]
    if len(rows) != len(obs) or any(r["frame"] != i or o["frame"] != i
                                  or r["timestamp_seconds"] != o["timestamp_seconds"]
                                  for i, (r, o) in enumerate(zip(rows, obs))):
        raise ValueError("Frame identities/timestamps do not align")
    valid = [r["pose_valid_for_diagnostics"] and r["T_camera_carton"] is not None for r in rows]
    gaps = runs(np.logical_not(valid))
    lengths = sorted({int(b - a) for a, b in gaps})
    camera = (np.asarray(inputs["camera"]["camera_matrix"]),
              np.asarray(inputs["camera"]["distortion_coefficients"]))
    points = {p["id"]: p["xyz_m"] for p in observations["points"] if p["object"] == "carton"}
    records = []
    for fold in folds(valid, lengths):
        indices = list(range(fold["start"], fold["stop"]))
        for method in METHODS:
            predictions = predict(rows, fold["anchors"], indices, method)
            records.append({**fold, "method": method,
                            **score(predictions, indices, obs, points, camera)})
    # No method is automatically accepted: sparse long-gap coverage and tracked
    # (not independently measured) pixels cannot certify missing 3D motion.
    actual = []
    for start, stop in gaps:
        anchors = [int(start - 2), int(start - 1), int(stop), int(stop + 1)]
        item = {"start": int(start), "stop": int(stop), "anchors": anchors, "methods": {}}
        if all(0 <= i < len(rows) and valid[i] for i in anchors):
            indices = list(range(start, stop))
            for method in METHODS:
                predictions = predict(rows, anchors, indices, method)
                item["methods"][method] = {**score(predictions, indices, obs, points, camera),
                                            "inferred_T_camera_carton": predictions.tolist()}
        actual.append(item)
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "inputs"
    snapshot.mkdir()
    for key, path in paths.items():
        shutil.copy2(path, snapshot / (key + ".json"))
    shutil.copy2(config_path, output / "config.yaml")
    shutil.copy2(__file__, output / "gap_study.py")
    report = {"status": "diagnostic_only", "ready_for_robot_execution": False,
              "source_sha256": {k: sha256(p) for k, p in paths.items()},
              "gap_lengths_frames": lengths, "validation": records, "actual_gaps": actual,
              "limitations": ["Tracked pixels are temporally correlated, not independent 3D truth.",
                              "Existing pose gating can bias which intervals are available for testing.",
                              "Long-gap rest tests do not validate moving/occluded placement.",
                              "Interpolation cannot remove systematic endpoint or calibration bias.",
                              "No inferred pose is promoted to the manipulation baseline."]}
    save_json(output / "study.json", report)
    lines = ["# Gap reconstruction study", "", "Diagnostic only; no controller or source pose changed.", "",
             "RMS below is the mean of block RMS errors against tracked image corners (pixels).",
             "Lengths share observations; these are not independent trials.", "",
             "| Split | Gap frames | Blocks/method | Linear + SLERP | PCHIP + SLERP | PCHIP + rotation spline |",
             "|---|---:|---:|---:|---:|---:|"]
    for split in ("development", "audit"):
        for length in lengths:
            groups = [[r["rms_px"] for r in records if r["split"] == split
                       and r["length"] == length and r["method"] == m] for m in METHODS]
            values = [f"{np.mean(g):.2f}" if g else "not covered" for g in groups]
            lines.append(f"| {split} | {length} | {len(groups[0])} | " + " | ".join(values) + " |")
    lines += ["", "## Limitations", ""] + ["- " + s for s in report["limitations"]]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/stage4/gap_study.yaml")
    print(run(parser.parse_args().config))
